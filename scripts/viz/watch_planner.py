"""Watch a planner think and act: renders an MPC episode as a GIF.

    uv run python scripts/viz/watch_planner.py --planner cem --scenario wall
    uv run python scripts/viz/watch_planner.py --help

Each frame shows:
  left          the arena: walls, goal (★), the agent and its trail. Over it,
                every candidate the planner imagined this iteration (thin
                lines), the ones it kept or weighted (orange), and its
                current plan (red).
  right, top    every candidate's cost, sorted: you can see CEM cut off its
                elites, or MPPI's soft weights fade out
  right, bottom distance to the goal so far

For the first `detail_steps` control steps you see every planner iteration;
after that, one frame per step (the final iteration only).

Writes to experiments/YYYY-MM-DD-watch-<planner>-<scenario>/ (never overwrites):
planner.gif, final.png, config.json, metrics.jsonl, README.md.

Toy sandbox for now: the "latent" is the agent's (x, y) position and the
"world model" is the true dynamics (move by 0.08·a, slide along walls). So
this shows the planner on its own, with a perfect model. Once M1–M3 exist,
swap in the real pieces: rollout_fn = the learned predictor, to_xy = the
agent-position linear probe applied to predicted latents, and the background
= env.render frames. Then you see the model's *imagined* futures drawn over
the real environment, and can watch them come apart from reality.

Scenarios:
  open  no obstacles
  wall  a short wall between start and goal: the plan has to curve around it
  trap  a long wall with the gap out of the planner's sight: straight-line
        distance has a local minimum against the wall, and a planner with a
        short horizon gets stuck. This is expected, not a bug: see the README
        written for that run.
"""

from __future__ import annotations

import dataclasses
import datetime
import functools
import json
import pathlib
from typing import Literal

import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import tyro  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402

from third_brain.planning import (  # noqa: E402
    CEMConfig,
    MPPIConfig,
    cem_plan,
    goal_cost,
    mppi_plan,
    shift_plan,
)

# --- toy sandbox ------------------------------------------------------------

SPEED = 0.08  # distance per step at |a| = 1
RADIUS = 0.04  # agent radius, for collisions
ARENA = 1.0  # arena is [-1, 1]²

SCENARIOS = {
    # start, goal, walls as (x0, y0, x1, y1)
    "open": ((-0.7, -0.6), (0.7, 0.6), []),
    "wall": ((-0.7, 0.0), (0.7, 0.0), [(-0.05, -0.45, 0.05, 0.45)]),
    "trap": ((-0.6, -0.6), (0.6, -0.6), [(-0.05, -1.0, 0.05, 0.6)]),
}


def _blocked(p: jax.Array, walls: jax.Array) -> jax.Array:
    """Is position p (2,) inside any wall (W, 4), grown by RADIUS?"""
    if walls.shape[0] == 0:  # static shape, so a Python `if` is fine
        return jnp.array(False)
    x0, y0, x1, y1 = walls.T - jnp.array([RADIUS, RADIUS, -RADIUS, -RADIUS])[:, None]  # (W,) each
    return jnp.any((p[0] > x0) & (p[0] < x1) & (p[1] > y0) & (p[1] < y1))


def toy_step(walls: jax.Array, p: jax.Array, a: jax.Array) -> jax.Array:
    """Move axis by axis so the agent slides along walls (as in environment-spec.md)."""
    v = SPEED * jnp.clip(a, -1.0, 1.0)  # (2,)
    for axis in range(2):
        q = p.at[axis].add(v[axis])
        p = jnp.where(_blocked(q, walls), p, q)
    return jnp.clip(p, -ARENA + RADIUS, ARENA - RADIUS)


def toy_rollout(walls, start, actions):  # (H, 2) -> (H, 2)
    def body(p, a):
        p = toy_step(walls, p, a)
        return p, p

    _, ps = jax.lax.scan(body, start, actions)
    return ps


cost_fn = functools.partial(goal_cost, running_weight=1.0)
rollout_batch = jax.jit(jax.vmap(toy_rollout, in_axes=(None, None, 0)))  # for drawing


# --- CLI --------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Args:
    planner: Literal["cem", "mppi"] = "cem"
    scenario: Literal["open", "wall", "trap"] = "wall"
    seed: int = 0
    steps: int = 60  # control steps in the episode
    horizon: int = 25
    n_samples: int = 128
    n_iters: int = 5
    detail_steps: int = 3  # show every planner iteration for this many steps
    max_lines: int = 128  # candidates drawn per frame
    fps: int = 8
    out_root: pathlib.Path = pathlib.Path("experiments")


def make_cfg(args: Args):
    common = dict(horizon=args.horizon, action_dim=2, n_samples=args.n_samples, n_iters=args.n_iters, record=True)
    if args.planner == "cem":
        return cem_plan, CEMConfig(**common, n_elites=max(args.n_samples // 8, 2))
    return mppi_plan, MPPIConfig(**common)


# --- run the episode, keeping everything the planner looked at --------------


def run_episode(args: Args):
    start, goal, walls = SCENARIOS[args.scenario]
    walls = jnp.array(walls, dtype=jnp.float32).reshape(-1, 4)  # (W, 4)
    goal = jnp.array(goal, dtype=jnp.float32)
    p = jnp.array(start, dtype=jnp.float32)
    plan_fn, cfg = make_cfg(args)

    key = jax.random.key(args.seed)
    init, steps = None, []
    for t in range(args.steps):
        key, sub = jax.random.split(key)
        actions, info = plan_fn(sub, cfg, toy_rollout, cost_fn, walls, p, goal, init)
        tr = info.trace
        steps.append(
            dict(
                pos=np.asarray(p),
                samples_xy=np.asarray(jax.vmap(lambda s: rollout_batch(walls, p, s))(tr.samples)),  # (I, N, H, 2)
                costs=np.asarray(tr.costs),  # (I, N)
                weights=np.asarray(tr.weights),  # (I, N)
                plan_xy=np.asarray(jax.vmap(lambda m: toy_rollout(walls, p, m))(tr.mean)),  # (I, H, 2)
                action=np.asarray(actions[0]),
                best_cost=float(tr.costs[-1].min()),
            )
        )
        p = toy_step(walls, p, actions[0])  # the "real" environment step
        init = shift_plan(actions)
        if jnp.linalg.norm(p - goal) < 0.05:
            break
    final = np.asarray(p)
    return steps, final, np.asarray(walls), np.asarray(goal), np.asarray(start), cfg


# --- drawing ----------------------------------------------------------------

ORANGE, RED, BLUE, GREY = "#e8871e", "#c8102e", "#1f5fa8", "#9aa0a6"


def draw_arena(ax, walls, goal, start):
    ax.set_xlim(-ARENA, ARENA)
    ax.set_ylim(-ARENA, ARENA)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.add_patch(Rectangle((-ARENA, -ARENA), 2 * ARENA, 2 * ARENA, fc="#fafafa", ec="#333", lw=1.5))
    for x0, y0, x1, y1 in walls:
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc="#444", ec="none"))
    ax.plot(*start, marker="o", ms=6, mfc="none", mec=GREY)
    ax.plot(*goal, marker="*", ms=18, color="#f2b90c", mec="#7a5c00", zorder=5)


def draw_candidates(ax, s, i, args):
    xy = np.concatenate([np.broadcast_to(s["pos"], (s["samples_xy"].shape[1], 1, 2)), s["samples_xy"][i]], axis=1)
    w = s["weights"][i]
    order = np.argsort(w)  # draw heavy ones last, on top
    order = order[-args.max_lines :]
    rel = w[order] / max(w.max(), 1e-12)  # (n,) in [0, 1]
    colors = np.zeros((len(order), 4))
    kept = rel > 1e-3
    colors[~kept] = matplotlib.colors.to_rgba(GREY, 0.18)
    colors[kept] = [matplotlib.colors.to_rgba(ORANGE, 0.25 + 0.65 * r) for r in rel[kept]]
    ax.add_collection(LineCollection(xy[order], colors=colors, linewidths=np.where(kept, 1.2, 0.6)))
    plan = np.concatenate([s["pos"][None], s["plan_xy"][i]], axis=0)
    ax.plot(plan[:, 0], plan[:, 1], color=RED, lw=2.5, zorder=4)
    ax.plot(plan[-1, 0], plan[-1, 1], "o", color=RED, ms=4, zorder=4)


def draw_agent(ax, trail, pos):
    if len(trail) > 1:
        tr = np.array(trail)
        ax.plot(tr[:, 0], tr[:, 1], color=BLUE, lw=2, alpha=0.8, zorder=3)
    ax.add_patch(Circle(pos, RADIUS, fc=BLUE, ec="white", lw=1, zorder=6))


def draw_costs(ax, s, i, planner):
    c, w = s["costs"][i], s["weights"][i]
    order = np.argsort(c)
    kept = w[order] > 1e-3 * w.max()
    ax.scatter(np.arange(len(c))[~kept], c[order][~kept], s=6, color=GREY)
    ax.scatter(np.arange(len(c))[kept], c[order][kept], s=10, color=ORANGE)
    label = "elites (kept)" if planner == "cem" else "weight > 0.1% of max"
    ax.set_title(f"cost of every candidate, sorted  ·  orange = {label}", fontsize=9)
    ax.set_xlabel("rank", fontsize=8)
    ax.set_yscale("log")
    ax.tick_params(which="both", labelsize=7)


def draw_distance(ax, dists, n_steps):
    ax.plot(dists, color=BLUE, lw=2)
    ax.set_xlim(0, n_steps)
    ax.set_ylim(0, max(max(dists) * 1.1, 0.1))
    ax.set_title("distance to goal", fontsize=9)
    ax.set_xlabel("control step", fontsize=8)
    ax.tick_params(labelsize=7)


def render(args, steps, final, walls, goal, start, cfg, out_dir):
    frames = []  # (step index, iteration index)
    for t in range(len(steps)):
        iters = range(cfg.n_iters) if t < args.detail_steps else [cfg.n_iters - 1]
        frames += [(t, i) for i in iters]
    frames += [(len(steps), None)] * args.fps  # hold the final frame for a second

    positions = [s["pos"] for s in steps] + [final]
    dists = [float(np.linalg.norm(p - goal)) for p in positions]

    fig = plt.figure(figsize=(10, 5.4), dpi=90)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 1], hspace=0.45, wspace=0.15)
    ax_w, ax_c, ax_d = fig.add_subplot(gs[:, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])
    key = [("grey", GREY, "imagined candidates"), ("orange", ORANGE, "kept / weighted"),
           ("red", RED, "current plan"), ("blue", BLUE, "actual path")]
    for j, (_, color, text) in enumerate(key):
        fig.text(0.06 + 0.15 * j, 0.03, "━ " + text, color=color, fontsize=9, weight="bold")

    def frame(k):
        t, i = frames[k]
        for ax in (ax_w, ax_c, ax_d):
            ax.cla()
        draw_arena(ax_w, walls, goal, start)
        if i is not None:
            s = steps[t]
            draw_candidates(ax_w, s, i, args)
            draw_costs(ax_c, s, i, args.planner)
            phase = f"iteration {i + 1}/{cfg.n_iters}" if t < args.detail_steps else "final plan"
            ax_w.set_title(f"{args.planner.upper()}  ·  step {t}  ·  {phase}", fontsize=10)
        else:
            ax_c.axis("off")
            ax_w.set_title(f"{args.planner.upper()}  ·  done after {len(steps)} steps", fontsize=10)
        draw_agent(ax_w, positions[: t + 1], positions[t])
        draw_distance(ax_d, dists[: t + 1], args.steps)

    anim = FuncAnimation(fig, frame, frames=len(frames))
    anim.save(out_dir / "planner.gif", writer=PillowWriter(fps=args.fps))
    frame(len(frames) - 1)
    fig.savefig(out_dir / "final.png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return dists


# --- main -------------------------------------------------------------------


def new_run_dir(args: Args) -> pathlib.Path:
    base = f"{datetime.date.today():%Y-%m-%d}-watch-{args.planner}-{args.scenario}"
    out, n = args.out_root / base, 2
    while out.exists():  # never overwrite a run
        out, n = args.out_root / f"{base}-{n}", n + 1
    out.mkdir(parents=True)
    return out


def main(args: Args) -> None:
    steps, final, walls, goal, start, cfg = run_episode(args)
    out = new_run_dir(args)
    dists = render(args, steps, final, walls, goal, start, cfg, out)

    reached = dists[-1] < 0.05
    (out / "config.json").write_text(json.dumps({"args": dataclasses.asdict(args) | {"out_root": str(args.out_root)},
                                                 "planner_cfg": dataclasses.asdict(cfg)}, indent=2))
    with (out / "metrics.jsonl").open("w") as f:
        for t, (s, d) in enumerate(zip(steps, dists)):
            f.write(json.dumps({"step": t, "dist": d, "best_cost": s["best_cost"]}) + "\n")
    note = {
        "trap": "Expected to fail: straight-line distance has a local minimum against the wall, "
        "and the gap is beyond the planning horizon. A better cost (learned value, or "
        "distance through free space) or a longer horizon is needed, not a better optimiser.",
    }.get(args.scenario, "")
    (out / "README.md").write_text(
        f"# Watch {args.planner.upper()} on toy scenario '{args.scenario}'\n\n"
        "Visualisation run, perfect model (true toy dynamics). No hypothesis tested.\n\n"
        f"**Outcome:** {'reached the goal' if reached else 'did not reach the goal'} "
        f"in {len(steps)} steps; final distance {dists[-1]:.3f}.\n\n{note}\n"
    )
    print(f"{'reached' if reached else 'not reached'} after {len(steps)} steps (dist {dists[-1]:.3f}) -> {out}")


if __name__ == "__main__":
    main(tyro.cli(Args))
