"""A demo for non-specialists: each model solving the maze, with the route it is imagining.

    uv run python scripts/viz/demo_maze.py experiments/2026-11-22-m4-variants-stage2-serpentine \\
        --heads experiments/2026-11-22-distance-heads-stage2-serpentine
    uv run python scripts/viz/demo_maze.py <variants> --heads <heads> --start 0.1 0.1 --goal 0.6 0.1
    uv run python scripts/viz/demo_maze.py --help

Every panel runs the same episode (same start, same goal) with one world model and
the learned step-distance cost (theory-notes §11); the last panel is the old method
(P0 with the latent-distance cost) for contrast. Each frame shows the maze, the goal,
the path so far, and the route the planner is imagining right now: its current best
plan, rolled out in the world model's imagination and decoded to positions with a
linear probe (decoding is only for drawing; the planner never sees positions).

Writes experiments/YYYY-MM-DD-demo-maze/: maze_all.gif (all panels), maze_<model>.gif
(one per panel), final.png, README.md.
"""

from __future__ import annotations

import dataclasses
import datetime
import json
import pathlib
import sys

import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import tyro  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402

from third_brain.data import default_policy, load_or_make_eval_set  # noqa: E402
from third_brain.env import goal_observation, render, reset, step  # noqa: E402
from third_brain.planning import CEMConfig, cem_plan, shift_plan  # noqa: E402
from third_brain.planning.latent import PlanningSuite, decode_positions, probe_to_pytree  # noqa: E402
from third_brain.probes import encode_all, fit_ridge  # noqa: E402
from third_brain.probes.distance import bfs_steps, nearest_cell, step_lattice  # noqa: E402
from third_brain.train import env_params, load_checkpoint, load_config  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from m4_planning import load_distance_head  # noqa: E402

NAMES = {"mlp": "Standard memory (P0)", "invariant-innov": "Gaussian-preserving memory (P3+)",
         "none": "No memory", "before": "Old method: latent distance (P0)"}
BLUE, RED = "#1f5fa8", "#c8102e"


@dataclasses.dataclass(frozen=True)
class Args:
    variants: tyro.conf.Positional[pathlib.Path]  # trained world models (YYYY-MM-DD-<model>-s<seed>)
    heads: pathlib.Path  # scripts/train_distance.py output for those models
    models: tuple[str, ...] = ("mlp", "invariant-innov", "none")
    seed: int = 0  # which trained seed of each model
    before: bool = True  # add a panel with the old latent-distance cost (P0)
    start: tuple[float, float] = (0.1, 0.1)
    goal: tuple[float, float] = (0.9, 0.1)
    horizon: int = 16
    n_samples: int = 256
    n_elites: int = 32
    n_iters: int = 5
    max_steps: int = 150
    plan_key: int = 0
    fps: int = 8
    out_root: pathlib.Path = pathlib.Path("experiments")
    out: pathlib.Path | None = None  # reuse this folder: episodes already saved there are loaded, not rerun
    only: tuple[str, ...] = ()  # run just these panels (model names or "before") and stop; combine later
    compare: pathlib.Path | None = None  # a second variants folder (e.g. older data) shown as extra panels
    compare_heads: pathlib.Path | None = None  # its distance heads
    compare_label: str = "old data"  # suffix for those panels' titles
    label: str = ""  # suffix for the main panels' titles (e.g. "collision data")


def run_episode(args, run_dir, mode, head):
    cfg = load_config(run_dir)
    model = load_checkpoint(cfg, run_dir / "checkpoint")
    params = env_params(cfg)
    obs_eval, _, gt = load_or_make_eval_set(params, default_policy(params), cfg.data.eval_seed, cfg.data.eval_episodes)
    probe = probe_to_pytree(fit_ridge(encode_all(model.encoder, obs_eval).reshape(-1, cfg.model.latent_dim),
                                      np.asarray(gt.agent_pos).reshape(-1, 2)))  # for drawing only
    cem = CEMConfig(horizon=args.horizon, n_samples=args.n_samples, n_elites=args.n_elites, n_iters=args.n_iters)
    suite = PlanningSuite(model, params, cem, distance_head=head)
    state = suite.state
    env_state, _ = reset(jax.random.key(0), params)
    env_state = env_state.replace(agent_pos=jnp.asarray(args.start, jnp.float32),
                                  goal_pos=jnp.asarray(args.goal, jnp.float32))
    if params.key_pos:  # gate/key layout: start without the key; the goal image shows the key state it needs
        need = (args.start[0] > 0.5) and (args.goal[0] < 0.5)
        env_state = env_state.replace(has_key=jnp.array(False), goal_has_key=jnp.array(need))
    obs = render(env_state, params)
    z_goal = suite.encode(state, goal_observation(env_state, params))
    z = suite.encode(state, obs)
    s = suite.filter(state, suite.init_belief(state), z, jnp.zeros(2))
    plan = jnp.zeros((args.horizon, 2))
    imagine = jax.jit(lambda st, start, a: decode_positions(suite.model_rollout(st, start, a), probe))
    key = jax.random.key(args.plan_key)
    path, plans, keys = [np.asarray(env_state.agent_pos)], [], [bool(env_state.has_key)]
    reached = False
    for t in range(args.max_steps):
        key, k_plan, k_step = jax.random.split(key, 3)
        rf, cf, m, start, goal = suite.plan_inputs(mode, state, probe, env_state, s, z, z_goal, suite.head_state)
        actions, _ = cem_plan(k_plan, cem, rf, cf, m, start, goal, plan)
        plans.append(np.asarray(imagine(state, start, actions)))  # (H, 2): the route it imagines now
        env_state, obs, info = step(k_step, env_state, actions[0], params)
        z = suite.encode(state, obs)
        s = suite.filter(state, s, z, actions[0])
        plan = shift_plan(actions)
        path.append(np.asarray(env_state.agent_pos))
        keys.append(bool(env_state.has_key))
        if bool(info["success"]):
            reached = True
            break
    return {"path": np.array(path), "plans": plans, "reached": reached, "steps": len(plans), "params": params,
            "keys": np.array(keys)}


def draw_maze(ax, params, goal, has_key=False):
    ax.add_patch(Rectangle((0, 0), 1, 1, color="#f4f1ea", zorder=0))
    for x0, y0, x1, y1 in params.walls:
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, color="#3b3b3b", zorder=1))
    for x0, y0, x1, y1 in params.gate:  # one-way gate: green, with arrows pointing the way it lets you through
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, color="#2e9e4f", zorder=1))
        for y in np.linspace(y0 + 0.04, y1 - 0.04, 3):
            ax.annotate("", xy=(x1 + 0.05, y), xytext=(x0 - 0.05, y), arrowprops=dict(arrowstyle="->", color="#2e9e4f", lw=1.5))
    if not has_key:
        for x0, y0, x1, y1 in params.door:  # locked door: brown until the key is taken
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, color="#b36b2c", zorder=1))
        if params.key_pos:
            k = params.key_radius
            ax.add_patch(Rectangle((params.key_pos[0] - k, params.key_pos[1] - k), 2 * k, 2 * k, color="#2bb7e6",
                                   ec="k", lw=1, zorder=2))
    ax.plot(*goal, marker="*", ms=22, color="#f2c80c", mec="k", mew=1, zorder=5)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color("#3b3b3b")
        sp.set_linewidth(2)


def draw_panel(ax, ep, t, name, goal):
    ax.cla()
    t_ep = min(t, ep["steps"])
    draw_maze(ax, ep["params"], goal, bool(ep.get("keys", np.zeros(t_ep + 1))[t_ep]) if "keys" in ep else False)
    p = ep["path"][: t_ep + 1]
    ax.plot(p[:, 0], p[:, 1], color=BLUE, lw=2.5, zorder=3, solid_capstyle="round")
    if t < ep["steps"]:
        plan = np.concatenate([ep["path"][t][None], ep["plans"][t]])
        ax.plot(plan[:, 0], plan[:, 1], color=RED, lw=2.5, ls=(0, (2, 1.5)), zorder=4)
    ax.add_patch(Circle(ep["path"][t_ep], ep["params"].r_agent, color="#f2a30c", ec="k", lw=1, zorder=6))
    if t >= ep["steps"]:
        status = f"reached the goal in {ep['steps']} steps ✓" if ep["reached"] else f"gave up after {ep['steps']} steps ✗"
    else:
        status = f"step {t}"
    ax.set_title(f"{name}\n{status}", fontsize=10)


def make_gif(eps, names, goal, path, fps, footer):
    T = max(e["steps"] for e in eps) + 2 * fps  # hold the last frame for 2 s
    fig, axes = plt.subplots(1, len(eps), figsize=(max(3.6 * len(eps), 9.5), 4.3), dpi=80, squeeze=False)
    axes = axes[0]
    fig.text(0.5, 0.02, footer, ha="center", fontsize=9, color="#444")

    def draw(t):
        for ax, ep, name in zip(axes, eps, names):
            draw_panel(ax, ep, t, name, goal)

    fig.subplots_adjust(left=0.02, right=0.98, top=0.83, bottom=0.1, wspace=0.08)
    FuncAnimation(fig, draw, frames=T).save(path, writer=PillowWriter(fps=fps))
    draw(T - 1)
    return fig


def main(args: Args) -> pathlib.Path:
    import re

    runs = {}
    for d in sorted(args.variants.iterdir()):
        m = re.match(r"^\d{4}-\d{2}-\d{2}-(?P<model>.+)-s(?P<seed>\d+)$", d.name)
        if m and int(m["seed"]) == args.seed and m["model"] in (*args.models, "mlp"):
            runs[m["model"]] = d
    panels = [(m, runs[m], "distance", args.heads) for m in args.models] + \
        ([("before", runs["mlp"], "latent", args.heads)] if args.before else [])
    if args.compare is not None:
        found = {}
        for d in sorted(args.compare.iterdir()):
            mm = re.match(r"^\d{4}-\d{2}-\d{2}-(?P<model>.+)-s(?P<seed>\d+)$", d.name)
            if mm and int(mm["seed"]) == args.seed and mm["model"] in args.models:
                found[mm["model"]] = d
        panels += [(f"{m}-compare", found[m], "distance", args.compare_heads) for m in args.models if m in found]
    title = lambda name: (NAMES.get(name.removesuffix("-compare"), name) + (f" · {args.compare_label}" if name.endswith("-compare")  # noqa: E731
                          else (f" · {args.label}" if args.label and name != "before" else "")))
    if args.out is None:
        base = f"{datetime.date.today():%Y-%m-%d}-demo-maze"
        out, n = args.out_root / base, 2
        while out.exists():
            out, n = args.out_root / f"{base}-{n}", n + 1
    else:
        out = args.out
    (out / "episodes").mkdir(parents=True, exist_ok=True)
    eps, names = [], []
    for name, run_dir, mode, heads in panels:
        if args.only and name not in args.only:
            continue
        cfg = load_config(run_dir)
        cache = out / "episodes" / f"{name}.npz"
        if cache.exists():
            f = np.load(cache)
            ep = {"path": f["path"], "plans": list(f["plans"]), "reached": bool(f["reached"]), "steps": int(f["steps"]),
                  "params": env_params(cfg), **({"keys": f["keys"]} if "keys" in f.files else {})}
        else:
            head = load_distance_head(heads, run_dir.name, cfg.model.latent_dim)
            print(f"{title(name)} ({mode} cost) ...", flush=True)
            ep = run_episode(args, run_dir, mode, head)
            np.savez_compressed(cache, path=ep["path"], plans=np.array(ep["plans"]), reached=ep["reached"],
                                steps=ep["steps"], keys=ep["keys"])
        print(f"  {title(name)}: {'reached' if ep['reached'] else 'not reached'} in {ep['steps']} steps",
              flush=True)
        eps.append(ep)
        names.append(title(name))
    if args.only:
        return out

    params = eps[0]["params"]
    if params.key_pos:
        from third_brain.probes.distance import nearest_state, steps_to, transition_lattice

        lat = transition_lattice(params)
        need = (args.start[0] > 0.5) and (args.goal[0] < 0.5)
        shortest = int(steps_to(lat, nearest_state(lat, np.array(args.goal), need))[nearest_state(lat, np.array(args.start), False)])
    else:
        xs, free, off, can = step_lattice(params)
        shortest = int(bfs_steps(free, off, can, nearest_cell(xs, np.array(args.goal)))[nearest_cell(xs, np.array(args.start))])

    footer = (f"★ goal · blue: the path so far · red dashes: the route the robot is imagining right now · "
              f"shortest possible route: {shortest} steps")
    fig = make_gif(eps, names, args.goal, out / "maze_all.gif", args.fps, footer)
    fig.savefig(out / "final.png", dpi=110)
    plt.close(fig)
    for (name, _, _, _), ep in zip(panels, eps):
        plt.close(make_gif([ep], [title(name)], args.goal, out / f"maze_{name}.gif", args.fps,
                           f"★ goal · blue: path so far · red dashes: imagined route · shortest: {shortest} steps"))
    (out / "config.json").write_text(json.dumps({k: str(v) if isinstance(v, pathlib.Path) else v
                                                 for k, v in dataclasses.asdict(args).items()}, indent=2))
    rows = "\n".join(f"| {nm} | {'yes' if e['reached'] else 'no'} | {e['steps']} |" for nm, e in zip(names, eps))
    (out / "README.md").write_text(
        f"# Maze demo (for non-specialists)\n\nWorld models from `{args.variants}` (seed {args.seed}), distance heads "
        f"from `{args.heads}`. One episode, start {args.start}, goal {args.goal}; shortest route {shortest} steps. "
        f"Planner: CEM, H = {args.horizon}, {args.n_samples} samples, replanning every step. Visualisation run; no "
        "hypothesis tested. One hand-picked episode: see the planning experiments for success rates.\n\n"
        f"| panel | reached | steps |\n|---|---|---|\n{rows}\n\nGIFs: `maze_all.gif`, `maze_<model>.gif`.\n")
    print(f"-> {out}")
    return out


if __name__ == "__main__":
    main(tyro.cli(Args))
