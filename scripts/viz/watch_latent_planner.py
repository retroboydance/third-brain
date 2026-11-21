"""Watch the learned world model plan: imagined futures drawn over the real frames.

    uv run python scripts/viz/watch_latent_planner.py experiments/<training run>
    uv run python scripts/viz/watch_latent_planner.py experiments/<run> --planner true --seed 3
    uv run python scripts/viz/watch_latent_planner.py experiments/<run> --horizon 4 --min-start-dist 0.7   # watch it fail
    uv run python scripts/viz/watch_latent_planner.py --help

Each frame:
  left    the real 64×64 frame the model sees, with the goal (★). Over it, every
          candidate action sequence the planner imagined, decoded from predicted latents
          to positions by the linear probe (grey; orange = elites), the current plan
          (red), and the agent's actual path (blue). Decoding is only for drawing: the
          planner itself never sees positions (except the oracle planners).
  right   the latent cost of every candidate (sorted, elites orange); distance to goal;
          and imagination vs reality: where the model said the first planned step
          would land vs where it actually landed.

Writes experiments/YYYY-MM-DD-watch-<planner>-stage1/ (never overwrites).
"""

from __future__ import annotations

import dataclasses
import datetime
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

from third_brain.data import OUPolicy, load_or_make_eval_set  # noqa: E402
from third_brain.env import goal_observation, make_params, reset, step  # noqa: E402
from third_brain.planning import CEMConfig, cem_plan, shift_plan  # noqa: E402
from third_brain.planning.latent import PlanningSuite, decode_positions, probe_to_pytree  # noqa: E402
from third_brain.probes import encode_all, fit_ridge  # noqa: E402
from third_brain.train import env_params, load_checkpoint, load_config  # noqa: E402

ORANGE, RED, BLUE, GREY = "#e8871e", "#c8102e", "#1f5fa8", "#c0c4c8"


@dataclasses.dataclass(frozen=True)
class Args:
    run: tyro.conf.Positional[pathlib.Path]
    planner: Literal["latent", "probe", "true"] = "latent"
    seed: int = 0
    min_start_dist: float = 0.0  # skip seeds until the goal starts at least this far away (e.g. 0.7)
    horizon: int = 16
    n_samples: int = 128
    n_elites: int = 16
    n_iters: int = 5
    steps: int = 50
    detail_steps: int = 3  # show every CEM iteration for this many steps
    max_lines: int = 96
    fps: int = 6
    out_root: pathlib.Path = pathlib.Path("experiments")


def run_episode(args, model, params, probe):
    cem = CEMConfig(horizon=args.horizon, n_samples=args.n_samples, n_elites=args.n_elites, n_iters=args.n_iters,
                    record=True)
    suite = PlanningSuite(model, params, cem)
    state = suite.state
    env_state, obs = reset(jax.random.key(args.seed), params)
    z_goal = suite.encode(state, goal_observation(env_state, params))
    z = suite.encode(state, obs)
    s = suite.filter(state, suite.init_belief(state), z, jnp.zeros(2))  # belief models: filter on real frames
    batch_rollout = jax.jit(jax.vmap(jax.vmap(suite.model_rollout, in_axes=(None, None, 0)), in_axes=(None, None, 0)))
    batch_true = jax.jit(jax.vmap(jax.vmap(suite.true_rollout, in_axes=(None, None, 0)), in_axes=(None, None, 0)))
    plan = jnp.zeros((args.horizon, 2))
    key = jax.random.key(10_000 + args.seed)
    frames = []
    for t in range(args.steps):
        key, k_plan, k_step = jax.random.split(key, 3)
        rf, cf, m, start, goal = suite.plan_inputs(args.planner, state, probe, env_state, s, z, z_goal)
        actions, info = cem_plan(k_plan, cem, rf, cf, m, start, goal, plan)
        tr = info.trace
        if args.planner == "true":
            imagined = np.asarray(batch_true(None, start, tr.samples))  # (I, N, H, 2)
            plan_xy = np.asarray(jax.vmap(lambda a: suite.true_rollout(None, start, a))(tr.mean))
            first_pred = plan_xy[-1, 0]
        else:
            imagined = np.asarray(decode_positions(batch_rollout(state, start, tr.samples), probe))
            plan_lat = jax.vmap(lambda a: suite.model_rollout(state, start, a))(tr.mean)  # (I, H, D)
            plan_xy = np.asarray(decode_positions(plan_lat, probe))
            first_pred = np.asarray(decode_positions(suite.model_rollout(state, start, actions), probe))[0]
        new_state, new_obs, step_info = step(k_step, env_state, actions[0], params)
        frames.append(dict(obs=np.asarray(obs), pos=np.asarray(env_state.agent_pos), imagined=imagined, plan=plan_xy,
                           costs=np.asarray(tr.costs), weights=np.asarray(tr.weights),
                           first_pred=first_pred, first_real=np.asarray(new_state.agent_pos)))
        env_state, obs, plan = new_state, new_obs, shift_plan(actions)
        z = suite.encode(state, obs)
        s = suite.filter(state, s, z, actions[0])
        if bool(step_info["success"]):
            break
    final = dict(obs=np.asarray(obs), pos=np.asarray(env_state.agent_pos))
    return frames, final, np.asarray(env_state.goal_pos), bool(step_info["success"])


def render_gif(args, frames, final, goal, reached, path):
    n_iters = frames[0]["costs"].shape[0]
    order = []
    for t in range(len(frames)):
        order += [(t, i) for i in (range(n_iters) if t < args.detail_steps else [n_iters - 1])]
    order += [(len(frames), None)] * args.fps
    trail = [f["pos"] for f in frames] + [final["pos"]]
    dists = [float(np.linalg.norm(p - goal)) for p in trail]
    errs = [float(np.linalg.norm(f["first_pred"] - f["first_real"])) for f in frames]

    fig = plt.figure(figsize=(11, 5.6), dpi=90)
    gs = fig.add_gridspec(3, 2, width_ratios=[1.2, 1], hspace=0.65, wspace=0.12)
    ax_w, ax_c, ax_d, ax_e = (fig.add_subplot(gs[:, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1]),
                              fig.add_subplot(gs[2, 1]))

    def draw(k):
        t, i = order[k]
        for a in (ax_w, ax_c, ax_d, ax_e):
            a.cla()
        f = frames[t] if t < len(frames) else final
        ax_w.imshow(f["obs"], extent=(0, 1, 0, 1), interpolation="nearest")
        ax_w.plot(*goal, marker="*", ms=16, color="#f2e30c", mec="k", zorder=5)
        if i is not None:
            w = f["weights"][i]
            idx = np.argsort(w)[-args.max_lines:]
            segs = np.concatenate([np.broadcast_to(f["pos"], (len(idx), 1, 2)), f["imagined"][i][idx]], axis=1)
            cols = [matplotlib.colors.to_rgba(ORANGE if w[j] > 0 else GREY, 0.85 if w[j] > 0 else 0.25) for j in idx]
            ax_w.add_collection(LineCollection(segs, colors=cols, linewidths=0.8))
            pl = np.concatenate([f["pos"][None], f["plan"][i]])
            ax_w.plot(pl[:, 0], pl[:, 1], color=RED, lw=2.5, zorder=4)
            c = np.sort(f["costs"][i])
            kept = np.sort(f["costs"][i][w > 0])
            ax_c.scatter(np.arange(len(c)), c, s=5, color=GREY)
            ax_c.scatter(np.arange(len(kept)), kept, s=8, color=ORANGE)
            ax_c.set_yscale("log")
            ax_c.set_title("candidate costs, sorted (orange = elites)", fontsize=8)
            ax_c.tick_params(labelsize=6, which="both")
            phase = f"iteration {i + 1}/{n_iters}" if t < args.detail_steps else "final plan"
            ax_w.set_title(f"{args.planner} planner · step {t} · {phase}", fontsize=10)
        else:
            ax_c.axis("off")
            ax_w.set_title(f"{args.planner} planner · {'reached the goal' if reached else 'did not reach'} "
                           f"after {len(frames)} steps", fontsize=10)
        tr = np.array(trail[: t + 1])
        ax_w.plot(tr[:, 0], tr[:, 1], color=BLUE, lw=2, zorder=3)
        ax_w.set_xlim(0, 1)
        ax_w.set_ylim(0, 1)
        ax_w.set_xticks([])
        ax_w.set_yticks([])
        ax_d.plot(dists[: t + 1], color=BLUE, lw=2)
        ax_d.axhline(0.08, color="#999", ls=":", lw=1)
        ax_d.set_xlim(0, args.steps)
        ax_d.set_ylim(0, max(dists) * 1.1)
        ax_d.set_title("distance to goal (dotted = success radius)", fontsize=8)
        ax_d.tick_params(labelsize=6)
        ax_e.plot(np.array(errs[: t + 1]) * 64, color=RED, lw=1.5)
        ax_e.set_xlim(0, args.steps)
        ax_e.set_ylim(0, max(max(errs) * 64 * 1.1, 1))
        ax_e.set_title("imagination vs reality: error of the predicted next position (pixels)", fontsize=8)
        ax_e.tick_params(labelsize=6)

    fig.text(0.03, 0.02, "━ imagined (decoded by probe)", color="#888", fontsize=8, weight="bold")
    fig.text(0.22, 0.02, "━ elites", color=ORANGE, fontsize=8, weight="bold")
    fig.text(0.30, 0.02, "━ plan", color=RED, fontsize=8, weight="bold")
    fig.text(0.37, 0.02, "━ actual path", color=BLUE, fontsize=8, weight="bold")
    anim = FuncAnimation(fig, draw, frames=len(order))
    anim.save(path / "planner.gif", writer=PillowWriter(fps=args.fps))
    draw(len(order) - 1)
    fig.savefig(path / "final.png", dpi=100)
    plt.close(fig)
    return dists, errs


def main(args: Args) -> None:
    cfg = load_config(args.run)
    model = load_checkpoint(cfg, args.run / "checkpoint")
    params = env_params(cfg)
    obs, _, gt = load_or_make_eval_set(params, OUPolicy(r_agent=params.r_agent), cfg.data.eval_seed,
                                       cfg.data.eval_episodes)
    z = encode_all(model.encoder, obs).reshape(-1, cfg.model.latent_dim)
    probe = probe_to_pytree(fit_ridge(z, np.asarray(gt.agent_pos).reshape(-1, 2)))
    seed = args.seed
    while True:  # find the first seed whose goal is far enough
        st, _ = reset(jax.random.key(seed), params)
        if float(jnp.linalg.norm(st.agent_pos - st.goal_pos)) >= args.min_start_dist:
            break
        seed += 1
    args = dataclasses.replace(args, seed=seed)
    frames, final, goal, reached = run_episode(args, model, params, probe)

    base = f"{datetime.date.today():%Y-%m-%d}-watch-{args.planner}-stage1"
    out, n = args.out_root / base, 2
    while out.exists():
        out, n = args.out_root / f"{base}-{n}", n + 1
    out.mkdir(parents=True)
    dists, errs = render_gif(args, frames, final, goal, reached, out)
    (out / "config.json").write_text(json.dumps({k: str(v) if isinstance(v, pathlib.Path) else v
                                                 for k, v in dataclasses.asdict(args).items()}, indent=2))
    with (out / "metrics.jsonl").open("w") as f:
        for t, (d, e) in enumerate(zip(dists, errs)):
            f.write(json.dumps({"step": t, "dist": d, "next_pos_error": e}) + "\n")
    (out / "README.md").write_text(
        f"# Watch the {args.planner} planner (stage 1)\n\nModel `{args.run}`, seed {args.seed}, H = {args.horizon}. "
        "Visualisation run; no hypothesis tested.\n\n"
        f"**Outcome:** {'reached the goal' if reached else 'did not reach the goal'} in {len(frames)} steps; start "
        f"distance {dists[0]:.2f}; mean next-position error {np.mean(errs) * 64:.2f} px.\n")
    print(f"{'reached' if reached else 'not reached'} in {len(frames)} steps (start {dists[0]:.2f}) -> {out}")


if __name__ == "__main__":
    main(tyro.cli(Args))
