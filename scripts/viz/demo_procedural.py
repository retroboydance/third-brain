"""Watch the planners in procedurally generated mazes they have never seen.

    uv run python scripts/viz/demo_procedural.py <variants> --heads <layout heads> --out <folder>
    uv run python scripts/viz/demo_procedural.py <variants> --heads <heads> --out <folder> --only mlp:0   # one episode
    uv run python scripts/viz/demo_procedural.py --help

One row per world model, one column per maze (from the held-out bank, maze_seed 1). In each
maze the start and goal are fixed across models, chosen so the shortest route is between
min_steps and max_steps steps. Each frame shows the maze, the goal, the path so far and the
route the planner currently imagines (its best plan, rolled out by the world model and decoded
to positions with a linear probe: decoding is for drawing only).

Episodes are cached in <out>/episodes/, so they can be run one at a time (--only) and then
drawn together. Writes <out>/mazes.gif, final.png, README.md.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib
import re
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

NAMES = {"mlp": "P0 (standard memory)", "invariant-innov": "P3+ (Gaussian memory)", "none": "No memory"}
BLUE, RED = "#1f5fa8", "#c8102e"


@dataclasses.dataclass(frozen=True)
class Args:
    variants: tyro.conf.Positional[pathlib.Path]
    heads: pathlib.Path  # distance heads for those world models (layout-conditioned ones work)
    out: pathlib.Path
    models: tuple[str, ...] = ("mlp", "invariant-innov")
    seed: int = 0  # which trained seed of each model
    n_mazes: int = 4
    maze_seed: int = 1  # 1 = held-out bank
    min_steps: int = 14
    max_steps_route: int = 30
    horizon: int = 16
    n_samples: int = 256
    n_elites: int = 32
    n_iters: int = 5
    max_steps: int = 100
    only: tuple[str, ...] = ()  # e.g. "mlp:0" = model mlp, maze 0; run just these, then draw later
    fps: int = 8
    select: bool = False  # draw one success and one failure per model (the first of each, in maze order)


def active(walls) -> tuple:
    return tuple(tuple(map(float, r)) for r in np.asarray(walls) if r[0] > -5)


def pick_tasks(params, args: Args):
    """n_mazes held-out mazes, each with a start/goal pair whose shortest route is in range."""
    tasks, k = [], 0
    rng = np.random.default_rng(0)
    while len(tasks) < args.n_mazes:
        st, _ = reset(jax.random.key(1000 + k), params)
        k += 1
        lp = dataclasses.replace(params, walls=active(st.walls), maze_segments=(), maze_masks=())
        xs, free, off, can = step_lattice(lp)
        cells = np.argwhere(free)
        for _ in range(50):
            a, b = cells[rng.integers(len(cells))], cells[rng.integers(len(cells))]
            d = bfs_steps(free, off, can, tuple(b))[tuple(a)]
            if args.min_steps <= d <= args.max_steps_route:
                tasks.append({"key": 999 + k, "walls": np.asarray(st.walls), "start": xs[a], "goal": xs[b], "steps": int(d)})
                break
    return tasks


def run_episode(args: Args, run_dir: pathlib.Path, heads: pathlib.Path, task: dict, params) -> dict:
    cfg = load_config(run_dir)
    model = load_checkpoint(cfg, run_dir / "checkpoint")
    train_params = env_params(cfg)
    obs_eval, _, gt = load_or_make_eval_set(train_params, default_policy(train_params), cfg.data.eval_seed,
                                            cfg.data.eval_episodes)
    probe = probe_to_pytree(fit_ridge(encode_all(model.encoder, obs_eval).reshape(-1, cfg.model.latent_dim),
                                      np.asarray(gt.agent_pos).reshape(-1, 2)))  # for drawing only
    head = load_distance_head(heads, run_dir.name, cfg.model.latent_dim)
    cem = CEMConfig(horizon=args.horizon, n_samples=args.n_samples, n_elites=args.n_elites, n_iters=args.n_iters)
    suite = PlanningSuite(model, params, cem, distance_head=head)
    state = suite.state
    env_state, _ = reset(jax.random.key(task["key"]), params)
    env_state = env_state.replace(walls=jnp.asarray(task["walls"]), agent_pos=jnp.asarray(task["start"], jnp.float32),
                                  goal_pos=jnp.asarray(task["goal"], jnp.float32))
    obs = render(env_state, params)
    z_goal = suite.encode(state, goal_observation(env_state, params))
    z = suite.encode(state, obs)
    s = suite.filter(state, suite.init_belief(state), z, jnp.zeros(2))
    plan = jnp.zeros((args.horizon, 2))
    imagine = jax.jit(lambda st, start, a: decode_positions(suite.model_rollout(st, start, a), probe))
    key = jax.random.key(0)
    path, plans, reached = [np.asarray(env_state.agent_pos)], [], False
    for _ in range(args.max_steps):
        key, k_plan, k_step = jax.random.split(key, 3)
        rf, cf, m, start, goal = suite.plan_inputs("distance", state, probe, env_state, s, z, z_goal, suite.head_state)
        actions, _ = cem_plan(k_plan, cem, rf, cf, m, start, goal, plan)
        plans.append(np.asarray(imagine(state, start, actions)))
        env_state, obs, info = step(k_step, env_state, actions[0], params)
        z = suite.encode(state, obs)
        s = suite.filter(state, s, z, actions[0])
        plan = shift_plan(actions)
        path.append(np.asarray(env_state.agent_pos))
        if bool(info["success"]):
            reached = True
            break
    return {"path": np.array(path), "plans": np.array(plans), "reached": reached, "steps": len(plans)}


def draw(ax, task, ep, t, title):
    ax.cla()
    ax.add_patch(Rectangle((0, 0), 1, 1, color="#f4f1ea", zorder=0))
    for x0, y0, x1, y1 in active(task["walls"]):
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, color="#3b3b3b", zorder=1))
    ax.plot(*task["goal"], marker="*", ms=18, color="#f2c80c", mec="k", zorder=5)
    te = min(t, ep["steps"])
    p = ep["path"][: te + 1]
    ax.plot(p[:, 0], p[:, 1], color=BLUE, lw=2.2, zorder=3)
    if t < ep["steps"]:
        pl = np.concatenate([ep["path"][t][None], ep["plans"][t]])
        ax.plot(pl[:, 0], pl[:, 1], color=RED, lw=2.2, ls=(0, (2, 1.5)), zorder=4)
    ax.add_patch(Circle(ep["path"][te], 0.05, color="#f2a30c", ec="k", lw=1, zorder=6))
    status = (f"reached in {ep['steps']} ✓" if ep["reached"] else f"not reached in {ep['steps']} ✗") if t >= ep["steps"] \
        else f"step {t}"
    ax.set_title(f"{title}\n{status}", fontsize=8)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


def main(args: Args) -> None:
    runs = {}
    for d in sorted(args.variants.iterdir()):
        m = re.match(r"^\d{4}-\d{2}-\d{2}-(?P<model>.+)-s(?P<seed>\d+)$", d.name)
        if m and int(m["seed"]) == args.seed and m["model"] in args.models:
            runs[m["model"]] = d
    cfg = load_config(runs[args.models[0]])
    params = env_params(dataclasses.replace(cfg, data=dataclasses.replace(cfg.data, maze_seed=args.maze_seed)))
    (args.out / "episodes").mkdir(parents=True, exist_ok=True)
    tf = args.out / "tasks.npz"
    if tf.exists():
        f = np.load(tf, allow_pickle=True)
        tasks = list(f["tasks"])
    else:
        tasks = pick_tasks(params, args)
        np.savez(tf, tasks=np.array(tasks, dtype=object))
    eps = {}
    for mname in args.models:
        for i, task in enumerate(tasks):
            tag = f"{mname}:{i}"
            cache = args.out / "episodes" / f"{mname}-{i}.npz"
            if args.only and tag not in args.only:
                continue
            if args.select and not args.only and not cache.exists():  # draw from the episodes already run
                continue
            if cache.exists():
                f = np.load(cache)
                ep = {"path": f["path"], "plans": f["plans"], "reached": bool(f["reached"]), "steps": int(f["steps"])}
            else:
                ep = run_episode(args, runs[mname], args.heads, task, params)
                np.savez_compressed(cache, **{k: np.asarray(v) for k, v in ep.items()})
            eps[(mname, i)] = ep
            print(f"{NAMES.get(mname, mname)}, maze {i + 1} (shortest {task['steps']}): "
                  f"{'reached' if ep['reached'] else 'not reached'} in {ep['steps']} steps", flush=True)
    if args.only:
        return
    if args.select:
        return draw_selected(args, tasks, eps)
    T = max(e["steps"] for e in eps.values()) + 2 * args.fps
    fig, axes = plt.subplots(len(args.models), len(tasks), figsize=(3.2 * len(tasks), 3.7 * len(args.models)), dpi=80,
                             squeeze=False)
    fig.text(0.5, 0.01, "★ goal · blue: path so far · red dashes: route the planner imagines right now · "
             "mazes never seen in training", ha="center", fontsize=9, color="#444")

    def frame(t):
        for r, mname in enumerate(args.models):
            for c, task in enumerate(tasks):
                draw(axes[r, c], task, eps[(mname, c)], t,
                     f"{NAMES.get(mname, mname)}\nmaze {c + 1}, shortest route {task['steps']}")

    fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.06, wspace=0.05, hspace=0.3)
    FuncAnimation(fig, frame, frames=T).save(args.out / "mazes.gif", writer=PillowWriter(fps=args.fps))
    frame(T - 1)
    fig.savefig(args.out / "final.png", dpi=100)
    plt.close(fig)
    rows = "\n".join(f"| {NAMES.get(m, m)} | " + " | ".join(
        f"{'✓' if eps[(m, i)]['reached'] else '✗'} {eps[(m, i)]['steps']}" for i in range(len(tasks))) + " |" for m in args.models)
    (args.out / "config.json").write_text(json.dumps({k: str(v) if isinstance(v, pathlib.Path) else v
                                                     for k, v in dataclasses.asdict(args).items()}, indent=2))
    (args.out / "README.md").write_text(
        f"# Planning in unseen procedural mazes (visualisation)\n\nWorld models `{args.variants}` (seed {args.seed}), "
        f"distance heads `{args.heads}`, held-out mazes (maze_seed {args.maze_seed}), CEM H = {args.horizon}, "
        "replanning every step. Mazes and start/goal pairs are the first that met the route-length range, not chosen "
        "by outcome.\n\n| model | " + " | ".join(f"maze {i + 1} (shortest {t['steps']})" for i, t in enumerate(tasks)) +
        " |\n|---|" + "---|" * len(tasks) + "\n" + rows + "\n\n`mazes.gif`, `final.png`.\n")
    print(f"-> {args.out}")


def draw_selected(args: Args, tasks, eps) -> None:
    """Rows: models; columns: the first success and the first failure of that model (maze order)."""
    panels = []
    for m in args.models:
        ok = [i for i in range(len(tasks)) if (m, i) in eps and eps[(m, i)]["reached"]]
        bad = [i for i in range(len(tasks)) if (m, i) in eps and not eps[(m, i)]["reached"]]
        panels.append([(m, ok[0] if ok else None, "success"), (m, bad[0] if bad else None, "failure")])
    used = [e for row in panels for (m, i, _) in row if i is not None for e in [eps[(m, i)]]]
    T = max(e["steps"] for e in used) + 2 * args.fps
    fig, axes = plt.subplots(len(args.models), 2, figsize=(7.0, 3.9 * len(args.models)), dpi=90, squeeze=False)
    fig.text(0.5, 0.01, "★ goal · blue: path so far · red dashes: route the planner imagines right now · "
             "mazes never seen in training", ha="center", fontsize=8, color="#444")

    def frame(t):
        for r, row in enumerate(panels):
            for c, (m, i, kind) in enumerate(row):
                ax = axes[r, c]
                if i is None:
                    ax.cla(), ax.axis("off")
                    ax.set_title(f"{NAMES.get(m, m)}\nno {kind} among {len(tasks)} mazes", fontsize=8)
                    continue
                draw(ax, tasks[i], eps[(m, i)], t,
                     f"{NAMES.get(m, m)}: a {kind}\nmaze {i + 1}, shortest route {tasks[i]['steps']}")

    fig.subplots_adjust(left=0.02, right=0.98, top=0.93, bottom=0.05, wspace=0.08, hspace=0.3)
    FuncAnimation(fig, frame, frames=T).save(args.out / "mazes.gif", writer=PillowWriter(fps=args.fps))
    frame(T - 1)
    fig.savefig(args.out / "final.png", dpi=100)
    plt.close(fig)
    rows = "\n".join(f"| {NAMES.get(m, m)} | " + " | ".join(
        (f"{'✓' if eps[(m, i)]['reached'] else '✗'} {eps[(m, i)]['steps']}" if (m, i) in eps else "not run")
        for i in range(len(tasks))) + " |" for m in args.models)
    (args.out / "config.json").write_text(json.dumps({k: str(v) if isinstance(v, pathlib.Path) else v
                                                     for k, v in dataclasses.asdict(args).items()}, indent=2))
    (args.out / "README.md").write_text(
        f"# Planning in unseen procedural mazes: a success and a failure per model\n\nWorld models `{args.variants}` "
        f"(seed {args.seed}), distance heads `{args.heads}`, held-out mazes (maze_seed {args.maze_seed}), CEM H = "
        f"{args.horizon}, replanning every step. {len(tasks)} mazes with shortest routes {args.min_steps}–"
        f"{args.max_steps_route} steps, taken in order; the GIF shows each model's first success and first failure.\n\n"
        "| model | " + " | ".join(f"maze {i + 1} ({t['steps']})" for i, t in enumerate(tasks)) + " |\n|---|"
        + "---|" * len(tasks) + "\n" + rows + "\n\n`mazes.gif`, `final.png`.\n")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main(tyro.cli(Args))
