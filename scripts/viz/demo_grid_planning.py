"""GIF: grid world models planning in unseen procedural mazes, one success and one failure each.

    uv run python scripts/viz/demo_grid_planning.py --runs <grid-wm run> [<run> ...] --heads <head folder> [...] \\
        --names grid-P0 [grid-P3 ...]

Mazes and start/goal pairs: `--tasks` (default: the 8 tasks of experiments/2026-11-24-demo-procedural-outcomes, so the
GIF is comparable with the whole-frame models' one). Planning as in scripts/grid_planning.py: CEM, H = 16, replanning
every 4 steps, cost = the step-distance head. The red route is the current plan, imagined by the world model and
decoded (nearest training-maze patch, agent-coloured centroid; for drawing only). Episodes are cached in
<out>/episodes/ (run some with --only, draw later). Writes <out>/mazes.gif, final.png, README.md.
"""

from __future__ import annotations

import dataclasses
import json
import types
import pathlib
import sys

import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import orbax.checkpoint as ocp  # noqa: E402
import tyro  # noqa: E402
from flax import nnx  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "viz"))
import grid_planning as gp  # noqa: E402
import grid_world_model as gw  # noqa: E402
from demo_procedural import draw  # noqa: E402
from third_brain.data import default_policy, rollout_batch  # noqa: E402
from third_brain.env import goal_observation, render, reset, step  # noqa: E402
from third_brain.models.patch import patchify  # noqa: E402
from third_brain.planning import CEMConfig, cem_plan  # noqa: E402
from third_brain.planning.latent import PlanningSuite  # noqa: E402


@dataclasses.dataclass(frozen=True)
class Args:
    runs: tuple[pathlib.Path, ...]
    heads: tuple[pathlib.Path, ...]  # grid_planning.py folders with a trained head, one per run
    names: tuple[str, ...]
    out: pathlib.Path = pathlib.Path("experiments/2026-11-24-demo-grid-planning")
    tasks: pathlib.Path = pathlib.Path("experiments/2026-11-24-demo-procedural-outcomes/tasks.npz")
    horizon: int = 16
    replan_every: int = 4
    n_samples: int = 256
    n_elites: int = 32
    n_iters: int = 5
    max_steps: int = 100
    only: tuple[str, ...] = ()  # e.g. "grid-P0:3": run just these episodes (cached), draw later
    fps: int = 8
    horizons: tuple[int, ...] | None = None  # one planning horizon per entry (default: --horizon for all)
    new_tasks: int = 0  # > 0: draw this many fresh held-out tasks (route length in [min_steps, max_steps_route]) instead of --tasks
    min_steps: int = 16
    max_steps_route: int = 32
    longest: bool = False  # draw each entry's successful episode with the longest shortest-route (one big panel each)


def load_head(folder: pathlib.Path, P: int, D: int):
    hc = json.loads((folder / "config.json").read_text())
    head = gp.make_head(hc.get("head_arch", "transformer"), P, D, hc["out_dim"], hc["head_width"], hc["head_depth"],
                        hc.get("head_hidden", 512), 0, hc.get("prop_iters", 40), hc.get("prop_feat", 16))
    _, abstract = nnx.split(head)
    nnx.update(head, ocp.StandardCheckpointer().restore((folder / "head").resolve(), abstract))
    head.sequential = isinstance(head, gp.GridDistanceHead)
    return head


def build(args: Args, run: pathlib.Path, head_dir: pathlib.Path, horizon: int) -> dict:
    wm, wa = gp.load_wm(run)
    P, D = wm.encoder.n_patches, wm.encoder.latent_dim
    head = load_head(head_dir, P, D)
    params = gw.mp.stage2(layout="procedural", maze_layouts=wa.maze_layouts, maze_seed=1)
    p_tr = gw.maze_params(wa, 0)
    # decoder bank, as in the evaluation
    ob, _, gb = rollout_batch(jax.random.key(777), p_tr, default_policy(p_tr), 32, wa.bank_episodes)
    enc = nnx.jit(lambda m, x: m.encoder(x.astype(jnp.float32) / 255.0))
    f = ob.reshape(-1, *ob.shape[2:])
    zb = np.concatenate([np.asarray(enc(wm, f[j:j + 256])) for j in range(0, len(f), 256)])
    pxb = np.asarray(patchify(jnp.asarray(f, jnp.float32) / 255, wa.patch))
    wb, _ = gw.mp.labels(gw.wall_free_state(jnp.asarray(gb.walls).reshape(-1, *gb.walls.shape[2:])), p_tr, wa.patch)
    dec = gw.Decoder(zb, pxb, wb, p_tr.agent_colour, wa.patch)
    cem = CEMConfig(horizon=horizon, n_samples=args.n_samples, n_elites=args.n_elites, n_iters=args.n_iters)
    suite = PlanningSuite(gp.GridAdapter(wm), params, cem, episode_len=args.max_steps, replan_every=args.replan_every,
                          distance_head=head)
    return {"suite": suite, "dec": dec, "params": params, "P": P, "D": D, "cem": cem, "H": horizon,
            "roll": jax.jit(suite.model_rollout)}


def run_episode(args: Args, ctx: dict, task: dict) -> dict:
    suite, dec, params, P, D, cem, H, roll = (ctx[k] for k in ("suite", "dec", "params", "P", "D", "cem", "H", "roll"))
    state = suite.state
    env_state, _ = reset(jax.random.key(int(task["key"])), params)
    env_state = env_state.replace(walls=jnp.asarray(task["walls"]), agent_pos=jnp.asarray(task["start"], jnp.float32),
                                  goal_pos=jnp.asarray(task["goal"], jnp.float32))
    z_goal = suite.encode(state, goal_observation(env_state, params))
    z = suite.encode(state, render(env_state, params))
    s = suite.filter(state, suite.init_belief(state), z, jnp.zeros(2))
    plan = jnp.zeros((H, 2))
    key = jax.random.key(0)
    path, plans, reached, t = [np.asarray(env_state.agent_pos)], [], False, 0
    while t < args.max_steps and not reached:
        key, k_plan, k_step = jax.random.split(key, 3)
        rf, cf, m, start, goal = suite.plan_inputs("distance", state, None, env_state, s, z, z_goal, suite.head_state)
        actions, _ = cem_plan(k_plan, cem, rf, cf, m, start, goal, plan)
        grids = np.asarray(roll(state, start, actions)).reshape(H, P, D)
        route = dec.agent(dec.decode(grids)[0])  # (H, 2), nan where the agent isn't found
        for j in range(args.replan_every):
            plans.append(route[j:])
            env_state, obs, info = step(k_step, env_state, actions[j], params)
            z = suite.encode(state, obs)
            path.append(np.asarray(env_state.agent_pos))
            t += 1
            if bool(info["success"]) or t >= args.max_steps:
                reached = bool(info["success"])
                break
        plan = jnp.concatenate([actions[args.replan_every:], jnp.zeros_like(actions[: args.replan_every])])
    plans = np.stack([np.concatenate([p, np.full((H - len(p), 2), np.nan)]) for p in plans])  # (steps, H, 2)
    return {"path": np.array(path), "plans": plans, "reached": reached, "steps": len(path) - 1}


def main(args: Args) -> None:
    (args.out / "episodes").mkdir(parents=True, exist_ok=True)
    tf = args.out / "tasks.npz"
    if args.new_tasks and not tf.exists():
        from demo_procedural import pick_tasks  # noqa: PLC0415
        sel = types.SimpleNamespace(n_mazes=args.new_tasks, min_steps=args.min_steps, max_steps_route=args.max_steps_route)
        tasks = pick_tasks(gw.mp.stage2(layout="procedural", maze_seed=1), sel)
        np.savez(tf, tasks=np.array(tasks, dtype=object))
    else:
        tasks = list(np.load(tf if tf.exists() else args.tasks, allow_pickle=True)["tasks"])
    horizons = args.horizons or (args.horizon,) * len(args.names)
    eps = {}
    for name, run, head, H in zip(args.names, args.runs, args.heads, horizons):
        ctx = None
        for i, task in enumerate(tasks):
            tag, cache = f"{name}:{i}", args.out / "episodes" / f"{name}-{i}.npz"
            if args.only and tag not in args.only:
                continue
            if cache.exists():
                f = np.load(cache)
                ep = {"path": f["path"], "plans": f["plans"], "reached": bool(f["reached"]), "steps": int(f["steps"])}
            else:
                ctx = ctx or build(args, run, head, H)
                ep = run_episode(args, ctx, task)
                np.savez_compressed(cache, **{k: np.asarray(v) for k, v in ep.items()})
            eps[(name, i)] = ep
            print(f"{name}, maze {i + 1} (shortest {task['steps']}): {'reached' if ep['reached'] else 'not reached'} "
                  f"in {ep['steps']} steps", flush=True)
    if args.only:
        return
    if args.longest:
        return draw_longest(args, tasks, eps)
    panels = []
    for nm in args.names:
        ok = [i for i in range(len(tasks)) if eps[(nm, i)]["reached"]]
        bad = [i for i in range(len(tasks)) if not eps[(nm, i)]["reached"]]
        panels.append([(nm, ok[0] if ok else None, "success"), (nm, bad[0] if bad else None, "failure")])
    used = [eps[(nm, i)] for row in panels for (nm, i, _) in row if i is not None]
    T = max(e["steps"] for e in used) + 2 * args.fps
    fig, axes = plt.subplots(len(args.names), 2, figsize=(7.0, 3.9 * len(args.names)), dpi=90, squeeze=False)
    fig.text(0.5, 0.01, "★ goal · blue: path so far · red dashes: route the planner imagines (decoded) · mazes never seen "
             "in training", ha="center", fontsize=8, color="#444")

    def frame(t):
        for r, row in enumerate(panels):
            for c, (nm, i, kind) in enumerate(row):
                ax = axes[r, c]
                if i is None:
                    ax.cla(), ax.axis("off")
                    ax.set_title(f"{nm}\nno {kind} among {len(tasks)} mazes", fontsize=8)
                    continue
                draw(ax, tasks[i], eps[(nm, i)], t, f"{nm}: a {kind}\nmaze {i + 1}, shortest route {tasks[i]['steps']}")

    fig.subplots_adjust(left=0.02, right=0.98, top=0.93, bottom=0.05, wspace=0.08, hspace=0.3)
    FuncAnimation(fig, frame, frames=T).save(args.out / "mazes.gif", writer=PillowWriter(fps=args.fps))
    frame(T - 1)
    fig.savefig(args.out / "final.png", dpi=100)
    plt.close(fig)
    rows = "\n".join(f"| {nm} | " + " | ".join(f"{'✓' if eps[(nm, i)]['reached'] else '✗'} {eps[(nm, i)]['steps']}"
                                               for i in range(len(tasks))) + " |" for nm in args.names)
    (args.out / "README.md").write_text(
        "# Grid world models planning in unseen mazes: a success and a failure each\n\n"
        + "\n".join(f"- {nm}: world model `{r}`, head `{h}`" for nm, r, h in zip(args.names, args.runs, args.heads))
        + f"\n\nTasks `{args.tasks}` (the whole-frame models' GIF used the same ones). CEM H = {args.horizon}, replanning "
        f"every {args.replan_every} steps, {args.max_steps} steps max. The GIF shows each model's first success and first "
        "failure in maze order.\n\n| model | " + " | ".join(f"maze {i + 1} ({t['steps']})" for i, t in enumerate(tasks))
        + " |\n|---|" + "---|" * len(tasks) + "\n" + rows + "\n\n`mazes.gif`, `final.png`.\n")
    print(f"-> {args.out}")


def draw_longest(args: Args, tasks, eps) -> None:
    """All entries on ONE maze: the longest maze (by shortest route) solved by at least half of the entries,
    else by at least one. Entries that fail it are shown failing, so the panels compare like for like.
    Four entries are drawn 2 × 2 (rows: first and second pair of --names), otherwise in one row."""
    names = args.names
    solved = {i: sum(1 for nm in names if (nm, i) in eps and eps[(nm, i)]["reached"]) for i in range(len(tasks))}
    best = None
    for need in (max(1, (len(names) + 1) // 2), 1):
        cand = [i for i, k in solved.items() if k >= need]
        if cand:
            best = max(cand, key=lambda i: (tasks[i]["steps"], solved[i]))
            break
    if best is None:
        print("no successes to draw")
        return
    pick = {nm: best for nm in names}
    used = [eps[(nm, i)] for nm, i in pick.items() if i is not None]
    if not used:
        print("no successes to draw")
        return
    T = max(e["steps"] for e in used) + 3 * args.fps
    nr, nc = (2, 2) if len(names) == 4 else (1, len(names))
    fig, axes = plt.subplots(nr, nc, figsize=(4.6 * nc, 5.0 * nr + 0.3), dpi=100, squeeze=False)
    axes = axes.reshape(1, -1)
    fig.text(0.5, 0.015, "★ goal · blue: path so far · red dashes: the route it imagines right now · a maze it has never "
             "seen", ha="center", fontsize=9, color="#444")

    def frame(t):
        for c, nm in enumerate(names):
            ax, i = axes[0, c], pick[nm]
            if i is None:
                ax.cla(), ax.axis("off")
                ax.set_title(f"{nm}: no success", fontsize=10)
                continue
            draw(ax, tasks[i], eps[(nm, i)], t, nm)
        fig.suptitle(f"The same unseen maze for all: shortest possible route {tasks[best]['steps']} steps", fontsize=11)

    fig.subplots_adjust(left=0.02, right=0.98, top=0.9 if nr == 2 else 0.84, bottom=0.05, wspace=0.08, hspace=0.25)
    FuncAnimation(fig, frame, frames=T).save(args.out / "longest.gif", writer=PillowWriter(fps=args.fps))
    frame(T - 1)
    fig.savefig(args.out / "longest.png", dpi=100)
    plt.close(fig)
    lines = "\n".join(f"- {nm}: maze {best + 1} (shortest route {tasks[best]['steps']}): "
                       + (f"reached in {eps[(nm, best)]['steps']} steps" if eps[(nm, best)]["reached"] else "not reached")
                       for nm in names)
    table = "\n".join(f"| {nm} | " + " | ".join(("✓ " + str(eps[(nm, i)]["steps"]) if eps[(nm, i)]["reached"] else "✗")
                                              if (nm, i) in eps else "–" for i in range(len(tasks))) + " |" for nm in names)
    (args.out / "README.md").write_text(
        f"# Longest solved maze\n\n{len(tasks)} held-out tasks with shortest routes {args.min_steps}–{args.max_steps_route}"
        f" steps; replanning every {args.replan_every} steps. Shown (`longest.gif`):\n\n{lines}\n\n| entry | "
        + " | ".join(f"{i + 1} ({t['steps']})" for i, t in enumerate(tasks)) + " |\n|---|" + "---|" * len(tasks)
        + "\n" + table + "\n")
    print(lines)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main(tyro.cli(Args))
