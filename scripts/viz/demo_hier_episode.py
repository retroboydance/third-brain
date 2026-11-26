"""GIF of one two-level planning episode (theory-notes §15): path, the low level's imagined route, the top
level's imagined jumps and the current subgoal, all decoded to positions by the patch probe (evaluation only).

    uv run python scripts/viz/demo_hier_episode.py <grid-wm run> --top <hier-top run> --head <grid-planning folder> \\
        --goal-steps 32 48 --episode-len 150 --lo-horizon 8 --hi-horizon 8 --conf-weight --index 24

Replays episode --index of the same episode set as scripts/hier_planning.py. It runs the episode inside its
original batch of --chunk episodes (same shapes, so the GPU repeats the same computation), then checks the
outcome against the planning run if --check points at it.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib
import sys
import types

import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import tyro  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import grid_planning as gp  # noqa: E402
import hier_planning as hp  # noqa: E402
import hier_train as ht  # noqa: E402
import m4_planning as m4  # noqa: E402
from third_brain.env import stage2  # noqa: E402
from third_brain.planning import CEMConfig  # noqa: E402
from third_brain.planning.hierarchical import HierConfig, HierSuite  # noqa: E402
from third_brain.planning.latent import decode_patch_positions  # noqa: E402

BLUE, RED, PURPLE = "#1f5fa8", "#c8102e", "#7b3fa0"


@dataclasses.dataclass(frozen=True)
class Args:
    run: tyro.conf.Positional[pathlib.Path]
    top: pathlib.Path
    head: pathlib.Path
    index: int = 24  # episode within the set
    check: pathlib.Path | None = None  # hier-planning folder: confirm the replay reproduces its outcome
    goal_steps: tuple[int, int] | None = (32, 48)
    episode_len: int = 150
    lo_horizon: int = 8
    hi_horizon: int = 8
    replan_every: int = 4
    hi_every: int = 2
    w_goal: float = 0.1
    near_goal: float = 12.0
    conf_weight: bool = True
    var_ref: float | None = None
    var_topk: int = 4
    n_samples: int = 256
    n_elites: int = 32
    n_iters: int = 5
    episodes: int = 128
    chunk: int = 8
    group: int = 64
    seed: int = 1
    goal_mode: str = "any"
    maze_seed: int = 1
    fps: int = 8
    routes: bool = True  # False (--no-routes): run the planner unchanged (exact replay) and draw path + subgoals only;
    # recording the imagined routes changes the compiled program, and closed-loop planning amplifies the rounding
    out: pathlib.Path = pathlib.Path("experiments/2026-11-26-demo-hier-stress")


def active(walls):
    return [w for w in np.asarray(walls) if w[0] > -5]


def main(a: Args) -> None:
    a.out.mkdir(parents=True, exist_ok=True)
    wm, wa = gp.load_wm(a.run)
    P, D = wm.encoder.n_patches, wm.encoder.latent_dim
    top, _ = ht.load_top(a.top, P, D)
    head = hp.load_head(a.head, P, D)
    p_train = stage2(layout="procedural", maze_layouts=wa.maze_layouts, maze_seed=0)
    p_test = dataclasses.replace(stage2(layout="procedural", maze_layouts=wa.maze_layouts, maze_seed=a.maze_seed),
                                 goal_mode=a.goal_mode)
    cfg = HierConfig(lo=CEMConfig(horizon=a.lo_horizon, n_samples=a.n_samples, n_elites=a.n_elites, n_iters=a.n_iters),
                     hi=CEMConfig(horizon=a.hi_horizon * top.stride, n_samples=a.n_samples, n_elites=a.n_elites,
                                  n_iters=a.n_iters),
                     replan_every=a.replan_every, hi_every=a.hi_every, w_goal=a.w_goal, near_goal=a.near_goal,
                     conf_weight=a.conf_weight,
                     var_ref=a.var_ref if a.var_ref is not None else hp.estimate_var_ref(wm, top, p_test, a.var_topk),
                     var_topk=a.var_topk, record=a.routes)
    suite = HierSuite(wm, top, head, p_test, cfg, episode_len=a.episode_len)
    keys = gp.episode_keys(types.SimpleNamespace(seed=a.seed, episodes=a.episodes, group=a.group,
                                                 goal_steps=a.goal_steps), p_test)
    c0 = (a.index // a.chunk) * a.chunk
    o = jax.tree.map(np.asarray, suite.run_keys(keys[c0:c0 + a.chunk]))
    o = {k: v[a.index - c0] for k, v in o.items()}
    steps_true = int(m4.true_steps(p_test, o["pos"][:1], o["goal"][None], walls=o["walls"][None])[0])
    succ = o["success"]
    reached = bool(succ.any())
    T_end = int(succ.argmax()) + 1 if reached else len(succ)
    print(f"episode {a.index}: shortest route {steps_true} steps; {'reached in ' + str(T_end) if reached else 'not reached'}",
          flush=True)
    if a.check is not None:
        row = json.loads((a.check / "metrics.jsonl").read_text().splitlines()[-1])
        print(f"planning run says: {'reached' if row['reached'][a.index] else 'not reached'} "
              f"({'reproduced' if bool(row['reached'][a.index]) == reached else 'NOT reproduced'})", flush=True)

    probe, _ = gp.fit_position_probe(wm, p_train, p_test, types.SimpleNamespace(probe_episodes=48, probe_steps=3000,
                                                                                 head_seed=0))
    dec = jax.jit(lambda x: decode_patch_positions(x, probe))
    sub_pos = np.asarray(dec(jnp.asarray(o["subgoals"])))  # (n_hi, 2)
    if a.routes:
        hi_pos = np.asarray(dec(jnp.asarray(o["hi_route"])))  # (n_hi, H_hi, 2)
        lo_pos = np.asarray(dec(jnp.asarray(o["lo_route"])))  # (n_hi, hi_every, H_lo, 2)
    per_hi, per_lo = a.replan_every * a.hi_every, a.replan_every
    path, goal, walls = o["pos"], o["goal"], active(o["walls"])

    fig, ax = plt.subplots(figsize=(5.6, 6.0), dpi=100)
    legend = ("★ goal · blue: path · red dashes: low level's imagined route\npurple: top level's imagined jumps (8 steps "
              "each) · ◆ current subgoal (hollow: top level off, goal near)" if a.routes else
              "★ goal · blue: path · ◆ current subgoal (hollow: top level off, goal near)\nfaded ◆: earlier subgoals · "
              "exact replay of the planning run (imagined routes not recorded)")
    fig.text(0.5, 0.015, legend, ha="center", fontsize=7.5, color="#444")
    n_frames = T_end + 3 * a.fps

    def frame(t):
        ax.cla()
        ax.add_patch(Rectangle((0, 0), 1, 1, color="#f4f1ea", zorder=0))
        for x0, y0, x1, y1 in walls:
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, color="#3b3b3b", zorder=1))
        ax.plot(*goal, marker="*", ms=18, color="#f2c80c", mec="k", zorder=7)
        te = min(t, T_end)
        ax.plot(path[: te + 1, 0], path[: te + 1, 1], color=BLUE, lw=2.2, zorder=3)
        if t < T_end:
            i, j = te // per_hi, (te % per_hi) // per_lo
            t_hi, t_lo = i * per_hi, i * per_hi + j * per_lo
            if a.routes:
                hr = np.concatenate([path[t_hi][None], hi_pos[i]])
                ax.plot(hr[:, 0], hr[:, 1], color=PURPLE, lw=1.6, alpha=0.8, marker="o", ms=4, zorder=4)
                lr = np.concatenate([path[t_lo][None], lo_pos[i, j]])
                ax.plot(lr[:, 0], lr[:, 1], color=RED, lw=2.2, ls=(0, (2, 1.5)), zorder=5)
            else:  # earlier subgoals, faded
                ax.plot(sub_pos[:i, 0], sub_pos[:i, 1], ls="none", marker="D", ms=5, color=PURPLE, alpha=0.25, zorder=4)
            byp = bool(o["bypass"][i])
            ax.plot(*sub_pos[i], marker="D", ms=10, mfc="none" if byp else PURPLE, mec=PURPLE, mew=2, zorder=6)
            status = f"step {t}" + (" · top level off (goal near)" if byp else f" · subgoal weight {o['w_sub'][i]:.2f}")
        else:
            status = f"reached in {T_end} steps ✓" if reached else f"not reached in {T_end} steps ✗"
        ax.add_patch(Circle(path[te], 0.05, color="#f2a30c", ec="k", lw=1, zorder=8))
        ax.set_title(f"Two-level planner, unseen maze, shortest route {steps_true} steps\n{status}", fontsize=9)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])

    fig.subplots_adjust(left=0.03, right=0.97, top=0.9, bottom=0.08)
    name = f"hier_episode{a.index}" + ("" if a.routes else "_exact")
    FuncAnimation(fig, frame, frames=n_frames).save(a.out / f"{name}.gif", writer=PillowWriter(fps=a.fps))
    frame(n_frames - 1)
    fig.savefig(a.out / f"{name}.png", dpi=100)
    plt.close(fig)
    (a.out / "README.md").write_text(
        f"# Two-level planning: episode {a.index} of the 32–48-step stress set\n\n`{name}.gif`. Shortest route "
        f"{steps_true} steps; {'reached in ' + str(T_end) + ' steps' if reached else 'not reached'}. Low level H = "
        f"{a.lo_horizon}, top level {a.hi_horizon} jumps of {top.stride} steps (searched as action chunks), "
        f"confidence weighting {'on' if a.conf_weight else 'off'}. Routes are decoded imagined latents (patch probe, "
        "evaluation only).\n")
    print(f"-> {a.out / name}.gif")


if __name__ == "__main__":
    main(tyro.cli(Args))
