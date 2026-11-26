"""Plan on held-out mazes with the two-level grid world model (theory-notes §15).

    uv run python scripts/hier_planning.py <grid-wm run> --top <hier-top run> --head <grid-planning folder>
    ... --compare experiments/2026-11-25-grid-planning-3     # paired test vs a flat run (same episodes)

Same 128 episodes as scripts/grid_planning.py (seed 1, held-out bank maze_seed = 1, goals 'any', T = 100).
Low level: CEM 256/32/5 over primitive actions, horizon --lo-horizon, replanning every --replan-every
steps. Top level: CEM over --hi-horizon macro-action codes every --hi-every low-level plans.

Also reports how good the subgoals were (decoded by the patch position probe, ground truth for
evaluation only): their distance from the agent in steps, whether they sit inside a wall, and how
often the top level was bypassed because the goal was near.
"""

from __future__ import annotations

import dataclasses
import datetime
import json
import math
import pathlib
import sys
import time
import types

import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
import tyro
from flax import nnx

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import grid_planning as gp  # noqa: E402
import hier_train as ht  # noqa: E402
import m4_planning as m4  # noqa: E402
from third_brain.env import stage2  # noqa: E402
from third_brain.env.dynamics import overlaps_wall  # noqa: E402
from third_brain.planning import CEMConfig  # noqa: E402
from third_brain.planning.hierarchical import HierConfig, HierSuite  # noqa: E402
from third_brain.planning.latent import decode_patch_positions  # noqa: E402


@dataclasses.dataclass(frozen=True)
class Args:
    run: tyro.conf.Positional[pathlib.Path]  # grid world model (low level)
    top: pathlib.Path  # scripts/hier_train.py output
    head: pathlib.Path  # grid-planning folder with the distance head (as grid_planning --head)
    compare: pathlib.Path | None = None  # flat grid-planning folder to pair with (mode 'distance', H = --compare-h)
    compare_h: int | None = None  # flat run's horizon to pair with (default: --lo-horizon)
    lo_horizon: int = 16
    hi_horizon: int = 4
    replan_every: int = 4
    hi_every: int = 2
    w_goal: float = 0.1
    code_tau: float = 2.0
    code_alpha: float = 1.0
    code_bound: float = 3.0
    hi_init_std: float = 1.0
    near_goal: float = 12.0
    subgoal_index: int = 0
    hi_space: str = "actions"  # top-level search: "actions" (action chunks, encoded; default) or "codes" (first runs)
    warm_from_top: bool = False  # low level starts from the top plan's actions (tracking; hi_space actions)
    track: float = 0.0  # λ: penalty λ · mean ‖a − a_top‖² for deviating from the top plan's actions
    no_goal_pull: bool = False  # drop the w_goal term while the top level is active
    conf_weight: bool = False  # weight the subgoal by the top level's confidence (1/σ²-style, see HierConfig)
    var_ref: float | None = None  # None: median v on real action chunks of held-out mazes (estimated here)
    var_topk: int = 4
    n_samples: int = 256
    n_elites: int = 32
    n_iters: int = 5
    episodes: int = 128
    chunk: int = 8
    group: int = 64
    episode_len: int = 100
    seed: int = 1
    goal_mode: str = "any"
    maze_seed: int = 1
    goal_steps: tuple[int, int] | None = None  # stress set (grid_planning.episode_keys); pair with a flat run on the same set
    probe_episodes: int = 48
    probe_steps: int = 3000
    out_root: pathlib.Path = pathlib.Path("experiments")


def load_head(folder: pathlib.Path, P: int, D: int):
    hc = json.loads((folder / "config.json").read_text())
    head = gp.make_head(hc.get("head_arch", "transformer"), P, D, hc["out_dim"], hc["head_width"], hc["head_depth"],
                        hc.get("head_hidden", 512), 0, hc.get("prop_iters", 40), hc.get("prop_feat", 16))
    _, abstract = nnx.split(head)
    nnx.update(head, ocp.StandardCheckpointer().restore((folder / "head").resolve(), abstract))
    return head


def estimate_var_ref(wm, top, params, topk: int, n: int = 16, key=jax.random.key(777)) -> float:
    """Median of v (the planner's subgoal-confidence statistic) on real action chunks of held-out mazes."""
    from third_brain.data import default_policy, rollout_batch
    T = top.stride
    obs, act, _ = rollout_batch(key, params, default_policy(params), T, n)
    enc = nnx.jit(lambda e, x: e(x.astype(jnp.float32) / 255.0))
    z0 = jnp.stack([enc(wm.encoder, obs[i, 0]) for i in range(n)])  # (n, P, D)

    def v_of(t, zz, aa):
        _, lv = t(zz, t.encode(aa))
        return jnp.mean(jax.lax.top_k(jnp.exp(lv).mean(-1), topk)[0], -1)
    return float(np.median(np.asarray(nnx.jit(v_of)(top, z0, act))))


def mcnemar(x, y):
    n10 = int(sum(1 for i, j in zip(x, y) if i and not j))
    n01 = int(sum(1 for i, j in zip(x, y) if j and not i))
    n = n10 + n01
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(n10, n01) + 1)) / 2 ** n) if n else 1.0
    return {"only_flat": n10, "only_hier": n01, "p": p}


def main(a: Args) -> pathlib.Path:
    base = f"{datetime.date.today():%Y-%m-%d}-hier-planning"
    out, i = a.out_root / base, 2
    while out.exists():
        out, i = a.out_root / f"{base}-{i}", i + 1
    out.mkdir(parents=True)
    (out / "config.json").write_text(json.dumps({k: (str(v) if isinstance(v, pathlib.Path) else v)
                                                 for k, v in dataclasses.asdict(a).items()}, indent=2))
    wm, wa = gp.load_wm(a.run)
    P, D = wm.encoder.n_patches, wm.encoder.latent_dim
    top, tcfg = ht.load_top(a.top, P, D)
    head = load_head(a.head, P, D)
    p_train = stage2(layout="procedural", maze_layouts=wa.maze_layouts, maze_seed=0)
    p_test = dataclasses.replace(stage2(layout="procedural", maze_layouts=wa.maze_layouts, maze_seed=a.maze_seed),
                                 goal_mode=a.goal_mode)
    cfg = HierConfig(
        lo=CEMConfig(horizon=a.lo_horizon, n_samples=a.n_samples, n_elites=a.n_elites, n_iters=a.n_iters),
        hi=(CEMConfig(horizon=a.hi_horizon * top.stride, n_samples=a.n_samples, n_elites=a.n_elites, n_iters=a.n_iters)
            if a.hi_space == "actions" else
            CEMConfig(horizon=a.hi_horizon, action_dim=top.macro_dim, n_samples=a.n_samples, n_elites=a.n_elites,
                      n_iters=a.n_iters, action_low=-a.code_bound, action_high=a.code_bound, init_std=a.hi_init_std,
                      noise_corr=0.0)),
        hi_space=a.hi_space, warm_from_top=a.warm_from_top, track=a.track, no_goal_pull=a.no_goal_pull,
        replan_every=a.replan_every, hi_every=a.hi_every, w_goal=a.w_goal, code_tau=a.code_tau,
        code_alpha=a.code_alpha, near_goal=a.near_goal, subgoal_index=a.subgoal_index, conf_weight=a.conf_weight,
        var_ref=(a.var_ref if a.var_ref is not None else estimate_var_ref(wm, top, p_test, a.var_topk)),
        var_topk=a.var_topk)
    print(f"subgoal confidence: {'on' if a.conf_weight else 'off'}, v_ref = {cfg.var_ref:.4g}", flush=True)
    suite = HierSuite(wm, top, head, p_test, cfg, episode_len=a.episode_len)
    keys = gp.episode_keys(types.SimpleNamespace(seed=a.seed, episodes=a.episodes, group=a.group,
                                                 goal_steps=a.goal_steps), p_test)
    chunks, t0 = [], time.perf_counter()
    for i in range(0, len(keys), a.chunk):
        chunks.append(jax.tree.map(np.asarray, suite.run_keys(keys[i:i + a.chunk])))
        done = min(i + a.chunk, len(keys))
        el = time.perf_counter() - t0
        print(f"  {done}/{len(keys)} episodes, {el / 60:.1f} min, about {el / done * (len(keys) - done) / 60:.0f} min left "
              f"(success so far {np.mean([c['success'].any(1).mean() for c in chunks]):.2f})", flush=True)
    o = {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
    s = m4.summarise(o, p_test.goal_radius)
    r = s["reached"]
    steps = m4.true_steps(p_test, o["pos"][:, 0], o["goal"], walls=o["walls"])
    by = {f"{lo}-{hi}": float(r[(steps >= lo) & (steps < hi)].mean()) if ((steps >= lo) & (steps < hi)).any() else None
          for lo, hi in m4.STEP_BINS}

    # subgoal quality (evaluation only: patch probe fitted on ground truth)
    probe, pst = gp.fit_position_probe(wm, p_train, p_test, types.SimpleNamespace(
        probe_episodes=a.probe_episodes, probe_steps=a.probe_steps, head_seed=0))
    sub_pos = np.asarray(jax.jit(lambda x: decode_patch_positions(x, probe))(jnp.asarray(o["subgoals"])))  # (E, n_hi, 2)
    step_len = p_test.v_max * p_test.dt
    per = a.replan_every * a.hi_every
    agent_at_plan = o["pos"][:, :-1:per][:, :sub_pos.shape[1]]  # (E, n_hi, 2)
    in_wall = np.asarray(jax.vmap(jax.vmap(lambda p, w: overlaps_wall(p, w, p_test.r_agent), in_axes=(0, None)))(
        jnp.asarray(sub_pos), jnp.asarray(o["walls"])))
    active = ~o["bypass"]
    # don't count subgoals planned after the episode was already solved
    succ_cum = np.maximum.accumulate(o["success"], axis=1)
    idx = np.minimum(np.arange(sub_pos.shape[1]) * per, o["success"].shape[1] - 1)
    reached_before = succ_cum[:, idx]
    use = active & ~reached_before
    v_use = o["sub_var"][use]
    hi_v = v_use > np.median(v_use)
    sub = {"subgoal_dist_steps": float(np.linalg.norm(sub_pos - agent_at_plan, axis=-1)[use].mean() / step_len),
           "subgoal_in_wall_low_var": float(in_wall[use][~hi_v].mean()),
           "subgoal_in_wall_high_var": float(in_wall[use][hi_v].mean()),
           "w_sub_mean": float(o["w_sub"][use].mean()), "var_ref": cfg.var_ref,
           "wall_push_rate": gp.wall_push_rate(o["pos"], o["walls"], o["success"], p_test),
           **gp.progress_stats(p_test, o),
           "subgoal_in_wall": float(in_wall[use].mean()), "bypass_rate": float(o["bypass"][~reached_before].mean()),
           **pst}
    row = {"kind": "plan", "mode": "hier", "H_lo": a.lo_horizon, "H_hi": a.hi_horizon, "stride": top.stride,
           "success": float(r.mean()), "final_dist": float(s["final_dist"].mean()), "success_by_true_steps": by,
           "reached": r.astype(int).tolist(), "true_steps": np.asarray(steps).tolist(), **sub,
           "seconds": time.perf_counter() - t0}
    if a.compare is not None:
        flat = [json.loads(line) for line in (a.compare / "metrics.jsonl").read_text().splitlines()]
        flat = [f for f in flat if f.get("kind") == "plan" and f.get("mode") == "distance" and f["H"] == (a.compare_h or a.lo_horizon)]
        if flat and "reached" in flat[0] and len(flat[0]["reached"]) == len(row["reached"]):
            row["paired_vs_flat"] = {"flat_success": flat[0]["success"], **mcnemar(flat[0]["reached"], row["reached"])}
    (out / "metrics.jsonl").write_text(json.dumps(row) + "\n")
    np.savez_compressed(out / "episodes.npz", pos=o["pos"], goal=o["goal"], walls=o["walls"], success=o["success"],
                        bypass=o["bypass"], w_sub=o["w_sub"], sub_var=o["sub_var"], head_dist=o["head_dist"])
    pv = row.get("paired_vs_flat")
    paired = (f"\n\nPaired with the flat planner (`{a.compare}`, distance mode, H = {a.compare_h or a.lo_horizon}): flat "
              f"{pv['flat_success']:.3f}; only flat {pv['only_flat']}, only hierarchy {pv['only_hier']}, exact McNemar "
              f"p = {pv['p']:.3g}." if pv else "")
    (out / "README.md").write_text(
        f"# Two-level planning on held-out mazes (theory-notes §15)\n\nLow level `{a.run}` + head `{a.head}`; top level "
        f"`{a.top}` (Δ = {top.stride}, {tcfg.get('dynamics')}). Low-level CEM {a.n_samples}/{a.n_elites}/{a.n_iters}, "
        f"H = {a.lo_horizon}, replan every {a.replan_every}; top level H = {a.hi_horizon} jumps "
        f"({a.hi_horizon * top.stride} steps; search over {a.hi_space}), replanned every {a.hi_every} low-level plans; w_goal = {a.w_goal}, code "
        f"penalty α = {a.code_alpha}, τ = {a.code_tau}; top level bypassed within {a.near_goal} head steps of the goal.\n\n"
        "**Hypothesis:** splitting the horizon across two levels lifts success above the flat planner (0.41 at every H), "
        "most for goals 16+ steps away.\n\n"
        f"| success | final distance | goals 0–16 | 16–32 | 32–48 |\n|---|---|---|---|---|\n| {row['success']:.3f} | "
        f"{row['final_dist']:.3f} | {by.get('0-16')} | {by.get('16-32')} | {by.get('32-48')} |" + paired +
        f"\n\nSubgoals (decoded by the patch probe, evaluation only): {sub['subgoal_dist_steps']:.1f} steps from the "
        f"agent on average, {100 * sub['subgoal_in_wall']:.1f}% inside a wall ({100 * sub['subgoal_in_wall_low_var']:.1f}% of "
        f"the more confident half, {100 * sub['subgoal_in_wall_high_var']:.1f}% of the less confident half; confidence "
        f"weighting {'on' if a.conf_weight else 'off'}, mean w_sub {sub['w_sub_mean']:.2f}); top level bypassed (goal near) in "
        f"{100 * sub['bypass_rate']:.0f}% of top-level plans. Wall pushing (touching a wall, barely moving): "
        f"{100 * sub['wall_push_rate']:.1f}% of steps before success. Tracking the top plan: warm start "
        f"{a.warm_from_top}, λ = {a.track}, goal pull {'off' if a.no_goal_pull else 'on'} while the top level is active."
        f" Progress (true maze steps to the goal): {100 * sub['route_covered_best_mean']:.0f}% of the route covered at "
        f"best on average; {sub['steps_to_go_final_mean']:.1f} steps to go at the end, {sub['steps_to_go_best_mean']:.1f} "
        "at best. Trajectories: `episodes.npz`."
        "\n\n**Conclusion:** (to fill in)\n")
    print(f"wall pushing: {100 * sub['wall_push_rate']:.1f}% of steps before success; tracking: warm start "
          f"{a.warm_from_top}, λ = {a.track}, goal pull {'off' if a.no_goal_pull else 'on'} while the top level is active",
          flush=True)
    print(f"progress: route covered at best {100 * sub['route_covered_best_mean']:.0f}% on average; steps to go at the "
          f"end {sub['steps_to_go_final_mean']:.1f}, at best {sub['steps_to_go_best_mean']:.1f}", flush=True)
    print(f"hier success {row['success']:.3f}  final {row['final_dist']:.3f}  by true steps {by}  "
          f"subgoals: {sub['subgoal_dist_steps']:.1f} steps away, {100 * sub['subgoal_in_wall']:.1f}% in walls "
          f"(confident half {100 * sub['subgoal_in_wall_low_var']:.1f}%, doubtful half "
          f"{100 * sub['subgoal_in_wall_high_var']:.1f}%), mean w_sub {sub['w_sub_mean']:.2f}, bypass "
          f"{100 * sub['bypass_rate']:.0f}%", flush=True)
    if pv:
        print(f"paired vs flat {pv['flat_success']:.3f}: only flat {pv['only_flat']}, only hier {pv['only_hier']}, "
              f"p = {pv['p']:.3g}", flush=True)
    print(f"-> {out}")
    return out


if __name__ == "__main__":
    main(tyro.cli(Args))
