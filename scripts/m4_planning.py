"""M4 part B3: planning with belief-state models (H3).

    uv run python scripts/m4_planning.py experiments/2026-11-21-m4-variants-2
    uv run python scripts/m4_planning.py <variants dir> --models mlp invariant-innov --horizons 8 16 32 --replan 1 8
    uv run python scripts/m4_planning.py <stage-2 variants dir> --models mlp invariant-innov --horizons 8 16 32 48
    uv run python scripts/m4_planning.py <variants> --modes latent probe distance --distance-heads <train_distance output> \
        --resume <earlier m4-planning folder>   # avenue A: only the new "distance" cells are computed
    uv run python scripts/m4_planning.py --help

H1 (5 seeds) found a trade-off: P3 + innovation keeps imagined latents at the right
scale over long rollouts, but P0 (MLP recurrence) is ≈ 2× more accurate at 16–32
steps. H3 asks which one planning cares about.

For every trained run in the variants folder (<model>-s<seed>) and every planning
horizon H and replanning interval k, run CEM-MPC on the same episodes with
  latent   cost ‖ẑ − z_goal‖² (the method)
  probe    cost ‖probe(ẑ) − p_goal‖² (oracle cost: isolates model error from latent geometry)
and once per (H, k) the true-dynamics oracle. k = 1 is ordinary MPC (every step
corrected by a fresh observation); k = 8 executes 8 actions open loop per plan, so
multi-step model error is no longer corrected away.

Writes experiments/YYYY-MM-DD-m4-planning/: metrics.jsonl (one line per run × H × k × mode),
success.png, final_dist.png, README.md with means ± sd and paired per-seed comparisons.
"""

from __future__ import annotations

import collections
import dataclasses
import datetime
import json
import pathlib
import re
import time

import jax
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import tyro  # noqa: E402

from third_brain.data import default_policy, load_or_make_eval_set  # noqa: E402
from third_brain.planning import CEMConfig  # noqa: E402
from third_brain.planning.latent import PlanningSuite, probe_to_pytree, summarise  # noqa: E402
from third_brain.probes import encode_all, fit_ridge  # noqa: E402
from third_brain.train import env_params, load_checkpoint, load_config  # noqa: E402

LABELS = {"none": "memoryless", "mlp": "P0 mlp", "lru": "P1 lru", "selective": "P2 selective",
          "invariant": "P3 (z input)", "invariant-innov": "P3 + innovation", "invariant-sel": "P3-sel"}
COLOURS = {"none": "#888888", "mlp": "#1f5fa8", "lru": "#2ca02c", "selective": "#9467bd", "invariant": "#c8102e",
           "invariant-innov": "#e8871e", "invariant-sel": "#8c564b"}
RUN_RE = re.compile(r"^\d{4}-\d{2}-\d{2}-(?P<model>.+)-s(?P<seed>\d+)$")


@dataclasses.dataclass(frozen=True)
class Args:
    variants: tyro.conf.Positional[pathlib.Path]  # folder of trained runs named YYYY-MM-DD-<model>-s<seed>
    models: tuple[str, ...] = ("mlp", "invariant", "invariant-innov")
    seeds: tuple[int, ...] | None = None  # only these seeds (default: every trained seed)
    horizons: tuple[int, ...] = (8, 16, 32)
    replan: tuple[int, ...] = (1, 8)  # replan every k steps (k = 1: ordinary MPC)
    modes: tuple[str, ...] = ("latent", "probe")
    episodes: int = 128
    chunk: int = 64
    episode_len: int = 60
    n_samples: int = 256
    n_elites: int = 32
    n_iters: int = 5
    seed: int = 1  # episode seed: same starts and goals for every model, H, k
    goal_mode: str = "auto"  # auto: "other_room" on stage 2 (opposite sides of the wall), else "any"; key layout: "gate_test"
    out_root: pathlib.Path = pathlib.Path("experiments")
    distance_heads: pathlib.Path | None = None  # scripts/train_distance.py output: enables mode "distance"
    maze_seed: int | None = None  # procedural mazes: plan on this layout bank (e.g. 1 = held-out mazes)
    distance_heads2: pathlib.Path | None = None  # a second heads folder: the cost becomes max(d_1, d_2) (§12)
    resume: pathlib.Path | None = None  # earlier m4-planning folder: reuse its finished cells (same settings required)


SAME = ("variants", "episodes", "episode_len", "n_samples", "n_elites", "n_iters", "seed", "goal_mode", "maze_seed")


def load_previous(folder: pathlib.Path, args: Args) -> dict[tuple, dict]:
    old = json.loads((folder / "config.json").read_text())
    defaults = {f.name: f.default for f in dataclasses.fields(Args)}  # keys added later: missing = default
    diff = [k for k in SAME if str(old.get(k, defaults[k])) != str(getattr(args, k))]
    if diff:
        raise SystemExit(f"--resume {folder}: settings differ ({diff}); results wouldn't be comparable")
    rows = [json.loads(line) for line in (folder / "metrics.jsonl").read_text().splitlines() if line.strip()]
    return {(r["model"], r["seed"], r["H"], r["k"], r["mode"]): r for r in rows}


def load_distance_head(folder: pathlib.Path, run_name: str, latent_dim: int):
    """The §11 head trained for this world-model run by scripts/train_distance.py."""
    import orbax.checkpoint as ocp
    from flax import nnx

    from third_brain.models import DistanceHead

    cfg = json.loads((folder / "config.json").read_text())
    if cfg.get("layout", False):
        from third_brain.models import LayoutDistanceHead

        head = LayoutDistanceHead(latent_dim, cfg["out_dim"], cfg["hidden"], rngs=nnx.Rngs(0))
    else:
        head = DistanceHead(latent_dim, cfg["out_dim"], cfg["hidden"], asym=cfg.get("asym", False), rngs=nnx.Rngs(0))
    graphdef, abstract = nnx.split(head)
    path = (folder / run_name / "checkpoint").resolve()
    if not path.exists():
        raise SystemExit(f"no distance head for {run_name} in {folder}")
    nnx.update(head, ocp.StandardCheckpointer().restore(path, abstract))
    return head


def find_runs(folder: pathlib.Path, models, seeds=None) -> dict[str, list[tuple[int, pathlib.Path]]]:
    runs = collections.defaultdict(list)
    for d in sorted(folder.iterdir()):
        m = RUN_RE.match(d.name)
        if m and m["model"] in models and (d / "checkpoint").exists() and (seeds is None or int(m["seed"]) in seeds):
            runs[m["model"]].append((int(m["seed"]), d))
    missing = [m for m in models if m not in runs]
    if missing:
        raise SystemExit(f"no trained runs for {missing} in {folder}")
    return runs


def run_cell(suite, mode, args, probe, params):
    chunks = []
    for i in range(0, args.episodes, args.chunk):
        o = suite.run(mode, jax.random.fold_in(jax.random.key(args.seed), i), min(args.chunk, args.episodes - i), probe)
        chunks.append(jax.tree.map(np.asarray, o))
    o = {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
    s = summarise(o, params.goal_radius)
    min_steps = np.maximum(np.ceil(np.maximum(s["start_dist"] - params.goal_radius, 0) / (params.v_max * params.dt)), 1)
    eff = np.where(s["reached"], np.minimum(min_steps / np.maximum(s["steps_to_goal"], 1), 1), 0.0)
    r = s["reached"]
    steps = true_steps(params, o["pos"][:, 0], o["goal"], o.get("has_key"), o.get("goal_has_key"), o.get("walls"))
    by_steps = {f"{lo}-{hi}": float(r[(steps >= lo) & (steps < hi)].mean()) if ((steps >= lo) & (steps < hi)).any()
                else None for lo, hi in STEP_BINS}
    return {"success": float(r.mean()), "final_dist": float(s["final_dist"].mean()),
            "efficiency": float(eff[r].mean()) if r.any() else None,
            "median_steps": float(np.median(s["steps_to_goal"][r])) if r.any() else None,
            "success_by_true_steps": by_steps, "mean_true_steps": float(steps.mean()),
            **direction_split(o, r)}


def direction_split(o, reached) -> dict:
    """Success by direction across x = 0.5: right → left is the one that needs the key in "gate_key"."""
    x0, xg = o["pos"][:, 0, 0], o["goal"][:, 0]
    out = {}
    for name, sel in (("success_l2r", (x0 < 0.5) & (xg > 0.5)), ("success_r2l", (x0 > 0.5) & (xg < 0.5))):
        out[name] = float(reached[sel].mean()) if sel.any() else None
    return out


STEP_BINS = ((0, 16), (16, 32), (32, 48), (48, 1000))
_LATTICES: dict = {}


def true_steps(params, starts: np.ndarray, goals: np.ndarray, keys=None, goal_keys=None, walls=None) -> np.ndarray:
    """Minimum number of steps from each start to its goal (BFS on the step lattice; ground truth, for
    evaluation only). One BFS per episode, from the goal. Key layouts: directed lattice with key state."""
    from third_brain.probes.distance import bfs_steps, nearest_cell, nearest_state, step_lattice, steps_to, transition_lattice

    if params.maze_masks:  # procedural: each episode has its own layout
        out = []
        for p, g, w in zip(starts, goals, walls):
            act = tuple(tuple(map(float, r)) for r in np.asarray(w) if r[0] > -5)
            lp = dataclasses.replace(params, walls=act, maze_segments=(), maze_masks=())
            key = ("maze", act)
            if key not in _LATTICES:
                _LATTICES[key] = step_lattice(lp)
            xs, free, offsets, can = _LATTICES[key]
            out.append(bfs_steps(free, offsets, can, nearest_cell(xs, g))[nearest_cell(xs, p)])
        return np.asarray(out)
    if params.key_pos:
        key = ("directed", params)
        if key not in _LATTICES:
            _LATTICES[key] = transition_lattice(params)
        lat = _LATTICES[key]
        return np.asarray([steps_to(lat, nearest_state(lat, g, bool(gk)))[nearest_state(lat, p, bool(k))]
                           for p, g, k, gk in zip(starts, goals, keys, goal_keys)])

    key = (params.walls, params.r_agent, params.v_max, params.dt)
    if key not in _LATTICES:
        _LATTICES[key] = step_lattice(params)
    xs, free, offsets, can = _LATTICES[key]
    out = []
    for p, g in zip(starts, goals):
        out.append(bfs_steps(free, offsets, can, nearest_cell(xs, g))[nearest_cell(xs, p)])
    return np.asarray(out)


def make_plots(out: pathlib.Path, rows: list[dict], args: Args) -> None:
    for metric, ylabel, fname in (("success", "success rate", "success.png"),
                                  ("final_dist", "mean final distance to goal", "final_dist.png")):
        fig, axes = plt.subplots(len(args.modes), len(args.replan), figsize=(5.2 * len(args.replan), 3.8 * len(args.modes)),
                                 squeeze=False, sharey=metric == "success")
        for i, mode in enumerate(args.modes):
            for j, k in enumerate(args.replan):
                ax = axes[i, j]
                for model in args.models:
                    vals = [[r[metric] for r in rows if r["model"] == model and r["mode"] == mode and r["H"] == H
                             and r["k"] == k] for H in args.horizons]
                    mu, sd = [np.mean(v) for v in vals], [np.std(v) for v in vals]
                    ax.errorbar(args.horizons, mu, yerr=sd, fmt="o-", lw=2, capsize=3, color=COLOURS.get(model),
                                label=f"{LABELS.get(model, model)} (n = {len(vals[0])})")
                true = [next(r[metric] for r in rows if r["model"] == "true" and r["H"] == H and r["k"] == k)
                        for H in args.horizons]
                ax.plot(args.horizons, true, "k:", lw=1.5, label="true dynamics (oracle)")
                ax.set_xscale("log", base=2)
                ax.set_xticks(args.horizons, [str(h) for h in args.horizons])
                ax.set_title(f"{mode} cost, replan every {k} step{'s' if k > 1 else ''}", fontsize=10)
                ax.set_xlabel("planning horizon H")
                ax.set_ylabel(ylabel)
                if metric == "success":
                    ax.set_ylim(0, 1.03)
                ax.legend(fontsize=7)
        fig.suptitle("M4 B3: planning with belief-state models (mean ± sd over seeds)", fontsize=11)
        fig.tight_layout()
        fig.savefig(out / fname, dpi=110)
        plt.close(fig)


def plot_by_steps(out: pathlib.Path, rows: list[dict], args: Args) -> None:
    """Success vs the episode's true step count (mean over models and seeds), per cost and horizon."""
    labels = [f"{lo}–{hi}" if hi < 1000 else f"≥ {lo}" for lo, hi in STEP_BINS]
    modes = [*args.modes, "true"]
    fig, axes = plt.subplots(len(args.replan), len(modes), figsize=(4.2 * len(modes), 3.6 * len(args.replan)),
                             squeeze=False, sharey=True)
    cmap = plt.get_cmap("viridis")
    for i, k in enumerate(args.replan):
        for j, mode in enumerate(modes):
            ax = axes[i, j]
            for h, H in enumerate(args.horizons):
                sel = [r for r in rows if r["mode"] == mode and r["H"] == H and r["k"] == k and "success_by_true_steps" in r]
                if not sel:
                    continue
                vals = [np.nanmean([np.nan if r["success_by_true_steps"][f"{lo}-{hi}"] is None
                                    else r["success_by_true_steps"][f"{lo}-{hi}"] for r in sel]) for lo, hi in STEP_BINS]
                ax.plot(labels, vals, "o-", color=cmap(h / max(len(args.horizons) - 1, 1)), lw=2, label=f"H = {H}")
            ax.set_title(f"{mode} cost, replan every {k}", fontsize=10)
            ax.set_xlabel("true steps from start to goal")
            ax.set_ylim(0, 1.03)
            if j == 0:
                ax.set_ylabel("success rate")
            ax.legend(fontsize=7)
    fig.suptitle("success vs how far the goal really is (mean over models and seeds)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "success_vs_true_steps.png", dpi=110)
    plt.close(fig)


def write_readme(out: pathlib.Path, rows: list[dict], args: Args, runs) -> None:
    def cell(model, mode, H, k, metric):
        v = [r[metric] for r in rows if r["model"] == model and r["mode"] == mode and r["H"] == H and r["k"] == k]
        return f"{np.mean(v):.2f} ± {np.std(v):.2f}" if len(v) > 1 else f"{v[0]:.2f}"

    lines = [f"# M4 B3: planning with belief-state models (H3)\n",
             f"Models from `{args.variants}`: " + ", ".join(f"{LABELS.get(m, m)} × {len(runs[m])} seeds" for m in args.models)
             + f". CEM: {args.n_samples} samples, {args.n_elites} elites, {args.n_iters} iterations; "
             f"{args.episodes} episodes (seed {args.seed}), T = {args.episode_len}, goals: {args.goal_mode}, "
             f"distance heads: {args.distance_heads}" + (f" max with {args.distance_heads2}" if args.distance_heads2 else "") + ". "
             "(auto = other room on stage 2), identical across models, H and k.\n",
             "**Hypothesis (H3):** the model whose imagination stays on the N(0, I) manifold (P3 + innovation) plans "
             "better at long horizons and with open-loop execution (k > 1), where drift isn't corrected away; P0's "
             "better 16–32-step accuracy (H1) predicts the opposite.\n"]
    for metric, title in (("success", "Success rate"), ("final_dist", "Mean final distance to goal (lower is better)")):
        lines.append(f"## {title}\n")
        lines.append("| mode | k | H | " + " | ".join(LABELS.get(m, m) for m in args.models) + " | true (oracle) |")
        lines.append("|---" * (len(args.models) + 4) + "|")
        for mode in args.modes:
            for k in args.replan:
                for H in args.horizons:
                    true = next(r[metric] for r in rows if r["model"] == "true" and r["H"] == H and r["k"] == k)
                    lines.append(f"| {mode} | {k} | {H} | " + " | ".join(cell(m, mode, H, k, metric) for m in args.models)
                                 + f" | {true:.2f} |")
        lines.append("")
    if "mlp" in args.models and "invariant-innov" in args.models:
        lines.append("## Paired by seed: P3 + innovation minus P0 (final distance; negative = P3 + innovation better)\n")
        lines.append("| mode | k | H | per seed | P3+innov better in |\n|---|---|---|---|---|")
        for mode in args.modes:
            for k in args.replan:
                for H in args.horizons:
                    get = lambda m: {r["seed"]: r["final_dist"] for r in rows  # noqa: E731
                                     if r["model"] == m and r["mode"] == mode and r["H"] == H and r["k"] == k}
                    a, b = get("invariant-innov"), get("mlp")
                    seeds = sorted(set(a) & set(b))
                    d = [a[s] - b[s] for s in seeds]
                    lines.append(f"| {mode} | {k} | {H} | " + ", ".join(f"{x:+.3f}" for x in d)
                                 + f" | {sum(x < 0 for x in d)}/{len(d)} |")
        lines.append("")
    lines.append("Plots: `success.png`, `final_dist.png`, `success_vs_true_steps.png`.\n\n**Conclusion:** (to fill in)\n")
    (out / "README.md").write_text("\n".join(lines))


def main(args: Args) -> None:
    runs = find_runs(args.variants, args.models, args.seeds)
    if bool({"distance", "true_distance"} & set(args.modes)) != (args.distance_heads is not None):
        raise SystemExit("modes 'distance' / 'true_distance' and --distance-heads go together")
    data_cfg = load_config(runs[args.models[0]][0][1]).data
    base = f"{datetime.date.today():%Y-%m-%d}-m4-planning" + (f"-stage{data_cfg.stage}" if data_cfg.stage != 1 else "") + \
        (f"-{data_cfg.layout}" if data_cfg.stage == 2 and data_cfg.layout != "two_rooms" else "")
    out, n = args.out_root / base, 2
    while out.exists():
        out, n = args.out_root / f"{base}-{n}", n + 1
    out.mkdir(parents=True)
    (out / "config.json").write_text(json.dumps({k: str(v) if isinstance(v, pathlib.Path) else v
                                                 for k, v in dataclasses.asdict(args).items()}, indent=2))
    print(f"devices: {jax.devices()}  ->  {out}")
    rows: list[dict] = []
    log = (out / "metrics.jsonl").open("w")
    previous = load_previous(args.resume, args) if args.resume else {}

    def record(row):
        rows.append(row)
        log.write(json.dumps(row) + "\n")
        log.flush()

    def cached(model, seed, H, k, mode):
        row = previous.get((model, seed, H, k, mode))
        if row is not None:
            record({**row, "reused_from": str(args.resume)})
        return row is not None

    for model_name in args.models:
        loaded = []
        for seed, d in runs[model_name]:
            cfg = load_config(d)
            model = load_checkpoint(cfg, d / "checkpoint")
            params = env_params(cfg)
            if args.maze_seed is not None:  # held-out layouts for planning; probe and eval set stay on training ones
                plan_cfg = dataclasses.replace(cfg, data=dataclasses.replace(cfg.data, maze_seed=args.maze_seed))
                maze_params = env_params(plan_cfg)
            else:
                maze_params = params
            mode = args.goal_mode if args.goal_mode != "auto" else (
                "other_room" if params.stage == 2 and not params.maze_masks else "any")
            plan_params = dataclasses.replace(maze_params, goal_mode=mode)  # goals don't affect the eval set
            obs, _, gt = load_or_make_eval_set(params, default_policy(params), cfg.data.eval_seed,
                                               cfg.data.eval_episodes)
            z = encode_all(model.encoder, obs).reshape(-1, cfg.model.latent_dim)
            probe = probe_to_pytree(fit_ridge(z, np.asarray(gt.agent_pos).reshape(-1, 2)))  # oracle cost only
            head = load_distance_head(args.distance_heads, d.name, cfg.model.latent_dim) if args.distance_heads else None
            if args.distance_heads2 is not None:
                from third_brain.models import MaxHead

                head = MaxHead(head, load_distance_head(args.distance_heads2, d.name, cfg.model.latent_dim))
            loaded.append((seed, model, probe, plan_params, head))
        for H in args.horizons:
            for k in args.replan:
                if k > H:
                    continue
                cem = CEMConfig(horizon=H, n_samples=args.n_samples, n_elites=args.n_elites, n_iters=args.n_iters)
                rate = lambda x: getattr(getattr(x[1], "dynamics", None), "max_rotation_rate", lambda: 0.0)()  # noqa: E731
                ref = max(loaded, key=rate)  # P3: build with the fastest-rotating seed, so CG iterations suffice for all
                suite = PlanningSuite(ref[1], ref[3], cem, episode_len=args.episode_len, replan_every=k,
                                      distance_head=ref[4])
                if ("true", H, k) not in {(r["model"], r["H"], r["k"]) for r in rows} and not cached("true", -1, H, k, "true"):
                    record({"model": "true", "seed": -1, "H": H, "k": k, "mode": "true",
                            **run_cell(suite, "true", args, None, loaded[0][3])})
                for seed, model, probe, params, head in loaded:
                    suite.set_state(model)  # same graph for every seed: reuse the compiled episode
                    if head is not None:
                        suite.set_head(head)
                    for mode in args.modes:
                        if cached(model_name, seed, H, k, mode):
                            continue
                        t0 = time.perf_counter()
                        row = {"model": model_name, "seed": seed, "H": H, "k": k, "mode": mode,
                               **run_cell(suite, mode, args, probe, params)}
                        row["seconds"] = time.perf_counter() - t0
                        record(row)
                        print(f"{model_name:16s} s{seed} H={H:2d} k={k} {mode:6s} success {row['success']:.2f}  "
                              f"final {row['final_dist']:.3f}  ({row['seconds']:.0f} s)", flush=True)
    log.close()
    make_plots(out, rows, args)
    plot_by_steps(out, rows, args)
    write_readme(out, rows, args, runs)
    print(f"-> {out}")


if __name__ == "__main__":
    main(tyro.cli(Args))
