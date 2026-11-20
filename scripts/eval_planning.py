"""M3: goal reaching on stage 1 with CEM-MPC in the learned latent space.

    uv run python scripts/eval_planning.py experiments/<training run>
    uv run python scripts/eval_planning.py experiments/<run> --horizons 4 8 16 32 --episodes 256
    uv run python scripts/eval_planning.py --help

Runs the three planners of planning/latent.py (latent = the method; probe and
true = oracles) on the same episodes (same seeds -> same starts and goals) for
each planning horizon H. Writes experiments/YYYY-MM-DD-m3-planning/:
  success_vs_horizon.png   success rate vs H, per planner
  success_vs_distance.png  success rate and path efficiency vs start–goal distance
  config.json, metrics.jsonl (one line per planner × H), episodes.npz, README.md

Success = the agent comes within goal_radius (0.08) of the goal within T steps.
Path efficiency = straight-line minimum steps (distance / 0.05) ÷ steps taken.
"""

from __future__ import annotations

import dataclasses
import datetime
import json
import pathlib
import time

import jax
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import tyro  # noqa: E402

from third_brain.data import OUPolicy, load_or_make_eval_set  # noqa: E402
from third_brain.env import make_params  # noqa: E402
from third_brain.planning import CEMConfig  # noqa: E402
from third_brain.planning.latent import MODES, PlanningSuite, probe_to_pytree, summarise  # noqa: E402
from third_brain.probes import encode_all, fit_ridge  # noqa: E402
from third_brain.train import load_checkpoint, load_config  # noqa: E402

LABELS = {"latent": "latent cost (the method)", "probe": "probe cost (oracle: decoded position)",
          "true": "true dynamics + true distance (oracle)"}
COLOURS = {"latent": "#c8102e", "probe": "#e8871e", "true": "#1f5fa8"}


@dataclasses.dataclass(frozen=True)
class Args:
    run: tyro.conf.Positional[pathlib.Path]  # training run folder (has config.json and checkpoint/)
    horizons: tuple[int, ...] = (4, 8, 16, 32)
    episodes: int = 128
    chunk: int = 32  # episodes per compiled batch
    episode_len: int = 60  # T: max MPC steps (the farthest goal needs ≈ 26 at full speed)
    n_samples: int = 256
    n_elites: int = 32
    n_iters: int = 5
    seed: int = 1  # episode seed (starts and goals); same for every planner and H
    distance_plot_horizon: int = 16
    out_root: pathlib.Path = pathlib.Path("experiments")


def make_plots(out: pathlib.Path, horizons, trained_K: int, n_episodes: int) -> None:
    """Draw both figures from episodes.npz (so a finished run can be re-plotted)."""
    f = np.load(out / "episodes.npz")
    start_dist = f["start_dist"]
    get = lambda m, H, k: f[f"{m}_H{H}_{k}"]  # noqa: E731

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for mode in MODES:
        ax.plot(horizons, [get(mode, H, "reached").mean() for H in horizons], "o-", color=COLOURS[mode], lw=2,
                label=LABELS[mode])
    ax.axvline(trained_K, color="#999", ls=":", lw=1)
    ax.text(trained_K, 0.03, f" model trained\n with K = {trained_K}", fontsize=8, color="#666")
    ax.set_xscale("log", base=2)
    ax.set_xticks(horizons, [str(h) for h in horizons])
    ax.set_ylim(0, 1.03)
    ax.set_xlabel("planning horizon H (steps); reach = 0.05 H")
    ax.set_ylabel(f"success rate ({n_episodes} episodes)")
    ax.set_title("M3: goal reaching vs planning horizon", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "success_vs_horizon.png", dpi=110)
    plt.close(fig)

    bins = np.array([0.0, 0.15, 0.3, 0.45, 0.6, 0.8, 1.3])
    mids = (bins[:-1] + bins[1:]) / 2
    which = np.digitize(start_dist, bins) - 1
    counts = [int((which == b).sum()) for b in range(len(mids))]

    def per_bin(values, mask=None):
        mask = np.ones_like(which, bool) if mask is None else mask
        return [values[(which == b) & mask].mean() if ((which == b) & mask).any() else np.nan for b in range(len(mids))]

    cmap = plt.get_cmap("viridis")
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.3))
    for j, H in enumerate(horizons):
        col = cmap(j / max(len(horizons) - 1, 1))
        axes[0].plot(mids, per_bin(get("latent", H, "reached")), "o-", color=col, lw=2,
                     label=f"latent, H = {H} (reach {0.05 * H:.1f})")
        axes[0].plot(mids, per_bin(get("probe", H, "reached")), "x--", color=col, lw=1, alpha=0.7)
        r = get("latent", H, "reached")
        axes[1].plot(mids, per_bin(get("latent", H, "efficiency"), r), "o-", color=col, lw=2, label=f"latent, H = {H}")
        rt = get("true", H, "reached")
        axes[1].plot(mids, per_bin(get("true", H, "efficiency"), rt), "x--", color=col, lw=1, alpha=0.7)
    for H in horizons:
        axes[0].axvline(0.05 * H + 0.28, color="#bbb", lw=0.6, ls=":")
    axes[0].set_title(f"success vs distance (solid latent, dashed probe-oracle); bins {counts}", fontsize=9)
    axes[0].set_ylabel("success rate")
    axes[1].set_title("path efficiency, successful episodes (solid latent, dashed true-oracle)", fontsize=9)
    axes[1].set_ylabel("straight-line steps ÷ steps taken")
    for a in axes[:2]:
        a.set_xlabel("start–goal distance (arena units)")
        a.set_ylim(0, 1.03)
        a.legend(fontsize=7)
    a = axes[2]
    for mode in MODES:  # only episodes every planner solved at that H, so survivorship doesn't bias the comparison
        med = []
        for H in horizons:
            common = np.logical_and.reduce([get(m, H, "reached") for m in MODES])
            med.append(np.median(get(mode, H, "steps_to_goal")[common]) if common.any() else np.nan)
        a.plot(horizons, med, "o-", color=COLOURS[mode], lw=2, label=LABELS[mode])
    a.set_xscale("log", base=2)
    a.set_xticks(horizons, [str(h) for h in horizons])
    a.set_xlabel("planning horizon H")
    a.set_ylabel("median steps to goal")
    a.set_title("speed, on episodes all three planners solved", fontsize=9)
    a.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "success_vs_distance.png", dpi=110)
    plt.close(fig)


def main(args: Args) -> None:
    cfg = load_config(args.run)
    model = load_checkpoint(cfg, args.run / "checkpoint")
    params = make_params(cfg.data.stage, n_dots=cfg.data.n_dots)
    obs, _, gt = load_or_make_eval_set(params, OUPolicy(r_agent=params.r_agent), cfg.data.eval_seed,
                                       cfg.data.eval_episodes)
    z = encode_all(model.encoder, obs).reshape(-1, cfg.model.latent_dim)
    probe = probe_to_pytree(fit_ridge(z, np.asarray(gt.agent_pos).reshape(-1, 2)))  # oracle planner only

    base = f"{datetime.date.today():%Y-%m-%d}-m3-planning"
    out, n = args.out_root / base, 2
    while out.exists():
        out, n = args.out_root / f"{base}-{n}", n + 1
    out.mkdir(parents=True)
    (out / "config.json").write_text(json.dumps({**{k: str(v) if isinstance(v, pathlib.Path) else v
                                                    for k, v in dataclasses.asdict(args).items()},
                                                 "model_run": str(args.run)}, indent=2))
    print(f"devices: {jax.devices()}  ->  {out}")

    results, episodes = {}, {}
    log = (out / "metrics.jsonl").open("w")
    for H in args.horizons:
        cem = CEMConfig(horizon=H, n_samples=args.n_samples, n_elites=args.n_elites, n_iters=args.n_iters)
        suite = PlanningSuite(model, params, cem, episode_len=args.episode_len)
        for mode in MODES:
            t0 = time.perf_counter()
            chunks = []
            for i in range(0, args.episodes, args.chunk):
                o = suite.run(mode, jax.random.fold_in(jax.random.key(args.seed), i), min(args.chunk, args.episodes - i),
                              probe)
                chunks.append(jax.tree.map(np.asarray, o))
            o = {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
            s = summarise(o, params.goal_radius)
            min_steps = np.maximum(s["start_dist"] - params.goal_radius, 0) / (params.v_max * params.dt)
            min_steps = np.maximum(np.ceil(min_steps), 1)  # at least one step, even for a goal starting in reach
            eff = np.where(s["reached"], np.minimum(min_steps / np.maximum(s["steps_to_goal"], 1), 1), 0.0)
            s["efficiency"] = eff
            results[(mode, H)] = s
            episodes[f"{mode}_H{H}_pos"] = o["pos"]
            row = {"mode": mode, "H": H, "success": float(s["reached"].mean()),
                   "median_steps": float(np.median(s["steps_to_goal"][s["reached"]])) if s["reached"].any() else None,
                   "efficiency": float(eff[s["reached"]].mean()) if s["reached"].any() else None,
                   "final_dist": float(s["final_dist"].mean()), "seconds": time.perf_counter() - t0}
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(f"H={H:3d} {mode:6s} success {row['success']:.2f}  efficiency {row['efficiency'] or 0:.2f}  "
                  f"({row['seconds']:.0f} s)")
    log.close()
    start_dist = results[(MODES[0], args.horizons[0])]["start_dist"]
    np.savez_compressed(out / "episodes.npz", start_dist=start_dist, **episodes,
                        **{f"{m}_H{H}_{k}": r[k] for (m, H), r in results.items()
                           for k in ("reached", "steps_to_goal", "efficiency", "final_dist")})
    make_plots(out, args.horizons, cfg.loss.pred_horizon, args.episodes)

    rows = "\n".join(
        f"| {H} | " + " | ".join(f"{results[(m, H)]['reached'].mean():.2f}" for m in MODES) + " |" for H in args.horizons)
    (out / "README.md").write_text(
        f"# M3: planning on stage 1\n\nModel: `{args.run}` (λ = {cfg.loss.lam}, K = {cfg.loss.pred_horizon}, "
        f"D = {cfg.model.latent_dim}). CEM: {args.n_samples} samples, {args.n_elites} elites, {args.n_iters} iterations, "
        f"correlated noise; MPC for {args.episode_len} steps; {args.episodes} episodes (seed {args.seed}), same for all.\n\n"
        "**Hypothesis:** the latent planner reaches nearby goals but fails beyond ≈ 0.3, where latent distance stops "
        "tracking physical distance (theory-notes §10); the oracles bound what model error vs cost geometry cost.\n\n"
        "Success rate:\n\n| H | latent | probe (oracle) | true (oracle) |\n|---|---|---|---|\n" + rows +
        "\n\nPlots: `success_vs_horizon.png`, `success_vs_distance.png`. Watch an episode: "
        f"`uv run python scripts/viz/watch_latent_planner.py {args.run}`.\n\n**Conclusion:** (to fill in)\n")
    print(f"-> {out}")


if __name__ == "__main__":
    main(tyro.cli(Args))
