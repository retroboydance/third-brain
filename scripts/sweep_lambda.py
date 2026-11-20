"""λ sweep: how does the SIGReg weight trade Gaussianity against linear readout and geometry?

    uv run python scripts/sweep_lambda.py                         # 7 values of λ, seed 0, ~15 min on a laptop GPU
    uv run python scripts/sweep_lambda.py --seeds 0 1 2           # error bars
    uv run python scripts/sweep_lambda.py --lams 0.01 0.05 --steps 1000   # quick
    uv run python scripts/sweep_lambda.py --help

Each run is a normal training run (src/third_brain/train.py), nested in
experiments/YYYY-MM-DD-sweep-lambda/ (never overwrites), with its own plots.
The sweep folder gets:
  summary.png    metrics vs λ, and every run's latent-vs-physical distance curve
  summary.jsonl  final eval metrics per run
  README.md      hypothesis, table, and space for the conclusion
"""

from __future__ import annotations

import dataclasses
import datetime
import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import tyro  # noqa: E402

from third_brain import train  # noqa: E402
from third_brain.configs import LossConfig, OptimConfig, TrainConfig  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "viz"))
import inspect_encoder  # noqa: E402


@dataclasses.dataclass(frozen=True)
class Args:
    lams: tuple[float, ...] = (0.001, 0.003, 0.01, 0.03, 0.05, 0.1, 0.3)
    seeds: tuple[int, ...] = (0,)
    steps: int = 3000
    eval_every: int = 1000
    plots_per_run: bool = True  # run inspect_encoder on each run (adds ~10 s per run)
    out_root: pathlib.Path = pathlib.Path("experiments")


def final_eval(run: pathlib.Path) -> dict:
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    return [r for r in rows if r["split"] == "eval"][-1]


def summary_plot(results: list[dict], path: pathlib.Path) -> None:
    lams = sorted({r["lam"] for r in results})

    def series(key):
        vals = [[r[key] for r in results if r["lam"] == lam] for lam in lams]
        return np.array([np.mean(v) for v in vals]), np.array([np.std(v) for v in vals])

    fig, axes = plt.subplots(1, 4, figsize=(19, 4.3))
    ax = axes[0]
    for key, label in [("pos_r2_x", "linear R², x"), ("pos_r2_y", "linear R², y"), ("knn_r2", "5-NN R² (nonlinear)")]:
        m, s = series(key)
        ax.errorbar(lams, m, s, marker="o", capsize=3, label=label)
    ax.axhline(0.9, color="k", ls=":", lw=1, label="M2 target")
    ax.axhline(3 / np.pi, color="r", ls=":", lw=1, label="3/π ceiling (theory §10)")
    ax.set_ylim(-0.1, 1.05)
    ax.set_title("is position readable?")
    ax = axes[1]
    for key, label in [("sigreg", "SIGReg (2048 eval latents)"), ("axis_ep", "EP per coordinate")]:
        m, s = series(key)
        ax.errorbar(lams, m, s, marker="o", capsize=3, label=label)
    null = results[0]["sigreg_null"]
    ax.axhline(null, color="k", ls=":", lw=1, label=f"Gaussian null ({null:.2f})")
    ax.set_yscale("log")
    ax.set_title("how Gaussian are the latents?")
    ax = axes[2]
    m, s = series("geo_rank_corr")
    ax.errorbar(lams, m, s, marker="o", capsize=3, label="rank corr, latent vs physical distance")
    m, s = series("geo_range90")
    ax.errorbar(lams, m, s, marker="s", capsize=3, label="range90 (arena units)")
    ax.axhline(0.63, color="#1f5fa8", ls=":", lw=1, label="range90 of a linear encoder")
    ax.set_ylim(-0.05, 1.05)
    ax.set_title("is there geometry for planning?")
    for a in axes[:3]:
        a.set_xscale("log")
        a.minorticks_off()
        a.set_xticks(lams, [f"{lam:g}" for lam in lams], fontsize=8)
        a.set_xlabel("λ (SIGReg weight)")
        a.legend(fontsize=7)
    ax = axes[3]
    cmap = plt.get_cmap("viridis")
    for r in results:
        c = cmap(np.log(r["lam"] / lams[0]) / max(np.log(lams[-1] / lams[0]), 1e-9))
        ax.plot(r["geo_curve_d"], np.array(r["geo_curve_dz"]) / r["geo_plateau"], color=c, lw=1.5,
                label=f"λ = {r['lam']:g}" if r["seed"] == results[0]["seed"] else None)
    ax.set_xlabel("physical distance")
    ax.set_ylabel("latent distance / plateau")
    ax.set_title("distance curves (rising for longer = better)")
    ax.legend(fontsize=7)
    fig.suptitle("λ sweep, stage 1", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main(args: Args) -> None:
    base = f"{datetime.date.today():%Y-%m-%d}-sweep-lambda"
    sweep, n = args.out_root / base, 2
    while sweep.exists():
        sweep, n = args.out_root / f"{base}-{n}", n + 1
    sweep.mkdir(parents=True)
    results = []
    for lam in args.lams:
        for seed in args.seeds:
            cfg = TrainConfig(name=f"lam{lam:g}-s{seed}", seed=seed, loss=LossConfig(lam=lam),
                              optim=OptimConfig(steps=args.steps), eval_every=args.eval_every, out_root=sweep)
            print(f"\n=== λ = {lam:g}, seed {seed} ===")
            run = train.main(cfg)
            if args.plots_per_run:
                inspect_encoder.main(run)
            ev = final_eval(run)
            results.append({"lam": lam, "seed": seed, "run": run.name, **ev})
            with (sweep / "summary.jsonl").open("a") as f:
                f.write(json.dumps(results[-1]) + "\n")
            summary_plot(results, sweep / "summary.png")  # refresh after every run
    rows = "\n".join(
        f"| {r['lam']:g} | {r['seed']} | {r['pos_r2_x']:.2f} / {r['pos_r2_y']:.2f} | {r['knn_r2']:.3f} | "
        f"{r['sigreg']:.2f} | {r['geo_rank_corr']:.2f} | {r['geo_range90']:.2f} | "
        f"{r['pred_mse'] / r['copy_mse']:.3f} |" for r in results)
    (sweep / "README.md").write_text(
        "# λ sweep (stage 1)\n\n"
        "**Hypothesis:** lowering λ trades Gaussianity (SIGReg) for linear readout of position and for "
        "long-range geometry (latent distance tracking physical distance), which a goal-distance planner needs. "
        "Too low λ should collapse the latents.\n\n"
        f"Steps {args.steps}, seeds {list(args.seeds)}, other settings default. `summary.png`.\n\n"
        "| λ | seed | linear R² x / y | 5-NN R² | SIGReg | geo rank corr | range90 | pred/copy MSE |\n"
        f"|---|---|---|---|---|---|---|---|\n{rows}\n\n"
        "Reference: linear encoder rank corr ≈ 0.99, range90 ≈ 0.63; hash-like encoder ≈ 0.00, ≈ 0.08. "
        f"Gaussian null for SIGReg {results[0]['sigreg_null']:.2f}.\n\n**Conclusion:** (fill in after looking at summary.png)\n")
    print(f"\nsweep done -> {sweep}")


if __name__ == "__main__":
    main(tyro.cli(Args))
