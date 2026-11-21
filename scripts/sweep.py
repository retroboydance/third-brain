"""Grid sweep over λ (SIGReg weight) × K (prediction horizon) × D (latent size) × free dots × seeds.

    uv run python scripts/sweep.py                                  # default: K ∈ {1,4,8} × D ∈ {8,64}, λ = 0.01
    uv run python scripts/sweep.py --seeds 0 1 2
    uv run python scripts/sweep.py --horizons 1 8 --dims 64 --lams 0.003 0.01 0.03 --x lam
    uv run python scripts/sweep.py --name h5-dots --dots 0 2 4 6 --lams 0.003 0.01 0.03 0.1 --horizons 1 --dims 64 --x lam   # H5
    uv run python scripts/sweep.py --name h5-billiards --dot-motion billiard --cues False True --dots 0 4 ...         # H5 v2
    uv run python scripts/sweep.py --name h5-dots ... --resume experiments/2026-11-20-h5-dots   # continue a stopped sweep
    uv run python scripts/sweep.py --help

Each run is a normal training run, nested in experiments/YYYY-MM-DD-<name>/
(never overwrites), with its own plots. The sweep folder gets summary.png
(refreshed after every run), summary.jsonl and README.md.

summary.png: x-axis = the variable chosen with --x; one line per combination
of the others. Panels: position readout; Gaussianity; geometry (what planning
needs); open-loop error at k = 8 relative to copying; all distance curves.
"""

from __future__ import annotations

import dataclasses
import datetime
import itertools
import json
import pathlib
import sys
from typing import Literal

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import tyro  # noqa: E402

from third_brain import train  # noqa: E402
from third_brain.configs import DataConfig, LossConfig, ModelConfig, OptimConfig, TrainConfig  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "viz"))
import inspect_encoder  # noqa: E402

VARS = {"lam": "λ (SIGReg weight)", "K": "K (prediction horizon)", "D": "D (latent size)", "dots": "free dots",
        "cue": "direction cue (0/1)"}


@dataclasses.dataclass(frozen=True)
class Args:
    name: str = "sweep-K-D"
    lams: tuple[float, ...] = (0.01,)
    horizons: tuple[int, ...] = (1, 4, 8)
    dims: tuple[int, ...] = (8, 64)
    dots: tuple[int, ...] = (0,)  # free moving dots in stage 1 (H5)
    dot_motion: Literal["random", "billiard"] = "random"
    cues: tuple[bool, ...] = (False,)  # draw dots' direction of motion
    seeds: tuple[int, ...] = (0,)
    steps: int = 3000
    eval_every: int = 1000
    x: Literal["lam", "K", "D", "dots", "cue"] = "K"  # x-axis of summary.png
    plots_per_run: bool = True
    out_root: pathlib.Path = pathlib.Path("experiments")
    resume: pathlib.Path | None = None  # existing sweep folder: skip finished runs, finish half-done ones


def final_eval(run: pathlib.Path) -> dict:
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    return [r for r in rows if r["split"] == "eval"][-1]


def summary_plot(results: list[dict], x: str, path: pathlib.Path) -> None:
    for r in results:  # runs summarised before an axis existed
        r.setdefault("cue", 0)
        r.setdefault("dots", 0)
    others = [v for v in VARS if v != x]
    groups = sorted({tuple(r[o] for o in others) for r in results})
    xs = sorted({r[x] for r in results})

    def series(g, key):
        sel = [r for r in results if tuple(r[o] for o in others) == g]
        m = [np.mean([r[key] for r in sel if r[x] == xv]) if any(r[x] == xv for r in sel) else np.nan for xv in xs]
        s = [np.std([r[key] for r in sel if r[x] == xv]) if any(r[x] == xv for r in sel) else np.nan for xv in xs]
        return np.array(m), np.array(s)

    for r in results:
        rm, rc = r.get("rollout_mse") or [np.nan] * 8, r.get("rollout_copy") or [np.nan] * 8
        r["roll8_ratio"] = rm[7] / rc[7]

    fig, axes = plt.subplots(1, 5, figsize=(24, 4.4))
    panels = [
        (axes[0], [("pos_r2_x", "lin R² x", "-"), ("pos_r2_y", "lin R² y", "--"), ("knn_r2", "5-NN R²", ":")]
         + ([("dots_r2", "dots pos lin R²", "-.")] if any("dots_r2" in r for r in results) else [])
        + ([("dots_vel_r2", "dots vel lin R²", (0, (1, 1)))] if any("dots_vel_r2" in r for r in results) else []),
         "is the agent's position readable? (dash-dot: dots)", (-0.1, 1.05)),
        (axes[1], [("sigreg", "SIGReg", "-"), ("axis_ep", "EP/coord", "--")], "how Gaussian? (null ≈ 1.05)", None),
        (axes[2], [("geo_rank_corr", "rank corr", "-"), ("geo_range90", "range90", "--")],
         "geometry for planning (linear enc.: 0.99 / 0.63)", (-0.1, 1.05)),
        (axes[3], [("roll8_ratio", "8-step open-loop / copy", "-")], "8-step error relative to copying", None),
    ]
    colours = plt.get_cmap("tab10")
    for ax, keys, title, ylim in panels:
        for gi, g in enumerate(groups):
            label_g = ", ".join(f"{o}={v:g}" for o, v in zip(others, g))
            for key, label, ls in keys:
                if not all(key in r for r in results if tuple(r[o] for o in others) == g):
                    continue
                m, s = series(g, key)
                ax.errorbar(xs, m, s, marker="o", ls=ls, capsize=3, color=colours(gi), label=f"{label} ({label_g})")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel(VARS[x])
        if x == "lam":
            ax.set_xscale("log")
        ax.minorticks_off()
        ax.set_xticks(xs, [f"{v:g}" for v in xs])
        if ylim:
            ax.set_ylim(*ylim)
        ax.legend(fontsize=6)
    axes[1].set_yscale("log")
    axes[1].axhline(results[0]["sigreg_null"], color="k", ls=":", lw=1)
    axes[2].axhline(0.63, color="k", ls=":", lw=1)
    axes[3].axhline(1.0, color="k", ls=":", lw=1)
    axes[3].set_yscale("log")
    ax = axes[4]
    for r in results:
        gi = groups.index(tuple(r[o] for o in others))
        lw = 0.8 + 2.2 * xs.index(r[x]) / max(len(xs) - 1, 1)
        ax.plot(r["geo_curve_d"], np.array(r["geo_curve_dz"]) / r["geo_plateau"], color=colours(gi), lw=lw, alpha=0.8,
                label=f"{x}={r[x]:g}, " + ", ".join(f"{o}={r[o]:g}" for o in others) if r["seed"] == results[0]["seed"] else None)
    ax.set_xlabel("physical distance")
    ax.set_ylabel("latent distance / plateau")
    ax.set_title(f"distance curves (thicker = larger {x})", fontsize=10)
    ax.legend(fontsize=6)
    fig.suptitle(path.parent.name, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main(args: Args) -> None:
    if args.resume is not None:
        sweep = args.resume
        done = [json.loads(line) for line in (sweep / "summary.jsonl").read_text().splitlines()] \
            if (sweep / "summary.jsonl").exists() else []
        print(f"resuming {sweep}: {len(done)} runs already summarised")
    else:
        base = f"{datetime.date.today():%Y-%m-%d}-{args.name}"
        sweep, n = args.out_root / base, 2
        while sweep.exists():
            sweep, n = args.out_root / f"{base}-{n}", n + 1
        sweep.mkdir(parents=True)
        done = []
    (sweep / "args.json").write_text(json.dumps({k: (str(v) if isinstance(v, pathlib.Path) else v)
                                                 for k, v in dataclasses.asdict(args).items()}, indent=2))
    results = list(done)
    summarised = {r["run"] for r in done}
    for cue, dots, lam, K, D, seed in itertools.product(args.cues, args.dots, args.lams, args.horizons, args.dims,
                                                          args.seeds):
        if dots == 0 and cue and False in args.cues:
            continue  # no dots: the cue changes nothing, so don't run it twice
        motion = "" if args.dot_motion == "random" else f"-{args.dot_motion}"
        name = f"dots{dots}{motion}{'-cue' if cue else ''}-lam{lam:g}-K{K}-D{D}-s{seed}"
        existing = sorted(sweep.glob(f"*-{name}"))
        if any(e.name in summarised for e in existing):
            print(f"skip {name}: already done")
            continue
        finished = [e for e in existing if (e / "checkpoint").exists() and (e / "README.md").exists()]
        if finished:  # trained, but the sweep stopped before its plots/summary
            run = finished[-1]
            print(f"finish {name}: trained, adding plots and summary")
            if args.plots_per_run:
                inspect_encoder.main(run)
            results.append({"lam": lam, "K": K, "D": D, "dots": dots, "cue": int(cue), "seed": seed, "run": run.name,
                            **final_eval(run)})
            with (sweep / "summary.jsonl").open("a") as f:
                f.write(json.dumps(results[-1]) + "\n")
            summary_plot(results, args.x, sweep / "summary.png")
            continue
        cfg = TrainConfig(name=name, seed=seed,
                          loss=LossConfig(lam=lam, pred_horizon=K), model=ModelConfig(latent_dim=D),
                          data=DataConfig(n_dots=dots, dot_motion=args.dot_motion, dot_cue=cue), optim=OptimConfig(steps=args.steps),
                          eval_every=args.eval_every, out_root=sweep)
        print(f"\n=== dots = {dots} ({args.dot_motion}, cue {cue}), λ = {lam:g}, K = {K}, D = {D}, seed {seed} ===")
        run = train.main(cfg)
        if args.plots_per_run:
            inspect_encoder.main(run)
        results.append({"lam": lam, "K": K, "D": D, "dots": dots, "cue": int(cue), "seed": seed, "run": run.name,
                        **final_eval(run)})
        with (sweep / "summary.jsonl").open("a") as f:
            f.write(json.dumps(results[-1]) + "\n")
        summary_plot(results, args.x, sweep / "summary.png")

    def roll8(r):
        return r["rollout_mse"][7] / r["rollout_copy"][7] if r.get("rollout_mse") else float("nan")

    rows = "\n".join(
        f"| {r['dots']} | {r.get('cue', 0)} | {r['lam']:g} | {r['K']} | {r['D']} | {r['seed']} | {r['pos_r2_x']:.2f} / {r['pos_r2_y']:.2f} | "
        f"{r['knn_r2']:.3f} | {r.get('dots_r2', float('nan')):.2f} | {r.get('dots_vel_r2', float('nan')):.2f} | "
        f"{r['sigreg']:.2f} | {r['geo_rank_corr']:.2f} | "
        f"{r['geo_range90']:.2f} | {roll8(r):.3f} |"
        for r in results)
    (sweep / "README.md").write_text(
        f"# {args.name}\n\n"
        "**Hypothesis:** multi-step prediction (larger K) and/or a smaller latent (D) give long-range geometry "
        "(latent distance tracking physical distance) without losing linear readout. See research-plan.md, Queue.\n\n"
        f"Steps {args.steps}; dots move: {args.dot_motion}; cues {list(args.cues)} × dots {list(args.dots)} × λ {list(args.lams)} × K {list(args.horizons)} × D {list(args.dims)} × "
        f"seeds {list(args.seeds)}. `summary.png`.\n\n"
        "| dots | cue | λ | K | D | seed | linear R² x / y | 5-NN R² | dots pos lin R² | dots vel lin R² | SIGReg | geo rank corr | "
        "range90 | 8-step / copy |\n"
        f"|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n{rows}\n\n"
        "References: linear encoder rank corr ≈ 0.99, range90 ≈ 0.63; hash-like ≈ 0.00, ≈ 0.08. "
        f"SIGReg Gaussian null {results[0]['sigreg_null']:.2f}.\n\n**Conclusion:** (to fill in)\n")
    print(f"\nsweep done -> {sweep}")


if __name__ == "__main__":
    main(tyro.cli(Args))
