"""Why do billiard dots break agent encoding? Ablate one difference from random dots at a time.

    uv run python scripts/ablate_billiards.py               # 5 variants × 1000 steps, eval every 100 (~10 min GPU)
    uv run python scripts/ablate_billiards.py --steps 2000 --seeds 0 1
    uv run python scripts/ablate_billiards.py --help

In experiments/2026-11-21-h5-billiards, random dots left the agent perfectly encoded
(linear R² 0.98), while billiard dots made it unreadable (R² ≈ −0.27) and the predictor
no better than copying. Billiards differ in four ways; each variant changes one:

  random              control: random-motion dots (works)
  billiard            reproduces the failure
  billiard-nocollide  collisions off: dots pass through each other
  billiard-slow       start speed 0.35 instead of 0.6 (also changes pixels per step)
  random-apart        random motion, but billiard-style non-overlapping start

Writes experiments/YYYY-MM-DD-ablate-billiards/ with one training run per variant,
curves.png (agent readout and predictor/copy ratio vs training step) and README.md.
"""

from __future__ import annotations

import dataclasses
import datetime
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import tyro  # noqa: E402

from third_brain import train  # noqa: E402
from third_brain.configs import DataConfig, LossConfig, OptimConfig, TrainConfig  # noqa: E402

VARIANTS = {
    "random": dict(dot_motion="random"),
    "billiard": dict(dot_motion="billiard"),
    "billiard-nocollide": dict(dot_motion="billiard", dot_collide=False),
    "billiard-slow": dict(dot_motion="billiard", dot_speed=0.35),
    "random-apart": dict(dot_motion="random", dot_apart=True),
}


@dataclasses.dataclass(frozen=True)
class Args:
    variants: tuple[str, ...] = tuple(VARIANTS)
    n_dots: int = 4
    lam: float = 0.01
    steps: int = 1000
    eval_every: int = 100
    seeds: tuple[int, ...] = (0,)
    out_root: pathlib.Path = pathlib.Path("experiments")


def evals(run: pathlib.Path) -> list[dict]:
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    return [r for r in rows if r["split"] == "eval"]


def main(args: Args) -> None:
    base = f"{datetime.date.today():%Y-%m-%d}-ablate-billiards"
    out, n = args.out_root / base, 2
    while out.exists():
        out, n = args.out_root / f"{base}-{n}", n + 1
    out.mkdir(parents=True)
    runs = {}
    for v in args.variants:
        for seed in args.seeds:
            cfg = TrainConfig(name=f"{v}-s{seed}", seed=seed, loss=LossConfig(lam=args.lam),
                              data=DataConfig(n_dots=args.n_dots, **VARIANTS[v]),
                              optim=OptimConfig(steps=args.steps), eval_every=args.eval_every, log_every=50, out_root=out)
            print(f"\n=== {v}, seed {seed} ===")
            runs[(v, seed)] = train.main(cfg)

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.3))
    colours = dict(zip(VARIANTS, plt.get_cmap("tab10").colors))
    rows = []
    for (v, seed), run in runs.items():
        ev = evals(run)
        s = [r["step"] for r in ev]
        kw = dict(color=colours[v], label=v if seed == args.seeds[0] else None, lw=2, marker="o", ms=3)
        axes[0].plot(s, [(r["pos_r2_x"] + r["pos_r2_y"]) / 2 for r in ev], **kw)
        axes[1].plot(s, [r["knn_r2"] for r in ev], **kw)
        axes[2].plot(s[1:], [r["pred_mse"] / r["copy_mse"] for r in ev[1:]], **kw)
        f = ev[-1]
        rows.append(f"| {v} | {seed} | {(f['pos_r2_x'] + f['pos_r2_y']) / 2:.2f} | {f['knn_r2']:.2f} | "
                    f"{f.get('dots_r2', float('nan')):.2f} | {f['pred_mse'] / f['copy_mse']:.3f} | {f['sigreg']:.1f} |")
    axes[0].set_title("agent position, linear R²", fontsize=10)
    axes[1].set_title("agent position, 5-NN R²", fontsize=10)
    axes[2].set_title("one-step predictor ÷ copying the last latent (lower = learns dynamics)", fontsize=10)
    axes[2].set_yscale("log")
    for a in axes:
        a.set_xlabel("training step")
        a.legend(fontsize=8)
    for a in axes[:2]:
        a.set_ylim(-0.7, 1.05)
        a.axhline(0, color="#999", lw=0.8)
    fig.suptitle(f"Billiard ablation: {args.n_dots} dots, λ = {args.lam}", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "curves.png", dpi=100)
    plt.close(fig)
    (out / "README.md").write_text(
        "# Billiard ablation\n\n**Question:** which difference between billiard and random dots makes the encoder drop "
        "the agent (experiments/2026-11-21-h5-billiards)?\n\n"
        f"{args.n_dots} dots, λ = {args.lam}, {args.steps} steps, eval every {args.eval_every}, seeds {list(args.seeds)}. "
        "`curves.png`.\n\n| variant | seed | agent linear R² | agent 5-NN R² | dots linear R² | predictor ÷ copy | SIGReg |\n"
        "|---|---|---|---|---|---|---|\n" + "\n".join(rows) + "\n\n**Conclusion:** (to fill in)\n")
    print(f"\n-> {out}")


if __name__ == "__main__":
    main(tyro.cli(Args))
