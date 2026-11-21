"""M4, first test: does memory stop billiard dots from derailing training?

    uv run python scripts/m4_memory_test.py              # 4 runs × 1500 steps, eval every 100 (~10–15 min GPU)
    uv run python scripts/m4_memory_test.py --seeds 0 1
    uv run python scripts/m4_memory_test.py --help

Hypothesis (experiments/2026-11-21-ablate-billiards): straight-line dots are almost
predictable but their direction isn't visible in one frame, which traps a memoryless
model (agent lost, predictor ≈ copy). With a belief state, velocity is inferable from
consecutive frames, so the trap should go away.

Runs {memoryless, P0 belief} × {random dots, billiard dots}; 4 dots, λ = 0.01, K = 4.
Writes experiments/YYYY-MM-DD-m4-memory-test/ with curves.png and README.md.

What to read: agent readout (does the billiard + memory run keep the agent?), the
predictor ÷ copy ratio (does it learn dynamics?), and dot velocity from the belief
(the memory measure: not visible in a frame, not implied by the actions).
"""

from __future__ import annotations

import dataclasses
import datetime
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import tyro  # noqa: E402

from third_brain import train  # noqa: E402
from third_brain.configs import DataConfig, LossConfig, ModelConfig, OptimConfig, TrainConfig  # noqa: E402

VARIANTS = {
    "no memory, random dots": ("none", "random"),
    "no memory, billiard dots": ("none", "billiard"),
    "memory (P0), random dots": ("mlp", "random"),
    "memory (P0), billiard dots": ("mlp", "billiard"),
}
STYLE = {"no memory, random dots": ("#1f5fa8", "--"), "no memory, billiard dots": ("#c8102e", "--"),
         "memory (P0), random dots": ("#1f5fa8", "-"), "memory (P0), billiard dots": ("#c8102e", "-")}


@dataclasses.dataclass(frozen=True)
class Args:
    variants: tuple[str, ...] = tuple(VARIANTS)
    n_dots: int = 4
    lam: float = 0.01
    horizon: int = 4  # K
    steps: int = 1500
    eval_every: int = 100
    seeds: tuple[int, ...] = (0,)
    out_root: pathlib.Path = pathlib.Path("experiments")


def evals(run: pathlib.Path) -> list[dict]:
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    return [r for r in rows if r["split"] == "eval"]


def main(args: Args) -> None:
    base = f"{datetime.date.today():%Y-%m-%d}-m4-memory-test"
    out, n = args.out_root / base, 2
    while out.exists():
        out, n = args.out_root / f"{base}-{n}", n + 1
    out.mkdir(parents=True)
    runs = {}
    for v in args.variants:
        dyn, motion = VARIANTS[v]
        for seed in args.seeds:
            slug = f"{'mem' if dyn != 'none' else 'nomem'}-{motion}-s{seed}"
            cfg = TrainConfig(name=slug, seed=seed, model=ModelConfig(dynamics=dyn),
                              loss=LossConfig(lam=args.lam, pred_horizon=args.horizon),
                              data=DataConfig(n_dots=args.n_dots, dot_motion=motion), optim=OptimConfig(steps=args.steps),
                              eval_every=args.eval_every, log_every=50, out_root=out)
            print(f"\n=== {v}, seed {seed} ===")
            runs[(v, seed)] = train.main(cfg)

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.4))
    rows = []
    for (v, seed), run in runs.items():
        ev = evals(run)
        s = [r["step"] for r in ev]
        c, ls = STYLE[v]
        kw = dict(color=c, ls=ls, lw=2, label=v if seed == args.seeds[0] else None)
        axes[0].plot(s, [(r["pos_r2_x"] + r["pos_r2_y"]) / 2 for r in ev], **kw)
        axes[1].plot(s[1:], [r["pred_mse"] / r["copy_mse"] for r in ev[1:]], **kw)
        if "b_dots_vel_r2" in ev[-1]:
            axes[2].plot(s, [r["b_dots_vel_r2"] for r in ev], **kw)
        f = ev[-1]
        rows.append(f"| {v} | {seed} | {(f['pos_r2_x'] + f['pos_r2_y']) / 2:.2f} | {f['knn_r2']:.2f} | "
                    f"{f['pred_mse'] / f['copy_mse']:.3f} | {f.get('dots_r2', float('nan')):.2f} | "
                    f"{f.get('b_dots_vel_r2', float('nan')):.2f} | {f.get('b_dots_pos_r2', float('nan')):.2f} | "
                    f"{f['sigreg']:.1f} |")
    axes[0].set_title("agent position from z (encoder), linear R²", fontsize=10)
    axes[0].set_ylim(-0.6, 1.05)
    axes[1].set_title("one-step predictor ÷ copying (lower = learns dynamics)", fontsize=10)
    axes[1].set_yscale("log")
    axes[2].set_title("dot velocity from the belief b, linear R² (memory)", fontsize=10)
    axes[2].set_ylim(-0.6, 1.05)
    for a in axes:
        a.set_xlabel("training step")
        a.axhline(0 if a is not axes[1] else 1, color="#999", lw=0.8)
        a.legend(fontsize=8)
    fig.suptitle(f"M4 memory test: {args.n_dots} dots, λ = {args.lam}, K = {args.horizon} "
                 "(dashed = no memory, solid = belief state)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "curves.png", dpi=100)
    plt.close(fig)
    (out / "README.md").write_text(
        "# M4 memory test\n\n**Hypothesis:** billiard dots trap a memoryless model because their direction isn't visible "
        "in one frame; a belief state (P0) that sees consecutive frames escapes the trap: it keeps the agent, its "
        "predictor beats copying, and dot velocity becomes readable from the belief.\n\n"
        f"{args.n_dots} dots, λ = {args.lam}, K = {args.horizon}, {args.steps} steps, seeds {list(args.seeds)}. "
        "`curves.png`.\n\n| variant | seed | agent lin R² | agent 5-NN R² | predictor ÷ copy | dots pos lin R² (z) | "
        "dots vel lin R² (b) | dots pos lin R² (b) | SIGReg |\n|---|---|---|---|---|---|---|---|---|\n"
        + "\n".join(rows) + "\n\n**Conclusion:** (to fill in)\n")
    print(f"\n-> {out}")


if __name__ == "__main__":
    main(tyro.cli(Args))
