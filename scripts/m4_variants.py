"""M4 part B: compare the belief-transition variants on drift (H1).

    uv run python scripts/m4_variants.py                     # 7 models × 3000 steps, stage 1 (~25 min GPU)
    uv run python scripts/m4_variants.py --seeds 0 1 2
    uv run python scripts/m4_variants.py --models none invariant invariant-innov --steps 1000
    uv run python scripts/m4_variants.py --stage 2 --models none mlp invariant-innov --seeds 0 1 2 3 4
    uv run python scripts/m4_variants.py --stage 2 --models mlp invariant-innov --seq-len 64 --batch-episodes 8 --seeds 0 1 2 3 4
    uv run python scripts/m4_variants.py --help

Models (same encoder, prediction head, loss: λ = 0.01, K = 4):
  none              memoryless predictor (M2/M3 baseline)
  mlp               P0: MLP recurrence
  lru               P1: diagonal complex linear recurrence
  selective         P2: input-dependent forgetting
  invariant         P3: b' = √(1−β) R(a) b + √β W z
  invariant-innov   P3 with the innovation input (theory-notes §5 fix)
  invariant-sel     P3-sel: β per dimension from (z, a)

H1 says P3 drifts less from N(0, I) over long open-loop imagination and has lower
long-horizon error than P0. The drift metrics (probes/evaluate.py, imagination_drift)
measure exactly that, from 4 filtered frames then 64 imagined steps.

Writes experiments/YYYY-MM-DD-m4-variants/: one run per model, drift.png, README.md.
"""

from __future__ import annotations

import dataclasses
import datetime
import json
import math
import pathlib

import jax
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import tyro  # noqa: E402

from third_brain import train  # noqa: E402
from third_brain.configs import DataConfig, LossConfig, ModelConfig, OptimConfig, TrainConfig  # noqa: E402

MODELS = {
    "none": dict(dynamics="none"),
    "mlp": dict(dynamics="mlp"),
    "lru": dict(dynamics="lru"),
    "selective": dict(dynamics="selective"),
    "invariant": dict(dynamics="invariant"),
    "invariant-innov": dict(dynamics="invariant", p3_input="innovation"),
    "invariant-sel": dict(dynamics="invariant_sel"),
}
COLOURS = dict(zip(MODELS, ["#888888", "#1f5fa8", "#2ca02c", "#9467bd", "#c8102e", "#e8871e", "#8c564b"]))


@dataclasses.dataclass(frozen=True)
class Args:
    models: tuple[str, ...] = tuple(MODELS)
    stage: int = 1  # 2: walls (B4)
    layout: str = "two_rooms"  # stage 2: two_rooms or serpentine (maze)
    sigreg_on: str = "frames"  # or "episode_centred" / "centred_and_means" (procedural mazes: see LossConfig)
    means_weight: float = 1.0
    reflect_prob: float = 1.0  # training data: probability a push into a wall is reflected (< 1: keep collisions)
    n_dots: int = 0
    dot_motion: str = "random"
    lam: float = 0.01
    horizon: int = 4
    seq_len: int = 16  # training window T; avenue C: 64, with batch_episodes 8 (same frames per step)
    batch_episodes: int = 32
    steps: int = 3000
    eval_every: int = 1000
    seeds: tuple[int, ...] = (0,)
    out_root: pathlib.Path = pathlib.Path("experiments")


def final_eval(run):
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    return [r for r in rows if r["split"] == "eval"][-1]


def learned_p3(run):
    """β (and ρ) the P3 variants learned; None for other models."""
    cfg = train.load_config(run)
    if not cfg.model.dynamics.startswith("invariant"):
        return {}
    dyn = train.load_checkpoint(cfg, run / "checkpoint").dynamics
    out = {"rho": float(dyn.rho())} if cfg.model.p3_input == "innovation" else {}
    if cfg.model.dynamics == "invariant":
        out["beta"] = float(jax.nn.sigmoid(dyn.beta_logit.value))
    return out


def main(args: Args) -> None:
    base = f"{datetime.date.today():%Y-%m-%d}-m4-variants" + (f"-stage{args.stage}" if args.stage != 1 else "") + \
        (f"-T{args.seq_len}" if args.seq_len != 16 else "") + (f"-{args.layout}" if args.layout != "two_rooms" else "") + \
        (f"-reflect{args.reflect_prob:g}" if args.reflect_prob != 1.0 else "") + \
        ({"episode_centred": "-centred", "centred_and_means": "-centred-means"}.get(args.sigreg_on, ""))
    out, n = args.out_root / base, 2
    while out.exists():
        out, n = args.out_root / f"{base}-{n}", n + 1
    out.mkdir(parents=True)
    results = []
    for name in args.models:
        for seed in args.seeds:
            cfg = TrainConfig(name=f"{name}-s{seed}", seed=seed, model=ModelConfig(**MODELS[name]),
                              loss=LossConfig(lam=args.lam, pred_horizon=args.horizon, sigreg_on=args.sigreg_on,
                                              means_weight=args.means_weight),
                              data=DataConfig(stage=args.stage, layout=args.layout, reflect_prob=args.reflect_prob, n_dots=args.n_dots, dot_motion=args.dot_motion,
                                              seq_len=args.seq_len, batch_episodes=args.batch_episodes),
                              optim=OptimConfig(steps=args.steps), eval_every=args.eval_every, out_root=out)
            print(f"\n=== {name}, seed {seed} ===")
            run = train.main(cfg)
            results.append({"model": name, "seed": seed, "run": run.name, **final_eval(run), **learned_p3(run)})
            with (out / "summary.jsonl").open("a") as f:
                f.write(json.dumps(results[-1]) + "\n")

    fig, axes = plt.subplots(1, 4, figsize=(22, 4.4))
    for r in results:
        k = r["drift_k"]
        kw = dict(color=COLOURS[r["model"]], lw=2, marker="o", ms=3, label=r["model"] if r["seed"] == args.seeds[0] else None)
        axes[0].plot(k, r["drift_sigreg"], **kw)
        axes[1].plot(k, r["drift_norm"], **kw)
        axes[2].plot(k, np.array(r["drift_mse"]) / np.array(r["drift_copy"]), **kw)
        if "drift_bnorm" in r:
            axes[3].plot(k, r["drift_bnorm"], **kw)
    axes[0].axhline(results[0]["drift_sigreg_real"], color="k", ls=":", lw=1, label="real latents (same N)")
    axes[0].set_title("SIGReg of imagined latents (lower = more N(0, I)-like)", fontsize=10)
    axes[1].axhline(1.0, color="k", ls=":", lw=1)
    axes[1].set_title("‖ẑ‖/√D of imagined latents (N(0, I): 1)", fontsize=10)
    axes[2].axhline(1.0, color="k", ls=":", lw=1)
    axes[2].set_title("open-loop error ÷ copying the start latent", fontsize=10)
    axes[3].axhline(1.0, color="k", ls=":", lw=1)
    axes[3].set_title("‖b̃‖/√D_b of the imagined belief (P3: 1 if its inputs are N(0, I))", fontsize=10)
    for a in axes:
        a.set_xscale("log", base=2)
        a.set_yscale("log")
        a.set_xlabel("imagined steps k")
        a.legend(fontsize=7)
    fig.suptitle(f"M4 variants: drift in imagination (stage {args.stage}, {args.n_dots} dots, λ = {args.lam}, K = {args.horizon})",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "drift.png", dpi=100)
    plt.close(fig)

    def at(r, key, k):
        return r[key][r["drift_k"].index(k)]

    rows = "\n".join(
        f"| {r['model']} | {r['seed']} | {(r['pos_r2_x'] + r['pos_r2_y']) / 2:.2f} | "
        f"{r['pred_mse'] / r['copy_mse']:.3f} | {at(r, 'drift_mse', 16) / at(r, 'drift_copy', 16):.3f} | "
        f"{at(r, 'drift_mse', 64) / at(r, 'drift_copy', 64):.3f} | {at(r, 'drift_sigreg', 64):.1f} | "
        f"{at(r, 'drift_norm', 64):.2f} | {(r['drift_bnorm'][-1] if 'drift_bnorm' in r else float('nan')):.2f} | "
        f"{r.get('b_agent_pos_r2', float('nan')):.2f} | "
        f"{r.get('beta', float('nan')):.3f} | {r.get('rho', float('nan')):.3f} |" for r in results)
    (out / "README.md").write_text(
        "# M4 variants: drift in imagination (H1)\n\n"
        "**Hypothesis (H1):** an N(0, I)-preserving recurrence (P3) drifts less from N(0, I) over long open-loop "
        "imagination, and has lower long-horizon error, than an unconstrained MLP recurrence (P0). The innovation "
        "input should help P3 when latents are temporally correlated (theory-notes §5).\n\n"
        "Caveat: P3's guarantee is for the belief b given N(0, I) inputs. In imagination its input is the predicted ẑ "
        "from a residual head, so ẑ can drift and pull b̃ with it; compare the ẑ and b̃ norm columns.\n\n"
        f"Stage {args.stage}, {args.n_dots} dots, λ = {args.lam}, K = {args.horizon}, training windows T = {args.seq_len} × {args.batch_episodes} episodes, {args.steps} steps, seeds {list(args.seeds)}. "
        f"Drift: 4 filtered frames, then 64 imagined steps. Real-latent SIGReg at the same N: "
        f"{results[0]['drift_sigreg_real']:.1f}. `drift.png`.\n\n"
        "| model | seed | agent lin R² | 1-step ÷ copy | 16-step ÷ copy | 64-step ÷ copy | SIGReg @64 | ‖ẑ‖/√D @64 | "
        "‖b̃‖/√D_b @64 | agent pos from b | learned β | learned ρ |\n|---|---|---|---|---|---|---|---|---|---|---|---|\n" + rows +
        "\n\n**Conclusion:** (to fill in)\n")
    print(f"\n-> {out}")


if __name__ == "__main__":
    main(tyro.cli(Args))
