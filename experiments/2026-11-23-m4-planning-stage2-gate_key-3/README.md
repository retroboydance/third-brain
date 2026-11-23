# M4 B3: planning with belief-state models (H3)

Models from `experiments/2026-11-23-m4-variants-stage2-gate_key-reflect0.1`: P0 mlp × 3 seeds, P3 + innovation × 3 seeds. CEM: 256 samples, 32 elites, 5 iterations; 128 episodes (seed 1), T = 100, goals: auto, distance heads: experiments/2026-11-23-distance-heads-stage2-gate_key-reflect0.1. (auto = other room on stage 2), identical across models, H and k.

**Hypothesis (H3):** the model whose imagination stays on the N(0, I) manifold (P3 + innovation) plans better at long horizons and with open-loop execution (k > 1), where drift isn't corrected away; P0's better 16–32-step accuracy (H1) predicts the opposite.

## Success rate

| mode | k | H | P0 mlp | P3 + innovation | true (oracle) |
|---|---|---|---|---|---|
| distance | 1 | 8 | 0.85 ± 0.04 | 0.88 ± 0.01 | 0.55 |
| distance | 1 | 16 | 0.89 ± 0.02 | 0.84 ± 0.01 | 0.62 |
| probe | 1 | 8 | 0.52 ± 0.02 | 0.47 ± 0.03 | 0.55 |
| probe | 1 | 16 | 0.58 ± 0.02 | 0.52 ± 0.04 | 0.62 |

## Mean final distance to goal (lower is better)

| mode | k | H | P0 mlp | P3 + innovation | true (oracle) |
|---|---|---|---|---|---|
| distance | 1 | 8 | 0.08 ± 0.02 | 0.07 ± 0.00 | 0.15 |
| distance | 1 | 16 | 0.08 ± 0.00 | 0.11 ± 0.01 | 0.13 |
| probe | 1 | 8 | 0.17 ± 0.00 | 0.20 ± 0.01 | 0.15 |
| probe | 1 | 16 | 0.17 ± 0.01 | 0.19 ± 0.01 | 0.13 |

## Paired by seed: P3 + innovation minus P0 (final distance; negative = P3 + innovation better)

| mode | k | H | per seed | P3+innov better in |
|---|---|---|---|---|
| distance | 1 | 8 | +0.008, -0.001, -0.043 | 2/3 |
| distance | 1 | 16 | +0.035, +0.021, +0.025 | 0/3 |
| probe | 1 | 8 | +0.023, +0.012, +0.025 | 0/3 |
| probe | 1 | 16 | +0.018, +0.014, +0.016 | 0/3 |

Plots: `success.png`, `final_dist.png`, `success_vs_true_steps.png`.

**Conclusion:** one of three cost runs on the same episodes; see `experiments/2026-11-23-m4-planning-stage2-gate_key-5`.
