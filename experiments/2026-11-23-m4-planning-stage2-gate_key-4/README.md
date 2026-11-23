# M4 B3: planning with belief-state models (H3)

Models from `experiments/2026-11-23-m4-variants-stage2-gate_key-reflect0.1`: P0 mlp × 3 seeds, P3 + innovation × 3 seeds. CEM: 256 samples, 32 elites, 5 iterations; 128 episodes (seed 1), T = 100, goals: auto, distance heads: experiments/2026-11-23-distance-heads-stage2-gate_key-reflect0.1-asym. (auto = other room on stage 2), identical across models, H and k.

**Hypothesis (H3):** the model whose imagination stays on the N(0, I) manifold (P3 + innovation) plans better at long horizons and with open-loop execution (k > 1), where drift isn't corrected away; P0's better 16–32-step accuracy (H1) predicts the opposite.

## Success rate

| mode | k | H | P0 mlp | P3 + innovation | true (oracle) |
|---|---|---|---|---|---|
| distance | 1 | 8 | 0.86 ± 0.04 | 0.92 ± 0.02 | 0.55 |
| distance | 1 | 16 | 0.89 ± 0.03 | 0.91 ± 0.02 | 0.62 |

## Mean final distance to goal (lower is better)

| mode | k | H | P0 mlp | P3 + innovation | true (oracle) |
|---|---|---|---|---|---|
| distance | 1 | 8 | 0.11 ± 0.04 | 0.07 ± 0.01 | 0.15 |
| distance | 1 | 16 | 0.10 ± 0.02 | 0.10 ± 0.01 | 0.13 |

## Paired by seed: P3 + innovation minus P0 (final distance; negative = P3 + innovation better)

| mode | k | H | per seed | P3+innov better in |
|---|---|---|---|---|
| distance | 1 | 8 | +0.005, -0.066, -0.033 | 2/3 |
| distance | 1 | 16 | +0.019, -0.022, +0.021 | 1/3 |

Plots: `success.png`, `final_dist.png`, `success_vs_true_steps.png`.

**Conclusion:** one of three cost runs on the same episodes; see `experiments/2026-11-23-m4-planning-stage2-gate_key-5`.
