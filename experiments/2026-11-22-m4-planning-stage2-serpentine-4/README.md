# M4 B3: planning with belief-state models (H3)

Models from `experiments/2026-11-22-m4-variants-stage2-serpentine-reflect0.1-2`: P0 mlp × 2 seeds, P3 + innovation × 2 seeds. CEM: 256 samples, 32 elites, 5 iterations; 128 episodes (seed 1), T = 120, goals: auto (auto = other room on stage 2), identical across models, H and k.

**Hypothesis (H3):** the model whose imagination stays on the N(0, I) manifold (P3 + innovation) plans better at long horizons and with open-loop execution (k > 1), where drift isn't corrected away; P0's better 16–32-step accuracy (H1) predicts the opposite.

## Success rate

| mode | k | H | P0 mlp | P3 + innovation | true (oracle) |
|---|---|---|---|---|---|
| distance | 1 | 8 | 0.33 ± 0.00 | 0.34 ± 0.01 | 0.10 |
| distance | 1 | 16 | 0.45 ± 0.13 | 0.44 ± 0.05 | 0.11 |
| distance | 1 | 32 | 0.62 ± 0.14 | 0.62 ± 0.08 | 0.21 |
| distance | 1 | 64 | 0.47 ± 0.01 | 0.58 ± 0.02 | 0.39 |
| true_distance | 1 | 8 | 1.00 ± 0.00 | 0.98 ± 0.01 | 0.10 |
| true_distance | 1 | 16 | 0.99 ± 0.00 | 0.97 ± 0.01 | 0.11 |
| true_distance | 1 | 32 | 0.93 ± 0.01 | 0.94 ± 0.01 | 0.21 |
| true_distance | 1 | 64 | 0.92 ± 0.02 | 0.93 ± 0.00 | 0.39 |

## Mean final distance to goal (lower is better)

| mode | k | H | P0 mlp | P3 + innovation | true (oracle) |
|---|---|---|---|---|---|
| distance | 1 | 8 | 0.46 ± 0.00 | 0.45 ± 0.01 | 0.35 |
| distance | 1 | 16 | 0.38 ± 0.08 | 0.40 ± 0.03 | 0.32 |
| distance | 1 | 32 | 0.26 ± 0.07 | 0.29 ± 0.04 | 0.26 |
| distance | 1 | 64 | 0.43 ± 0.03 | 0.30 ± 0.02 | 0.19 |
| true_distance | 1 | 8 | 0.03 ± 0.00 | 0.04 ± 0.00 | 0.35 |
| true_distance | 1 | 16 | 0.05 ± 0.00 | 0.05 ± 0.00 | 0.32 |
| true_distance | 1 | 32 | 0.06 ± 0.00 | 0.06 ± 0.00 | 0.26 |
| true_distance | 1 | 64 | 0.07 ± 0.00 | 0.07 ± 0.00 | 0.19 |

## Paired by seed: P3 + innovation minus P0 (final distance; negative = P3 + innovation better)

| mode | k | H | per seed | P3+innov better in |
|---|---|---|---|---|
| distance | 1 | 8 | -0.026, -0.000 | 2/2 |
| distance | 1 | 16 | +0.067, -0.041 | 1/2 |
| distance | 1 | 32 | +0.053, -0.002 | 1/2 |
| distance | 1 | 64 | -0.178, -0.073 | 2/2 |
| true_distance | 1 | 8 | +0.008, +0.001 | 0/2 |
| true_distance | 1 | 16 | +0.002, +0.001 | 0/2 |
| true_distance | 1 | 32 | -0.004, +0.001 | 1/2 |
| true_distance | 1 | 64 | -0.000, +0.001 | 1/2 |

Plots: `success.png`, `final_dist.png`, `success_vs_true_steps.png`.

**Conclusion:** seeds 3–4 of the collision-data comparison; see `experiments/2026-11-23-maze-collision-5seeds`.
