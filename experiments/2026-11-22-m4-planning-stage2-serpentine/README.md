# M4 B3: planning with belief-state models (H3)

Models from `experiments/2026-11-22-m4-variants-stage2-serpentine`: P0 mlp × 3 seeds, P3 + innovation × 3 seeds. CEM: 256 samples, 32 elites, 5 iterations; 128 episodes (seed 1), T = 120, goals: auto (auto = other room on stage 2), identical across models, H and k.

**Hypothesis (H3):** the model whose imagination stays on the N(0, I) manifold (P3 + innovation) plans better at long horizons and with open-loop execution (k > 1), where drift isn't corrected away; P0's better 16–32-step accuracy (H1) predicts the opposite.

## Success rate

| mode | k | H | P0 mlp | P3 + innovation | true (oracle) |
|---|---|---|---|---|---|
| latent | 1 | 8 | 0.03 ± 0.00 | 0.04 ± 0.01 | 0.10 |
| latent | 1 | 16 | 0.08 ± 0.01 | 0.10 ± 0.02 | 0.11 |
| latent | 1 | 32 | 0.16 ± 0.01 | 0.20 ± 0.01 | 0.21 |
| latent | 1 | 64 | 0.04 ± 0.03 | 0.03 ± 0.01 | 0.39 |
| probe | 1 | 8 | 0.08 ± 0.01 | 0.08 ± 0.00 | 0.10 |
| probe | 1 | 16 | 0.08 ± 0.01 | 0.09 ± 0.01 | 0.11 |
| probe | 1 | 32 | 0.09 ± 0.01 | 0.10 ± 0.01 | 0.21 |
| probe | 1 | 64 | 0.10 ± 0.02 | 0.09 ± 0.03 | 0.39 |
| distance | 1 | 8 | 0.44 ± 0.05 | 0.44 ± 0.04 | 0.10 |
| distance | 1 | 16 | 0.43 ± 0.07 | 0.50 ± 0.11 | 0.11 |
| distance | 1 | 32 | 0.35 ± 0.05 | 0.42 ± 0.02 | 0.21 |
| distance | 1 | 64 | 0.62 ± 0.04 | 0.51 ± 0.04 | 0.39 |

## Mean final distance to goal (lower is better)

| mode | k | H | P0 mlp | P3 + innovation | true (oracle) |
|---|---|---|---|---|---|
| latent | 1 | 8 | 0.64 ± 0.00 | 0.63 ± 0.01 | 0.35 |
| latent | 1 | 16 | 0.61 ± 0.01 | 0.59 ± 0.01 | 0.32 |
| latent | 1 | 32 | 0.57 ± 0.00 | 0.54 ± 0.00 | 0.26 |
| latent | 1 | 64 | 0.60 ± 0.02 | 0.60 ± 0.01 | 0.19 |
| probe | 1 | 8 | 0.40 ± 0.03 | 0.39 ± 0.01 | 0.35 |
| probe | 1 | 16 | 0.40 ± 0.02 | 0.40 ± 0.01 | 0.32 |
| probe | 1 | 32 | 0.40 ± 0.03 | 0.39 ± 0.01 | 0.26 |
| probe | 1 | 64 | 0.42 ± 0.04 | 0.42 ± 0.01 | 0.19 |
| distance | 1 | 8 | 0.40 ± 0.03 | 0.40 ± 0.06 | 0.35 |
| distance | 1 | 16 | 0.44 ± 0.04 | 0.39 ± 0.10 | 0.32 |
| distance | 1 | 32 | 0.52 ± 0.01 | 0.46 ± 0.04 | 0.26 |
| distance | 1 | 64 | 0.36 ± 0.05 | 0.40 ± 0.02 | 0.19 |

## Paired by seed: P3 + innovation minus P0 (final distance; negative = P3 + innovation better)

| mode | k | H | per seed | P3+innov better in |
|---|---|---|---|---|
| latent | 1 | 8 | -0.011, -0.016, +0.005 | 2/3 |
| latent | 1 | 16 | -0.007, -0.010, -0.036 | 3/3 |
| latent | 1 | 32 | -0.033, -0.025, -0.019 | 3/3 |
| latent | 1 | 64 | +0.002, +0.027, -0.018 | 1/3 |
| probe | 1 | 8 | -0.043, +0.031, -0.014 | 2/3 |
| probe | 1 | 16 | -0.033, +0.018, +0.029 | 1/3 |
| probe | 1 | 32 | -0.040, +0.030, +0.005 | 1/3 |
| probe | 1 | 64 | -0.024, +0.045, -0.035 | 2/3 |
| distance | 1 | 8 | -0.084, +0.060, +0.020 | 1/3 |
| distance | 1 | 16 | -0.046, +0.023, -0.127 | 2/3 |
| distance | 1 | 32 | -0.005, -0.043, -0.111 | 3/3 |
| distance | 1 | 64 | +0.055, +0.123, -0.038 | 1/3 |

Plots: `success.png`, `final_dist.png`, `success_vs_true_steps.png`.

**Conclusion:** see `experiments/2026-11-22-m4-planning-stage2-serpentine-2`, which reuses every row of this run and adds the `true_distance` diagnostic.
