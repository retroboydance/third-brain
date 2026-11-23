# M4 B3: planning with belief-state models (H3)

Models from `experiments/2026-11-23-m4-variants-stage2-procedural-reflect0.1`: P0 mlp × 3 seeds, P3 + innovation × 3 seeds. CEM: 256 samples, 32 elites, 5 iterations; 128 episodes (seed 1), T = 100, goals: auto, distance heads: experiments/2026-11-23-distance-heads-stage2-procedural-reflect0.1. (auto = other room on stage 2), identical across models, H and k.

**Hypothesis (H3):** the model whose imagination stays on the N(0, I) manifold (P3 + innovation) plans better at long horizons and with open-loop execution (k > 1), where drift isn't corrected away; P0's better 16–32-step accuracy (H1) predicts the opposite.

## Success rate

| mode | k | H | P0 mlp | P3 + innovation | true (oracle) |
|---|---|---|---|---|---|
| latent | 1 | 8 | 0.13 ± 0.01 | 0.17 ± 0.02 | 0.58 |
| latent | 1 | 16 | 0.17 ± 0.00 | 0.19 ± 0.01 | 0.66 |
| latent | 1 | 32 | 0.14 ± 0.00 | 0.23 ± 0.02 | 0.74 |
| probe | 1 | 8 | 0.12 ± 0.02 | 0.10 ± 0.00 | 0.58 |
| probe | 1 | 16 | 0.15 ± 0.01 | 0.13 ± 0.02 | 0.66 |
| probe | 1 | 32 | 0.13 ± 0.01 | 0.12 ± 0.02 | 0.74 |
| distance | 1 | 8 | 0.11 ± 0.01 | 0.17 ± 0.05 | 0.58 |
| distance | 1 | 16 | 0.16 ± 0.02 | 0.19 ± 0.00 | 0.66 |
| distance | 1 | 32 | 0.14 ± 0.02 | 0.18 ± 0.01 | 0.74 |

## Mean final distance to goal (lower is better)

| mode | k | H | P0 mlp | P3 + innovation | true (oracle) |
|---|---|---|---|---|---|
| latent | 1 | 8 | 0.51 ± 0.01 | 0.53 ± 0.02 | 0.16 |
| latent | 1 | 16 | 0.50 ± 0.00 | 0.53 ± 0.02 | 0.12 |
| latent | 1 | 32 | 0.50 ± 0.01 | 0.55 ± 0.01 | 0.10 |
| probe | 1 | 8 | 0.51 ± 0.01 | 0.54 ± 0.03 | 0.16 |
| probe | 1 | 16 | 0.51 ± 0.01 | 0.54 ± 0.02 | 0.12 |
| probe | 1 | 32 | 0.51 ± 0.02 | 0.56 ± 0.02 | 0.10 |
| distance | 1 | 8 | 0.51 ± 0.00 | 0.53 ± 0.02 | 0.16 |
| distance | 1 | 16 | 0.51 ± 0.00 | 0.53 ± 0.02 | 0.12 |
| distance | 1 | 32 | 0.51 ± 0.01 | 0.54 ± 0.01 | 0.10 |

## Paired by seed: P3 + innovation minus P0 (final distance; negative = P3 + innovation better)

| mode | k | H | per seed | P3+innov better in |
|---|---|---|---|---|
| latent | 1 | 8 | +0.039, -0.002, +0.042 | 1/3 |
| latent | 1 | 16 | +0.053, +0.034, +0.004 | 0/3 |
| latent | 1 | 32 | +0.075, +0.047, +0.030 | 0/3 |
| probe | 1 | 8 | +0.072, -0.026, +0.063 | 1/3 |
| probe | 1 | 16 | +0.053, +0.017, +0.010 | 0/3 |
| probe | 1 | 32 | +0.068, +0.055, +0.011 | 0/3 |
| distance | 1 | 8 | -0.010, +0.032, +0.036 | 1/3 |
| distance | 1 | 16 | +0.010, -0.004, +0.050 | 1/3 |
| distance | 1 | 32 | +0.024, +0.009, +0.057 | 0/3 |

Plots: `success.png`, `final_dist.png`, `success_vs_true_steps.png`.

**Conclusion:** invalid: the encoders don't represent the agent; see `experiments/2026-11-23-m4-variants-stage2-procedural-reflect0.1`.
