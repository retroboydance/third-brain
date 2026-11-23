# M4 B3: planning with belief-state models (H3)

Models from `experiments/2026-11-23-m4-variants-stage2-procedural-reflect0.1-centred-4`: P0 mlp × 3 seeds, P3 + innovation × 3 seeds. CEM: 256 samples, 32 elites, 5 iterations; 128 episodes (seed 1), T = 100, goals: auto, distance heads: experiments/2026-11-23-distance-heads-stage2-procedural-reflect0.1-2. (auto = other room on stage 2), identical across models, H and k.

**Hypothesis (H3):** the model whose imagination stays on the N(0, I) manifold (P3 + innovation) plans better at long horizons and with open-loop execution (k > 1), where drift isn't corrected away; P0's better 16–32-step accuracy (H1) predicts the opposite.

## Success rate

| mode | k | H | P0 mlp | P3 + innovation | true (oracle) |
|---|---|---|---|---|---|
| latent | 1 | 8 | 0.28 ± 0.10 | 0.35 ± 0.02 | 0.58 |
| latent | 1 | 16 | 0.28 ± 0.11 | 0.37 ± 0.02 | 0.66 |
| latent | 1 | 32 | 0.32 ± 0.11 | 0.45 ± 0.03 | 0.74 |
| probe | 1 | 8 | 0.33 ± 0.13 | 0.42 ± 0.01 | 0.58 |
| probe | 1 | 16 | 0.32 ± 0.12 | 0.42 ± 0.03 | 0.66 |
| probe | 1 | 32 | 0.30 ± 0.11 | 0.43 ± 0.02 | 0.74 |
| distance | 1 | 8 | 0.33 ± 0.05 | 0.34 ± 0.03 | 0.58 |
| distance | 1 | 16 | 0.34 ± 0.07 | 0.39 ± 0.01 | 0.66 |
| distance | 1 | 32 | 0.34 ± 0.08 | 0.45 ± 0.02 | 0.74 |

## Mean final distance to goal (lower is better)

| mode | k | H | P0 mlp | P3 + innovation | true (oracle) |
|---|---|---|---|---|---|
| latent | 1 | 8 | 0.37 ± 0.05 | 0.36 ± 0.00 | 0.16 |
| latent | 1 | 16 | 0.35 ± 0.07 | 0.32 ± 0.01 | 0.12 |
| latent | 1 | 32 | 0.33 ± 0.08 | 0.23 ± 0.02 | 0.10 |
| probe | 1 | 8 | 0.29 ± 0.08 | 0.24 ± 0.00 | 0.16 |
| probe | 1 | 16 | 0.29 ± 0.08 | 0.23 ± 0.01 | 0.12 |
| probe | 1 | 32 | 0.31 ± 0.07 | 0.24 ± 0.00 | 0.10 |
| distance | 1 | 8 | 0.32 ± 0.04 | 0.35 ± 0.02 | 0.16 |
| distance | 1 | 16 | 0.31 ± 0.05 | 0.30 ± 0.01 | 0.12 |
| distance | 1 | 32 | 0.31 ± 0.05 | 0.24 ± 0.01 | 0.10 |

## Paired by seed: P3 + innovation minus P0 (final distance; negative = P3 + innovation better)

| mode | k | H | per seed | P3+innov better in |
|---|---|---|---|---|
| latent | 1 | 8 | -0.073, +0.019, +0.040 | 1/3 |
| latent | 1 | 16 | -0.095, +0.007, +0.022 | 1/3 |
| latent | 1 | 32 | -0.191, -0.064, -0.039 | 3/3 |
| probe | 1 | 8 | -0.167, -0.002, +0.002 | 2/3 |
| probe | 1 | 16 | -0.157, -0.017, +0.002 | 2/3 |
| probe | 1 | 32 | -0.160, -0.012, -0.020 | 3/3 |
| distance | 1 | 8 | -0.004, +0.052, +0.035 | 1/3 |
| distance | 1 | 16 | -0.084, +0.027, +0.046 | 1/3 |
| distance | 1 | 32 | -0.143, -0.049, -0.005 | 3/3 |

Plots: `success.png`, `final_dist.png`, `success_vs_true_steps.png`.

**Conclusion (held-out mazes, 3 seeds; encoders with episode-centred SIGReg):** every learned-model planner is below the true dynamics with a straight-line cost (0.58 / 0.66 / 0.74 at H = 8 / 16 / 32):

| success, H = 8 / 16 / 32 | latent | probe (straight line) | learned distance |
|---|---|---|---|
| P0 | 0.28 / 0.28 / 0.32 | 0.33 / 0.32 / 0.30 | 0.33 / 0.34 / 0.34 |
| P3 + innovation | 0.35 / 0.37 / 0.45 | 0.42 / 0.42 / 0.43 | 0.34 / 0.39 / 0.45 |

The learned distance adds nothing over the straight-line probe cost, as its poor heads predicted (held-out ρ 0.46–0.72): 5 of 6 encoders don't represent the layout (`experiments/2026-11-23-layout-probe-2`). Goals more than 32 true steps away: 0% for every planner, including the oracle. P3 + innovation's planners are ahead of P0's in every cost (its world model is also far more accurate: 1-step 0.06 vs 0.37 × copy). A baseline for the fixes, not a result about the learned distance.
