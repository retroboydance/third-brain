# M4 B3: planning with belief-state models (H3)

Models from `experiments/2026-11-21-m4-variants-stage2`: memoryless × 5 seeds, P0 mlp × 5 seeds, P3 + innovation × 5 seeds. CEM: 256 samples, 32 elites, 5 iterations; 128 episodes (seed 1), T = 80, goals: auto (auto = other room on stage 2), identical across models, H and k.

**Hypothesis (H3):** the model whose imagination stays on the N(0, I) manifold (P3 + innovation) plans better at long horizons and with open-loop execution (k > 1), where drift isn't corrected away; P0's better 16–32-step accuracy (H1) predicts the opposite.

## Success rate

| mode | k | H | memoryless | P0 mlp | P3 + innovation | true (oracle) |
|---|---|---|---|---|---|---|
| latent | 1 | 8 | 0.09 ± 0.02 | 0.10 ± 0.05 | 0.10 ± 0.03 | 0.74 |
| latent | 1 | 16 | 0.85 ± 0.04 | 0.90 ± 0.03 | 0.81 ± 0.08 | 0.84 |
| latent | 1 | 32 | 0.70 ± 0.06 | 0.68 ± 0.03 | 0.81 ± 0.07 | 0.88 |
| latent | 1 | 48 | 0.33 ± 0.10 | 0.30 ± 0.06 | 0.44 ± 0.08 | 0.88 |
| latent | 8 | 8 | 0.06 ± 0.01 | 0.06 ± 0.03 | 0.07 ± 0.02 | 0.71 |
| latent | 8 | 16 | 0.79 ± 0.05 | 0.82 ± 0.08 | 0.70 ± 0.08 | 0.81 |
| latent | 8 | 32 | 0.90 ± 0.05 | 0.91 ± 0.02 | 0.88 ± 0.04 | 0.87 |
| latent | 8 | 48 | 0.42 ± 0.04 | 0.53 ± 0.12 | 0.50 ± 0.09 | 0.88 |
| probe | 1 | 8 | 0.62 ± 0.01 | 0.59 ± 0.04 | 0.66 ± 0.04 | 0.74 |
| probe | 1 | 16 | 0.67 ± 0.04 | 0.61 ± 0.03 | 0.66 ± 0.03 | 0.84 |
| probe | 1 | 32 | 0.76 ± 0.04 | 0.72 ± 0.04 | 0.74 ± 0.07 | 0.88 |
| probe | 1 | 48 | 0.83 ± 0.06 | 0.85 ± 0.08 | 0.79 ± 0.05 | 0.88 |
| probe | 8 | 8 | 0.61 ± 0.02 | 0.60 ± 0.02 | 0.61 ± 0.03 | 0.71 |
| probe | 8 | 16 | 0.66 ± 0.02 | 0.62 ± 0.03 | 0.62 ± 0.03 | 0.81 |
| probe | 8 | 32 | 0.77 ± 0.02 | 0.73 ± 0.01 | 0.71 ± 0.04 | 0.87 |
| probe | 8 | 48 | 0.85 ± 0.03 | 0.86 ± 0.03 | 0.79 ± 0.03 | 0.88 |

## Mean final distance to goal (lower is better)

| mode | k | H | memoryless | P0 mlp | P3 + innovation | true (oracle) |
|---|---|---|---|---|---|---|
| latent | 1 | 8 | 0.58 ± 0.02 | 0.55 ± 0.04 | 0.56 ± 0.01 | 0.08 |
| latent | 1 | 16 | 0.12 ± 0.03 | 0.07 ± 0.02 | 0.14 ± 0.05 | 0.06 |
| latent | 1 | 32 | 0.17 ± 0.02 | 0.17 ± 0.01 | 0.12 ± 0.02 | 0.06 |
| latent | 1 | 48 | 0.32 ± 0.01 | 0.30 ± 0.02 | 0.27 ± 0.03 | 0.07 |
| latent | 8 | 8 | 0.58 ± 0.01 | 0.57 ± 0.03 | 0.57 ± 0.02 | 0.09 |
| latent | 8 | 16 | 0.15 ± 0.04 | 0.11 ± 0.04 | 0.20 ± 0.05 | 0.06 |
| latent | 8 | 32 | 0.09 ± 0.01 | 0.08 ± 0.01 | 0.09 ± 0.02 | 0.08 |
| latent | 8 | 48 | 0.27 ± 0.01 | 0.22 ± 0.04 | 0.23 ± 0.03 | 0.08 |
| probe | 1 | 8 | 0.14 ± 0.01 | 0.15 ± 0.01 | 0.13 ± 0.01 | 0.08 |
| probe | 1 | 16 | 0.13 ± 0.01 | 0.16 ± 0.01 | 0.14 ± 0.01 | 0.06 |
| probe | 1 | 32 | 0.12 ± 0.01 | 0.14 ± 0.01 | 0.13 ± 0.02 | 0.06 |
| probe | 1 | 48 | 0.12 ± 0.01 | 0.10 ± 0.02 | 0.13 ± 0.02 | 0.07 |
| probe | 8 | 8 | 0.15 ± 0.00 | 0.15 ± 0.01 | 0.16 ± 0.01 | 0.09 |
| probe | 8 | 16 | 0.13 ± 0.01 | 0.15 ± 0.01 | 0.16 ± 0.01 | 0.06 |
| probe | 8 | 32 | 0.12 ± 0.01 | 0.12 ± 0.00 | 0.14 ± 0.01 | 0.08 |
| probe | 8 | 48 | 0.12 ± 0.01 | 0.10 ± 0.01 | 0.13 ± 0.01 | 0.08 |

## Paired by seed: P3 + innovation minus P0 (final distance; negative = P3 + innovation better)

| mode | k | H | per seed | P3+innov better in |
|---|---|---|---|---|
| latent | 1 | 8 | -0.036, +0.005, +0.014, +0.013, +0.053 | 1/5 |
| latent | 1 | 16 | +0.112, +0.100, +0.060, +0.035, +0.018 | 0/5 |
| latent | 1 | 32 | -0.069, -0.062, -0.031, -0.012, -0.056 | 5/5 |
| latent | 1 | 48 | -0.049, -0.047, -0.030, -0.020, -0.027 | 5/5 |
| latent | 8 | 8 | -0.036, -0.001, +0.030, -0.013, +0.032 | 3/5 |
| latent | 8 | 16 | +0.134, +0.125, +0.082, +0.032, +0.068 | 0/5 |
| latent | 8 | 32 | +0.026, -0.005, +0.005, +0.014, +0.009 | 1/5 |
| latent | 8 | 48 | +0.055, -0.004, +0.020, -0.003, -0.017 | 3/5 |
| probe | 1 | 8 | -0.025, -0.019, -0.024, -0.031, -0.008 | 5/5 |
| probe | 1 | 16 | -0.027, -0.018, -0.026, -0.006, -0.012 | 5/5 |
| probe | 1 | 32 | -0.043, +0.023, +0.028, -0.009, -0.013 | 3/5 |
| probe | 1 | 48 | -0.021, +0.050, +0.079, -0.013, +0.027 | 2/5 |
| probe | 8 | 8 | -0.011, +0.025, +0.013, +0.015, +0.009 | 1/5 |
| probe | 8 | 16 | -0.009, +0.013, +0.011, +0.009, +0.028 | 1/5 |
| probe | 8 | 32 | +0.015, +0.032, +0.040, +0.008, +0.006 | 0/5 |
| probe | 8 | 48 | +0.022, +0.053, +0.053, +0.014, +0.037 | 0/5 |

Plots: `success.png`, `final_dist.png`.

**Conclusion (stage 2, goals in the other room, 5 seeds per model):**

1. **The straight-line cost is the bottleneck.** Even with the true dynamics, CEM with Euclidean distance reaches only 71–88% of goals (agents push against the wall). With the probe cost (same Euclidean cost, learned model) every model gets 0.59–0.86, rising with H.
2. **Model choice barely matters.** With the probe cost the three models are within ≈ 0.05 of each other everywhere; the memoryless model, whose 64-step rollouts are worst by far (H1), plans as well as any. With the latent cost the spread is ≈ 0.1, mixed in direction.
3. **The latent cost peaks at H = 16 and degrades at long horizons when replanning every step** (success ≈ 0.85 at H = 16, matching the true oracle's 0.84; 0.30–0.44 at H = 48). Executing 8 actions per plan recovers H = 32 (≈ 0.90 for all models): with long plans, replanning every step dithers.
4. **The one place P3 + innovation is consistently better:** latent cost, replanning every step, H = 32 and 48 (lower final distance 5/5 seeds; success 0.81 vs 0.68 and 0.44 vs 0.30). But it is worse at H = 16 in the same mode (0/5), and the edge disappears with k = 8, where all models do better anyway. Spearman correlations between final distance and the drift metrics are weak and inconsistent in sign (−0.35 to +0.80 across settings).

**H3 on stage 2:** not supported as a general claim; a narrow, suggestive effect (latent cost, long H, k = 1) worth one targeted follow-up, not a result. The dominant problem is the cost's geometry (straight-line distance through a wall), which no predictor fixes. Next direction: a learned temporal-distance cost (chat, 2026-11-21, avenue A).
