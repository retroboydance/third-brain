# M4 B3: planning with belief-state models (H3)

Models from `experiments/2026-11-21-m4-variants-2`: P0 mlp × 5 seeds, P3 (z input) × 5 seeds, P3 + innovation × 5 seeds. CEM: 256 samples, 32 elites, 5 iterations; 128 episodes (seed 1), T = 60, identical across models, H and k.

**Hypothesis (H3):** the model whose imagination stays on the N(0, I) manifold (P3 + innovation) plans better at long horizons and with open-loop execution (k > 1), where drift isn't corrected away; P0's better 16–32-step accuracy (H1) predicts the opposite.

## Success rate

| mode | k | H | P0 mlp | P3 (z input) | P3 + innovation | true (oracle) |
|---|---|---|---|---|---|---|
| latent | 1 | 8 | 0.46 ± 0.02 | 0.51 ± 0.02 | 0.46 ± 0.02 | 1.00 |
| latent | 1 | 16 | 0.97 ± 0.02 | 1.00 ± 0.00 | 0.99 ± 0.01 | 1.00 |
| latent | 1 | 32 | 1.00 ± 0.00 | 0.99 ± 0.01 | 1.00 ± 0.01 | 1.00 |
| latent | 8 | 8 | 0.45 ± 0.02 | 0.51 ± 0.01 | 0.46 ± 0.01 | 1.00 |
| latent | 8 | 16 | 0.96 ± 0.01 | 0.99 ± 0.01 | 0.96 ± 0.02 | 1.00 |
| latent | 8 | 32 | 1.00 ± 0.00 | 0.98 ± 0.01 | 1.00 ± 0.01 | 1.00 |
| probe | 1 | 8 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 |
| probe | 1 | 16 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 |
| probe | 1 | 32 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 |
| probe | 8 | 8 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 |
| probe | 8 | 16 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 |
| probe | 8 | 32 | 1.00 ± 0.00 | 0.99 ± 0.01 | 1.00 ± 0.00 | 1.00 |

## Mean final distance to goal (lower is better)

| mode | k | H | P0 mlp | P3 (z input) | P3 + innovation | true (oracle) |
|---|---|---|---|---|---|---|
| latent | 1 | 8 | 0.34 ± 0.01 | 0.31 ± 0.01 | 0.32 ± 0.01 | 0.01 |
| latent | 1 | 16 | 0.04 ± 0.01 | 0.07 ± 0.00 | 0.03 ± 0.01 | 0.02 |
| latent | 1 | 32 | 0.05 ± 0.00 | 0.18 ± 0.02 | 0.05 ± 0.01 | 0.04 |
| latent | 8 | 8 | 0.34 ± 0.01 | 0.31 ± 0.01 | 0.33 ± 0.01 | 0.00 |
| latent | 8 | 16 | 0.05 ± 0.01 | 0.08 ± 0.01 | 0.05 ± 0.02 | 0.02 |
| latent | 8 | 32 | 0.04 ± 0.00 | 0.22 ± 0.02 | 0.05 ± 0.00 | 0.05 |
| probe | 1 | 8 | 0.01 ± 0.00 | 0.04 ± 0.00 | 0.02 ± 0.00 | 0.01 |
| probe | 1 | 16 | 0.03 ± 0.00 | 0.07 ± 0.00 | 0.04 ± 0.00 | 0.02 |
| probe | 1 | 32 | 0.06 ± 0.00 | 0.12 ± 0.01 | 0.07 ± 0.00 | 0.04 |
| probe | 8 | 8 | 0.03 ± 0.00 | 0.10 ± 0.01 | 0.06 ± 0.00 | 0.00 |
| probe | 8 | 16 | 0.03 ± 0.00 | 0.10 ± 0.00 | 0.06 ± 0.01 | 0.02 |
| probe | 8 | 32 | 0.05 ± 0.00 | 0.12 ± 0.01 | 0.07 ± 0.00 | 0.05 |

## Paired by seed: P3 + innovation minus P0 (final distance; negative = P3 + innovation better)

| mode | k | H | per seed | P3+innov better in |
|---|---|---|---|---|
| latent | 1 | 8 | -0.007, -0.028, -0.019, -0.009, +0.009 | 4/5 |
| latent | 1 | 16 | -0.003, -0.029, -0.004, -0.017, +0.002 | 4/5 |
| latent | 1 | 32 | -0.012, +0.016, +0.000, +0.009, -0.003 | 2/5 |
| latent | 8 | 8 | +0.007, -0.018, -0.010, -0.013, -0.002 | 4/5 |
| latent | 8 | 16 | -0.008, -0.015, -0.000, +0.035, +0.005 | 3/5 |
| latent | 8 | 32 | +0.003, +0.011, +0.003, +0.010, -0.003 | 1/5 |
| probe | 1 | 8 | +0.011, +0.003, +0.010, +0.009, +0.012 | 0/5 |
| probe | 1 | 16 | +0.004, +0.005, +0.007, -0.000, +0.010 | 1/5 |
| probe | 1 | 32 | +0.014, +0.014, +0.003, +0.006, +0.004 | 0/5 |
| probe | 8 | 8 | +0.033, +0.016, +0.026, +0.024, +0.028 | 0/5 |
| probe | 8 | 16 | +0.037, +0.019, +0.028, +0.033, +0.028 | 0/5 |
| probe | 8 | 32 | +0.021, +0.010, +0.018, +0.015, +0.018 | 0/5 |

Plots: `success.png`, `final_dist.png`.

Resumed from `experiments/2026-11-21-m4-planning` (rows marked `reused_from`; that run was stopped because P3 used an exact batched solve per sample, ≈ 40× slower; the CG rotation used here matches it to 2e-5).

**Conclusion (5 seeds per model; stage 1):**

1. **Success rate can't separate the models on stage 1.** With the probe cost every model reaches ≥ 98% at every H and k; with the latent cost all fail ≈ 50% at H = 8 (latent geometry, as in M3) and reach ≥ 96% from H = 16. Stage 1 is too easy to test H3 through success.
2. **Final precision, with the probe cost (model error isolated): P0 < P3 + innovation < plain P3 at every H and k.** P3 + innovation is never better than P0 (0/5 seeds at k = 8 for every H; e.g. H = 16, k = 8: 0.030 vs 0.058). With 8 actions open loop, P0 matches the true-dynamics oracle at H = 32 (0.050 vs 0.050).
3. **With the latent cost, P0 and P3 + innovation are indistinguishable** (paired differences ±0.03, mixed signs): latent-cost geometry dominates model error.
4. **Gross drift does hurt planning:** plain P3 ends 0.18–0.22 from the goal at H = 32 with the latent cost, vs ≈ 0.05 for the others.
5. **What predicts planning precision?** Spearman ρ across runs between final distance (probe cost, k = 8, H = 32) and H1 metrics: open-loop error at k = H: +0.92 (all 15), +0.77 (P0 and P3 + innovation only). Latent-scale drift at k = H: +0.89 / +0.72. Drift at k = 64, beyond the planning horizon: +0.48 / **−0.70**.

**H3 verdict (stage 1):** not supported as stated. Planning tracks prediction accuracy *within* the planning horizon; P3 + innovation's advantage — stability beyond ≈ 50 steps — lies outside any horizon the planner uses, and among the two good models it goes with *worse* planning. The weak form holds: large drift (plain P3) is bad for planning. A fair test needs tasks where the useful planning horizon is longer than P0's accurate range (stages 2–5).
