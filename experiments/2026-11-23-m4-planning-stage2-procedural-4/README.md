# M4 B3: planning with belief-state models (H3)

Models from `experiments/2026-11-23-m4-variants-stage2-procedural-reflect0.1-centred-4`: P0 mlp × 3 seeds, P3 + innovation × 3 seeds. CEM: 256 samples, 32 elites, 5 iterations; 128 episodes (seed 1), T = 100, goals: auto, distance heads: experiments/2026-11-23-distance-heads-stage2-procedural-reflect0.1-layout. (auto = other room on stage 2), identical across models, H and k.

**Hypothesis (H3):** the model whose imagination stays on the N(0, I) manifold (P3 + innovation) plans better at long horizons and with open-loop execution (k > 1), where drift isn't corrected away; P0's better 16–32-step accuracy (H1) predicts the opposite.

## Success rate

| mode | k | H | P0 mlp | P3 + innovation | true (oracle) |
|---|---|---|---|---|---|
| distance | 1 | 32 | 0.33 ± 0.10 | 0.41 ± 0.02 | 0.74 |
| distance | 1 | 64 | 0.36 ± 0.10 | 0.43 ± 0.01 | 0.82 |
| distance | 1 | 96 | 0.34 ± 0.09 | 0.46 ± 0.02 | 0.84 |

## Mean final distance to goal (lower is better)

| mode | k | H | P0 mlp | P3 + innovation | true (oracle) |
|---|---|---|---|---|---|
| distance | 1 | 32 | 0.31 ± 0.07 | 0.25 ± 0.01 | 0.10 |
| distance | 1 | 64 | 0.29 ± 0.07 | 0.25 ± 0.01 | 0.07 |
| distance | 1 | 96 | 0.31 ± 0.07 | 0.25 ± 0.00 | 0.08 |

## Paired by seed: P3 + innovation minus P0 (final distance; negative = P3 + innovation better)

| mode | k | H | per seed | P3+innov better in |
|---|---|---|---|---|
| distance | 1 | 32 | -0.150, -0.030, +0.007 | 2/3 |
| distance | 1 | 64 | -0.137, -0.018, +0.012 | 2/3 |
| distance | 1 | 96 | -0.162, -0.024, -0.012 | 3/3 |

Plots: `success.png`, `final_dist.png`, `success_vs_true_steps.png`.

**Conclusion:** (to fill in)

**Conclusion (long horizons):** true dynamics keeps improving (0.74 → 0.82 → 0.84 at H 32/64/96); both learned models stay flat (P0 0.20–0.45, P3+ 0.39–0.49). At H = 96 P3+ beats P0 in 3/3 seeds (0.45/0.45/0.49 vs 0.21/0.41/0.41): H3's direction, small. The gap to the oracle (~0.4) is imagination, not horizon.
