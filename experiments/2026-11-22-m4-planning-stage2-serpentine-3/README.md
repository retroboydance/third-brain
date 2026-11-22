# M4 B3: planning with belief-state models (H3)

Models from `experiments/2026-11-22-m4-variants-stage2-serpentine-reflect0.1`: P0 mlp × 3 seeds, P3 + innovation × 3 seeds. CEM: 256 samples, 32 elites, 5 iterations; 128 episodes (seed 1), T = 120, goals: auto (auto = other room on stage 2), identical across models, H and k.

**Hypothesis (H3):** the model whose imagination stays on the N(0, I) manifold (P3 + innovation) plans better at long horizons and with open-loop execution (k > 1), where drift isn't corrected away; P0's better 16–32-step accuracy (H1) predicts the opposite.

## Success rate

| mode | k | H | P0 mlp | P3 + innovation | true (oracle) |
|---|---|---|---|---|---|
| distance | 1 | 8 | 0.36 ± 0.03 | 0.57 ± 0.10 | 0.10 |
| distance | 1 | 16 | 0.43 ± 0.09 | 0.52 ± 0.10 | 0.11 |
| distance | 1 | 32 | 0.48 ± 0.01 | 0.69 ± 0.04 | 0.21 |
| distance | 1 | 64 | 0.64 ± 0.03 | 0.66 ± 0.09 | 0.39 |
| true_distance | 1 | 8 | 0.99 ± 0.01 | 0.99 ± 0.00 | 0.10 |
| true_distance | 1 | 16 | 0.96 ± 0.02 | 0.96 ± 0.01 | 0.11 |
| true_distance | 1 | 32 | 0.95 ± 0.01 | 0.93 ± 0.01 | 0.21 |
| true_distance | 1 | 64 | 0.94 ± 0.01 | 0.93 ± 0.01 | 0.39 |

## Mean final distance to goal (lower is better)

| mode | k | H | P0 mlp | P3 + innovation | true (oracle) |
|---|---|---|---|---|---|
| distance | 1 | 8 | 0.44 ± 0.01 | 0.31 ± 0.09 | 0.35 |
| distance | 1 | 16 | 0.40 ± 0.06 | 0.35 ± 0.08 | 0.32 |
| distance | 1 | 32 | 0.36 ± 0.02 | 0.26 ± 0.03 | 0.26 |
| distance | 1 | 64 | 0.29 ± 0.01 | 0.29 ± 0.07 | 0.19 |
| true_distance | 1 | 8 | 0.03 ± 0.00 | 0.03 ± 0.00 | 0.35 |
| true_distance | 1 | 16 | 0.05 ± 0.00 | 0.05 ± 0.00 | 0.32 |
| true_distance | 1 | 32 | 0.06 ± 0.00 | 0.06 ± 0.00 | 0.26 |
| true_distance | 1 | 64 | 0.07 ± 0.00 | 0.07 ± 0.00 | 0.19 |

## Paired by seed: P3 + innovation minus P0 (final distance; negative = P3 + innovation better)

| mode | k | H | per seed | P3+innov better in |
|---|---|---|---|---|
| distance | 1 | 8 | -0.231, -0.040, -0.103 | 3/3 |
| distance | 1 | 16 | -0.088, -0.047, -0.029 | 3/3 |
| distance | 1 | 32 | -0.116, -0.064, -0.105 | 3/3 |
| distance | 1 | 64 | +0.078, -0.110, +0.016 | 1/3 |
| true_distance | 1 | 8 | -0.005, +0.003, +0.003 | 1/3 |
| true_distance | 1 | 16 | -0.002, +0.005, +0.000 | 1/3 |
| true_distance | 1 | 32 | +0.002, +0.006, -0.001 | 1/3 |
| true_distance | 1 | 64 | +0.002, +0.000, +0.002 | 0/3 |

Plots: `success.png`, `final_dist.png`, `success_vs_true_steps.png`.

**Conclusion (maze, world models trained with collision data `reflect_prob = 0.1`; 3 seeds; compare `experiments/2026-11-22-m4-planning-stage2-serpentine-2`, same settings, old data):**

| learned-distance success | H = 8 | 16 | 32 | 64 |
|---|---|---|---|---|
| P0, old data | 0.44 | 0.43 | 0.35 | 0.62 |
| P0, collision data | 0.36 | 0.43 | 0.48 | 0.64 |
| P3 + innovation, old data | 0.44 | 0.50 | 0.42 | 0.51 |
| **P3 + innovation, collision data** | **0.57** | **0.52** | **0.69** | **0.66** |
| ceiling: true dynamics + learned cost | 0.99 | 0.96 | 0.94 | 0.94 |

1. **Collision data helps P3 + innovation at every horizon** (+0.02 to +0.27), most at H = 32 (0.42 → 0.69). P0 gains at H = 32 (+0.13) but loses at H = 8 (−0.08); flat at 16 and 64.
2. **With collision data, P3 + innovation plans at least as well as P0 at every horizon:** better in 3/3 paired seeds at H = 8 (+0.21), 16 (+0.09) and 32 (+0.22); mixed at H = 64 (−0.11, +0.18, 0.00).
3. **The gain is on long routes:** at H = 8, goals ≥ 48 true steps away: P3 + innovation 33%, P0 2%.
4. Ghosting fell equally for both models (`experiments/2026-11-22-ghosting-2`), yet the planning gain is mostly P3 + innovation's: with fewer wall crossings, its more accurate long imagination (64-step error 0.78 vs 1.24 × copy) starts to pay. [conjecture; 3 seeds]
5. Still far below the ceiling (0.57–0.69 vs 0.93–0.99): imagination remains the bottleneck.

**H3, maze with collision data: supported in direction for P3 + innovation over P0 at H ≤ 32 (3/3 seeds at each), not at H = 64.** Needs more seeds before it counts.
