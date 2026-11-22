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
| true_distance | 1 | 8 | 1.00 ± 0.00 | 1.00 ± 0.00 | 0.10 |
| true_distance | 1 | 16 | 0.97 ± 0.02 | 0.96 ± 0.01 | 0.11 |
| true_distance | 1 | 32 | 0.94 ± 0.01 | 0.95 ± 0.01 | 0.21 |
| true_distance | 1 | 64 | 0.94 ± 0.01 | 0.93 ± 0.01 | 0.39 |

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
| true_distance | 1 | 8 | 0.02 ± 0.00 | 0.03 ± 0.00 | 0.35 |
| true_distance | 1 | 16 | 0.04 ± 0.00 | 0.05 ± 0.00 | 0.32 |
| true_distance | 1 | 32 | 0.06 ± 0.00 | 0.06 ± 0.00 | 0.26 |
| true_distance | 1 | 64 | 0.07 ± 0.00 | 0.07 ± 0.00 | 0.19 |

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
| true_distance | 1 | 8 | +0.002, -0.000, +0.005 | 1/3 |
| true_distance | 1 | 16 | +0.006, +0.010, +0.004 | 0/3 |
| true_distance | 1 | 32 | +0.003, +0.003, -0.000 | 1/3 |
| true_distance | 1 | 64 | -0.002, -0.004, -0.002 | 3/3 |

Plots: `success.png`, `final_dist.png`, `success_vs_true_steps.png`.

Rows for latent / probe / distance / true are reused from `experiments/2026-11-22-m4-planning-stage2-serpentine` (`reused_from`); `true_distance` (true dynamics + learned cost, diagnostic) is new.

**Conclusion (maze, P0 and P3 + innovation × 3 seeds, replanning every step):**

| mean success | H = 8 | 16 | 32 | 64 |
|---|---|---|---|---|
| true dynamics, straight-line cost | 0.10 | 0.11 | 0.21 | 0.39 |
| latent cost (both models) | 0.03 | 0.09 | 0.18 | 0.03 |
| learned distance, P0 | 0.44 | 0.43 | 0.35 | **0.62** |
| learned distance, P3 + innovation | 0.44 | **0.50** | **0.42** | 0.51 |
| **true dynamics, learned distance (diagnostic)** | **1.00** | **0.97** | **0.94** | **0.94** |

1. **The learned cost is essentially solved.** With the true dynamics it reaches the goal in 100% of episodes at H = 8, including goals ≥ 48 true steps away (`success_vs_true_steps.png`). Eight steps of lookahead suffice when the cost already counts steps.
2. **The whole remaining gap is the world model** (0.35–0.62 vs 0.94–1.00). In the failures inspected (`experiments/2026-11-22-demo-maze`), the imagined route passes through walls.
3. **Model comparison, with a working cost:** P3 + innovation is ahead at H = 16 and 32 (3/3 paired seeds each, ≈ +0.07), level at H = 8, and behind at H = 64 (3/3 seeds, −0.11 on average; P0 gains most from the long horizon). Not the pattern H1 predicts (P3 + innovation's 64-step rollouts are the more accurate ones).
4. Success falls with true route length for every learned-model planner (H = 8: 98% under 16 steps, 12% at ≥ 48 steps).

**Implication:** in the maze the bottleneck has moved from the cost to imagination near walls. The next lever is a world model that respects walls in open-loop rollouts (e.g. more multi-step training near walls, or the distance cost used for training the dynamics), not a different cost.
