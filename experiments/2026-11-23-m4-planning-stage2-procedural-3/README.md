# M4 B3: planning with belief-state models (H3)

Models from `experiments/2026-11-23-m4-variants-stage2-procedural-reflect0.1-centred-4`: P0 mlp × 3 seeds, P3 + innovation × 3 seeds. CEM: 256 samples, 32 elites, 5 iterations; 128 episodes (seed 1), T = 100, goals: auto, distance heads: experiments/2026-11-23-distance-heads-stage2-procedural-reflect0.1-layout. (auto = other room on stage 2), identical across models, H and k.

**Hypothesis (H3):** the model whose imagination stays on the N(0, I) manifold (P3 + innovation) plans better at long horizons and with open-loop execution (k > 1), where drift isn't corrected away; P0's better 16–32-step accuracy (H1) predicts the opposite.

## Success rate

| mode | k | H | P0 mlp | P3 + innovation | true (oracle) |
|---|---|---|---|---|---|
| distance | 1 | 8 | 0.36 ± 0.08 | 0.42 ± 0.01 | 0.58 |
| distance | 1 | 16 | 0.33 ± 0.08 | 0.42 ± 0.03 | 0.67 |
| distance | 1 | 32 | 0.33 ± 0.10 | 0.41 ± 0.02 | 0.74 |

## Mean final distance to goal (lower is better)

| mode | k | H | P0 mlp | P3 + innovation | true (oracle) |
|---|---|---|---|---|---|
| distance | 1 | 8 | 0.29 ± 0.07 | 0.23 ± 0.01 | 0.16 |
| distance | 1 | 16 | 0.30 ± 0.07 | 0.24 ± 0.01 | 0.12 |
| distance | 1 | 32 | 0.31 ± 0.07 | 0.25 ± 0.01 | 0.10 |

## Paired by seed: P3 + innovation minus P0 (final distance; negative = P3 + innovation better)

| mode | k | H | per seed | P3+innov better in |
|---|---|---|---|---|
| distance | 1 | 8 | -0.157, +0.001, -0.005 | 2/3 |
| distance | 1 | 16 | -0.144, -0.019, -0.009 | 3/3 |
| distance | 1 | 32 | -0.150, -0.030, +0.007 | 2/3 |

Plots: `success.png`, `final_dist.png`, `success_vs_true_steps.png`.

**Conclusion (held-out mazes, layout-conditioned heads):** planning doesn't improve. Success H = 8 / 16 / 32: P3 + innovation 0.42 / 0.42 / 0.41 (plain heads 0.34 / 0.39 / 0.45), P0 0.36 / 0.33 / 0.33 (plain 0.33 / 0.34 / 0.34); true dynamics + straight line 0.58 / 0.67 / 0.74. Goals 16–32 true steps away: 7–16%; beyond 32: 0%. Better heads (ρ 0.74 vs 0.46–0.72) aren't enough: the head is still mediocre, and the world models have to imagine collisions in mazes whose walls their latents mostly don't carry. A ghosting test for general mazes (`probes.ghosting.impossible_rate`) was inconclusive: decoding real latents already gives 15–31% "impossible" positions near walls, so the probe error swamps the effect.
