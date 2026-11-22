# Avenue A: learned step-counting distance (theory-notes §11)

Frozen encoders from `experiments/2026-11-22-m4-variants-stage2-serpentine`; head: MLP 256×2 → 64, ℓ2. 3000 steps, 32 × 32 transitions and 2048 random pairs per step, dual ascent μ₀ = 10.0, η = 100.0, tolerance 0.001.

**Hypothesis:** the learned d tracks the true step count, detours included (ρ near 1, greedy descent from the other room near 100%), where the straight-line and latent costs don't.

Evaluation: 24 goals in the right room, starts in the left, 40 starts each; truth = BFS steps on a lattice of agent positions.

| model | seed | straight line ρ / greedy | latent ρ / greedy | learned ρ / greedy | learned rel. error |
|---|---|---|---|---|---|
| invariant-innov | 0 | 0.62 / 0.03 | -0.17 / 0.01 | 1.00 / 1.00 | 0.20 |
| invariant-innov | 1 | 0.62 / 0.03 | -0.11 / 0.01 | 1.00 / 0.91 | 0.19 |
| invariant-innov | 2 | 0.62 / 0.03 | -0.10 / 0.01 | 1.00 / 0.96 | 0.20 |
| invariant-innov | 3 | 0.62 / 0.03 | -0.09 / 0.01 | 1.00 / 0.86 | 0.20 |
| invariant-innov | 4 | 0.62 / 0.03 | -0.16 / 0.01 | 1.00 / 1.00 | 0.20 |
| mlp | 0 | 0.62 / 0.03 | -0.23 / 0.01 | 1.00 / 0.96 | 0.20 |
| mlp | 1 | 0.62 / 0.03 | -0.12 / 0.01 | 1.00 / 0.95 | 0.19 |
| mlp | 2 | 0.62 / 0.03 | -0.11 / 0.01 | 1.00 / 1.00 | 0.19 |
| mlp | 3 | 0.62 / 0.03 | -0.05 / 0.01 | 1.00 / 0.91 | 0.20 |
| mlp | 4 | 0.62 / 0.03 | -0.09 / 0.01 | 1.00 / 0.96 | 0.20 |
| none | 0 | 0.62 / 0.03 | -0.12 / 0.01 | 1.00 / 0.92 | 0.21 |
| none | 1 | 0.62 / 0.03 | -0.11 / 0.01 | 1.00 / 0.95 | 0.19 |
| none | 2 | 0.62 / 0.03 | -0.07 / 0.01 | 1.00 / 1.00 | 0.20 |
| none | 3 | 0.62 / 0.03 | -0.11 / 0.01 | 1.00 / 0.95 | 0.21 |
| none | 4 | 0.62 / 0.03 | -0.09 / 0.01 | 1.00 / 0.91 | 0.20 |

`cost_maps.png`.

**Conclusion (maze, 15 heads):**

| mean over 5 seeds | straight line | latent ‖z − z_g‖² | **learned d** |
|---|---|---|---|
| Spearman ρ with true steps | 0.62 | **−0.12** | **0.997** |
| greedy descent from the other half | 3% | 1–2% | **95%** (±3–5%) |

1. **The learned distance ranks positions almost exactly by true route length** (ρ = 0.997 for every head), better than on stage 2 (0.91): in the maze the route, not the local geometry, dominates distance, and that is what the constraint chains capture.
2. **The latent cost is anti-correlated with route length** (ρ ≈ −0.12): useless here. The straight line (ρ 0.62) gets greedy descent stuck almost always (3%).
3. Overestimates by ≈ 20%; the longest transitions are ≈ 2.1 (top 1%: 1.27): a few edges stretch, consistent with (1 + ε) d_G. Greedy descent fails in 5% of cases (local ties near corners), against 0% on stage 2.
4. Same for every world model (the encoders all hold position: kNN R² 0.998).

