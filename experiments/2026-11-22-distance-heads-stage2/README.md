# Avenue A: learned step-counting distance (theory-notes §11)

Frozen encoders from `experiments/2026-11-21-m4-variants-stage2`; head: MLP 256×2 → 64, ℓ2. 3000 steps, 32 × 32 transitions and 2048 random pairs per step, dual ascent μ₀ = 10.0, η = 100.0, tolerance 0.001.

**Hypothesis:** the learned d tracks the true step count, detours included (ρ near 1, greedy descent from the other room near 100%), where the straight-line and latent costs don't.

Evaluation: 24 goals in the right room, starts in the left, 40 starts each; truth = BFS steps on a lattice of agent positions.

| model | seed | straight line ρ / greedy | latent ρ / greedy | learned ρ / greedy | learned rel. error |
|---|---|---|---|---|---|
| invariant-innov | 0 | 0.80 / 0.27 | 0.48 / 0.04 | 0.90 / 1.00 | 0.16 |
| invariant-innov | 1 | 0.80 / 0.27 | 0.48 / 0.04 | 0.91 / 1.00 | 0.16 |
| invariant-innov | 2 | 0.80 / 0.27 | 0.47 / 0.03 | 0.90 / 1.00 | 0.16 |
| invariant-innov | 3 | 0.80 / 0.27 | 0.49 / 0.04 | 0.90 / 1.00 | 0.17 |
| invariant-innov | 4 | 0.80 / 0.27 | 0.47 / 0.04 | 0.90 / 1.00 | 0.16 |
| mlp | 0 | 0.80 / 0.27 | 0.42 / 0.03 | 0.91 / 1.00 | 0.16 |
| mlp | 1 | 0.80 / 0.27 | 0.51 / 0.04 | 0.91 / 1.00 | 0.16 |
| mlp | 2 | 0.80 / 0.27 | 0.46 / 0.03 | 0.91 / 1.00 | 0.16 |
| mlp | 3 | 0.80 / 0.27 | 0.48 / 0.02 | 0.91 / 1.00 | 0.16 |
| mlp | 4 | 0.80 / 0.27 | 0.45 / 0.03 | 0.90 / 1.00 | 0.16 |
| none | 0 | 0.80 / 0.27 | 0.47 / 0.03 | 0.91 / 1.00 | 0.16 |
| none | 1 | 0.80 / 0.27 | 0.46 / 0.03 | 0.90 / 1.00 | 0.16 |
| none | 2 | 0.80 / 0.27 | 0.50 / 0.03 | 0.91 / 1.00 | 0.16 |
| none | 3 | 0.80 / 0.27 | 0.48 / 0.03 | 0.90 / 1.00 | 0.16 |
| none | 4 | 0.80 / 0.27 | 0.46 / 0.03 | 0.91 / 1.00 | 0.16 |

`cost_maps.png`.

**Conclusion (15 heads: 3 world models × 5 seeds, frozen stage 2 encoders):**

| mean over 5 seeds | straight line | latent ‖z − z_g‖² | **learned d** |
|---|---|---|---|
| Spearman ρ with true steps | 0.80 | 0.46–0.48 | **0.90–0.91** |
| greedy descent from the other room | 27% | 3–4% | **100%** (all 15) |

1. **The learned distance follows the detour** (`cost_maps.png`: in the left room its contours centre on the doorway, like the true step count; the straight line ignores the wall; the latent cost is the M3 plateau: flat, bumpy, informative only near the goal).
2. **Greedy descent never gets stuck** (100% for every head), vs 27% for the straight line and 3–4% for the latent cost.
3. **It overestimates by ≈ 16%** (mean relative error 0.16; mean random-pair distance 9.5 steps). Consistent with the constraint slack: the top 1% of transitions are 1.24 long (§11: d ≤ (1 + ε) d_G), and ℓ2 rounds the true Chebyshev-shaped contours (squares) into circles.
4. **Identical across world models** (ρ within 0.01; memoryless, P0, P3 + innovation): the cost depends on the encoder's information, and every encoder holds position (kNN R² 0.999).
5. ≈ 48 s per head on GPU (3000 steps).

