# Avenue A: learned step-counting distance (theory-notes §11)

Frozen encoders from `experiments/2026-11-22-m4-variants-stage2-serpentine-reflect0.1`; head: MLP 256×2 → 64, ℓ2. 3000 steps, 32 × 32 transitions and 2048 random pairs per step, dual ascent μ₀ = 10.0, η = 100.0, tolerance 0.001.

**Hypothesis:** the learned d tracks the true step count, detours included (ρ near 1, greedy descent from the other room near 100%), where the straight-line and latent costs don't.

Evaluation: 24 goals in the right room, starts in the left, 40 starts each; truth = BFS steps on a lattice of agent positions.

| model | seed | straight line ρ / greedy | latent ρ / greedy | learned ρ / greedy | learned rel. error |
|---|---|---|---|---|---|
| invariant-innov | 0 | 0.62 / 0.03 | -0.17 / 0.01 | 1.00 / 0.90 | 0.21 |
| invariant-innov | 1 | 0.62 / 0.03 | -0.02 / 0.01 | 1.00 / 0.88 | 0.21 |
| invariant-innov | 2 | 0.62 / 0.03 | -0.10 / 0.01 | 1.00 / 0.92 | 0.21 |
| mlp | 0 | 0.62 / 0.03 | -0.16 / 0.01 | 1.00 / 0.96 | 0.21 |
| mlp | 1 | 0.62 / 0.03 | -0.09 / 0.01 | 1.00 / 0.91 | 0.20 |
| mlp | 2 | 0.62 / 0.03 | -0.14 / 0.01 | 1.00 / 0.95 | 0.21 |

`cost_maps.png`.

**Conclusion:** (to fill in)
