# Avenue A: learned step-counting distance (theory-notes §11)

Frozen encoders from `experiments/2026-11-23-m4-variants-stage2-procedural-reflect0.1`; head: MLP 256×2 → 64, ℓ2. 3000 steps, 32 × 64 transitions and 2048 random pairs per step, dual ascent μ₀ = 10.0, η = 100.0, tolerance 0.001; symmetric, cap off.

**Hypothesis:** the learned d tracks the true step count, detours included (ρ near 1, greedy descent from the other room near 100%), where the straight-line and latent costs don't.

Evaluation: 24 goals in the right room, starts in the left, 40 starts each; truth = BFS steps on a lattice of agent positions.

| model | seed | straight line ρ / greedy | latent ρ / greedy | learned ρ / greedy | learned rel. error |
|---|---|---|---|---|---|
| invariant-innov | 0 | 0.70 / 0.21 | 0.04 / 0.09 | 0.13 / 0.10 | – |
| invariant-innov | 1 | 0.70 / 0.21 | -0.00 / 0.09 | 0.03 / 0.08 | – |
| invariant-innov | 2 | 0.70 / 0.21 | 0.02 / 0.10 | 0.06 / 0.10 | – |
| mlp | 0 | 0.70 / 0.21 | 0.03 / 0.10 | 0.08 / 0.08 | – |
| mlp | 1 | 0.70 / 0.21 | 0.03 / 0.09 | 0.02 / 0.08 | – |
| mlp | 2 | 0.70 / 0.21 | -0.03 / 0.09 | 0.01 / 0.09 | – |

Procedural mazes, ρ / greedy on training layouts | held-out layouts:

| model | seed | straight (train) | straight (held out) | latent (train) | latent (held out) | learned (train) | learned (held out) |
|---|---|---|---|---|---|---|---|
| invariant-innov | 0 | 0.75 / 0.16 | 0.70 / 0.21 | 0.02 / 0.07 | 0.04 / 0.09 | -0.02 / 0.07 | 0.13 / 0.10 |
| invariant-innov | 1 | 0.75 / 0.16 | 0.70 / 0.21 | 0.05 / 0.06 | -0.00 / 0.09 | 0.04 / 0.07 | 0.03 / 0.08 |
| invariant-innov | 2 | 0.75 / 0.16 | 0.70 / 0.21 | 0.03 / 0.08 | 0.02 / 0.10 | 0.03 / 0.07 | 0.06 / 0.10 |
| mlp | 0 | 0.75 / 0.16 | 0.70 / 0.21 | 0.00 / 0.07 | 0.03 / 0.10 | -0.02 / 0.06 | 0.08 / 0.08 |
| mlp | 1 | 0.75 / 0.16 | 0.70 / 0.21 | 0.05 / 0.06 | 0.03 / 0.09 | 0.01 / 0.06 | 0.02 / 0.08 |
| mlp | 2 | 0.75 / 0.16 | 0.70 / 0.21 | 0.07 / 0.07 | -0.03 / 0.09 | 0.07 / 0.07 | 0.01 / 0.09 |

`cost_maps.png`.

**Conclusion:** invalid: the encoders don't represent the agent; see `experiments/2026-11-23-m4-variants-stage2-procedural-reflect0.1`.
