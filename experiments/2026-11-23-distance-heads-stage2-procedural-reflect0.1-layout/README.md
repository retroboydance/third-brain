# Avenue A: learned step-counting distance (theory-notes §11)

Frozen encoders from `experiments/2026-11-23-m4-variants-stage2-procedural-reflect0.1-centred-4`; head: MLP 256×2 → 64, ℓ2. 3000 steps, 32 × 64 transitions and 2048 random pairs per step, dual ascent μ₀ = 10.0, η = 100.0, tolerance 0.001; symmetric, cap off.

**Hypothesis:** the learned d tracks the true step count, detours included (ρ near 1, greedy descent from the other room near 100%), where the straight-line and latent costs don't.

Evaluation: 24 goals in the right room, starts in the left, 40 starts each; truth = BFS steps on a lattice of agent positions.

| model | seed | straight line ρ / greedy | latent ρ / greedy | learned ρ / greedy | learned rel. error |
|---|---|---|---|---|---|
| invariant-innov | 0 | 0.73 / 0.22 | 0.36 / 0.22 | 0.74 / 0.45 | – |
| invariant-innov | 1 | 0.73 / 0.22 | 0.32 / 0.19 | 0.74 / 0.44 | – |
| invariant-innov | 2 | 0.73 / 0.22 | 0.34 / 0.20 | 0.74 / 0.44 | – |
| mlp | 0 | 0.73 / 0.22 | 0.75 / 0.48 | 0.74 / 0.43 | – |
| mlp | 1 | 0.73 / 0.22 | 0.40 / 0.20 | 0.75 / 0.44 | – |
| mlp | 2 | 0.73 / 0.22 | 0.41 / 0.21 | 0.74 / 0.45 | – |

Procedural mazes, ρ / greedy on training layouts | held-out layouts:

| model | seed | straight (train) | straight (held out) | latent (train) | latent (held out) | learned (train) | learned (held out) |
|---|---|---|---|---|---|---|---|
| invariant-innov | 0 | 0.72 / 0.25 | 0.73 / 0.22 | 0.37 / 0.24 | 0.36 / 0.22 | 0.76 / 0.51 | 0.74 / 0.45 |
| invariant-innov | 1 | 0.72 / 0.25 | 0.73 / 0.22 | 0.33 / 0.22 | 0.32 / 0.19 | 0.76 / 0.51 | 0.74 / 0.44 |
| invariant-innov | 2 | 0.72 / 0.25 | 0.73 / 0.22 | 0.37 / 0.22 | 0.34 / 0.20 | 0.76 / 0.50 | 0.74 / 0.44 |
| mlp | 0 | 0.72 / 0.25 | 0.73 / 0.22 | 0.76 / 0.51 | 0.75 / 0.48 | 0.75 / 0.50 | 0.74 / 0.43 |
| mlp | 1 | 0.72 / 0.25 | 0.73 / 0.22 | 0.48 / 0.24 | 0.40 / 0.20 | 0.76 / 0.49 | 0.75 / 0.44 |
| mlp | 2 | 0.72 / 0.25 | 0.73 / 0.22 | 0.47 / 0.23 | 0.41 / 0.21 | 0.76 / 0.51 | 0.74 / 0.45 |

`cost_maps.png`.

**Conclusion:** better than the plain heads on the same encoders, and the same for every encoder: held-out ρ 0.74–0.75 (plain 0.46–0.72), greedy descent 0.43–0.45 (plain 0.17–0.39; straight line 0.21), training layouts barely higher (ρ 0.75–0.76). That the six heads agree to ±0.01 whatever the encoder says the head's own layout CNN does the work. Still far from a fixed maze (ρ 0.997, greedy 95%), and distances are compressed (mean pair distance ≈ 4 steps with edges at ≈ 1.15): under-trained or under-constrained (pairs only within 64-step episodes).
