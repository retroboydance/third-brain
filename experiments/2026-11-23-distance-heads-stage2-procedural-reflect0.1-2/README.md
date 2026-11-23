# Avenue A: learned step-counting distance (theory-notes §11)

Frozen encoders from `experiments/2026-11-23-m4-variants-stage2-procedural-reflect0.1-centred-4`; head: MLP 256×2 → 64, ℓ2. 3000 steps, 32 × 64 transitions and 2048 random pairs per step, dual ascent μ₀ = 10.0, η = 100.0, tolerance 0.001; symmetric, cap off.

**Hypothesis:** the learned d tracks the true step count, detours included (ρ near 1, greedy descent from the other room near 100%), where the straight-line and latent costs don't.

Evaluation: 24 goals in the right room, starts in the left, 40 starts each; truth = BFS steps on a lattice of agent positions.

| model | seed | straight line ρ / greedy | latent ρ / greedy | learned ρ / greedy | learned rel. error |
|---|---|---|---|---|---|
| invariant-innov | 0 | 0.70 / 0.21 | 0.29 / 0.20 | 0.46 / 0.18 | – |
| invariant-innov | 1 | 0.70 / 0.21 | 0.26 / 0.19 | 0.47 / 0.17 | – |
| invariant-innov | 2 | 0.70 / 0.21 | 0.26 / 0.20 | 0.54 / 0.20 | – |
| mlp | 0 | 0.70 / 0.21 | 0.72 / 0.41 | 0.72 / 0.39 | – |
| mlp | 1 | 0.70 / 0.21 | 0.38 / 0.19 | 0.64 / 0.21 | – |
| mlp | 2 | 0.70 / 0.21 | 0.40 / 0.19 | 0.59 / 0.22 | – |

Procedural mazes, ρ / greedy on training layouts | held-out layouts:

| model | seed | straight (train) | straight (held out) | latent (train) | latent (held out) | learned (train) | learned (held out) |
|---|---|---|---|---|---|---|---|
| invariant-innov | 0 | 0.75 / 0.16 | 0.70 / 0.21 | 0.33 / 0.20 | 0.29 / 0.20 | 0.48 / 0.19 | 0.46 / 0.18 |
| invariant-innov | 1 | 0.75 / 0.16 | 0.70 / 0.21 | 0.31 / 0.18 | 0.26 / 0.19 | 0.57 / 0.19 | 0.47 / 0.17 |
| invariant-innov | 2 | 0.75 / 0.16 | 0.70 / 0.21 | 0.36 / 0.19 | 0.26 / 0.20 | 0.52 / 0.18 | 0.54 / 0.20 |
| mlp | 0 | 0.75 / 0.16 | 0.70 / 0.21 | 0.78 / 0.36 | 0.72 / 0.41 | 0.78 / 0.34 | 0.72 / 0.39 |
| mlp | 1 | 0.75 / 0.16 | 0.70 / 0.21 | 0.42 / 0.18 | 0.38 / 0.19 | 0.69 / 0.19 | 0.64 / 0.21 |
| mlp | 2 | 0.75 / 0.16 | 0.70 / 0.21 | 0.45 / 0.19 | 0.40 / 0.19 | 0.64 / 0.19 | 0.59 / 0.22 |

`cost_maps.png`.

**Conclusion:** the heads don't learn layout-dependent routes (held-out ρ 0.46–0.72, greedy 17–39%; straight line ρ 0.70): their encoders mostly don't represent the walls (`experiments/2026-11-23-layout-probe-2`). The best head belongs to the one encoder that does (P0 s0).
