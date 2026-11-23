# Avenue A: learned step-counting distance (theory-notes §11)

Frozen encoders from `experiments/2026-11-23-m4-variants-stage2-gate_key-reflect0.1`; head: MLP 256×2 → 64, ℓ2. 3000 steps, 32 × 32 transitions and 2048 random pairs per step, dual ascent μ₀ = 10.0, η = 100.0, tolerance 0.001; asymmetric (quasimetric, §12), cap 150.0.

**Hypothesis:** the learned d tracks the true step count, detours included (ρ near 1, greedy descent from the other room near 100%), where the straight-line and latent costs don't.

Evaluation: 24 goals in the right room, starts in the left, 40 starts each; truth = BFS steps on a lattice of agent positions.

| model | seed | straight line ρ / greedy | latent ρ / greedy | learned ρ / greedy | learned rel. error |
|---|---|---|---|---|---|
| invariant-innov | 0 | nan / 0.06 | nan / 0.01 | nan / 0.88 | – |
| invariant-innov | 1 | nan / 0.06 | nan / 0.01 | nan / 0.81 | – |
| invariant-innov | 2 | nan / 0.06 | nan / 0.01 | nan / 0.83 | – |
| mlp | 0 | nan / 0.06 | nan / 0.01 | nan / 0.82 | – |
| mlp | 1 | nan / 0.06 | nan / 0.01 | nan / 0.76 | – |
| mlp | 2 | nan / 0.06 | nan / 0.01 | nan / 0.85 | – |

Greedy descent by direction, right → left (needs key and door; the one-way gate is a false shortcut) / left → right (the gate is a real shortcut):

| model | seed | straight | latent | learned |
|---|---|---|---|---|
| invariant-innov | 0 | 0.00 / 0.12 | 0.00 / 0.02 | 0.94 / 0.81 |
| invariant-innov | 1 | 0.00 / 0.12 | 0.00 / 0.02 | 0.99 / 0.64 |
| invariant-innov | 2 | 0.00 / 0.12 | 0.00 / 0.02 | 1.00 / 0.66 |
| mlp | 0 | 0.00 / 0.12 | 0.00 / 0.02 | 0.98 / 0.66 |
| mlp | 1 | 0.00 / 0.12 | 0.00 / 0.02 | 1.00 / 0.53 |
| mlp | 2 | 0.00 / 0.12 | 0.00 / 0.02 | 0.99 / 0.71 |

`cost_maps.png`.

**Conclusion:** Superseded by the re-evaluation `…-reflect0.1-asym-2`: see the planning README.
