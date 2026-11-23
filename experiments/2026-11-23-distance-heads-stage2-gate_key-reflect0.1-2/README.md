# Avenue A: learned step-counting distance (theory-notes §11)

Frozen encoders from `experiments/2026-11-23-m4-variants-stage2-gate_key-reflect0.1`; head: MLP 256×2 → 64, ℓ2. 3000 steps, 32 × 32 transitions and 2048 random pairs per step, dual ascent μ₀ = 10.0, η = 100.0, tolerance 0.001; symmetric, cap off.

**Hypothesis:** the learned d tracks the true step count, detours included (ρ near 1, greedy descent from the other room near 100%), where the straight-line and latent costs don't.

Evaluation: 24 goals in the right room, starts in the left, 40 starts each; truth = BFS steps on a lattice of agent positions.

| model | seed | straight line ρ / greedy | latent ρ / greedy | learned ρ / greedy | learned rel. error |
|---|---|---|---|---|---|
| invariant-innov | 0 | 0.11 / 0.04 | -0.07 / 0.01 | 0.98 / 0.85 | – |
| invariant-innov | 1 | 0.11 / 0.04 | 0.11 / 0.01 | 0.98 / 0.81 | – |
| invariant-innov | 2 | 0.11 / 0.04 | -0.04 / 0.01 | 0.98 / 0.85 | – |
| mlp | 0 | 0.11 / 0.04 | -0.08 / 0.01 | 0.98 / 0.82 | – |
| mlp | 1 | 0.11 / 0.04 | 0.13 / 0.01 | 0.98 / 0.83 | – |
| mlp | 2 | 0.11 / 0.04 | -0.07 / 0.01 | 0.98 / 0.85 | – |

Greedy descent by direction, right → left (needs key and door; the one-way gate is a false shortcut) / left → right (the gate is a real shortcut):

| model | seed | straight | latent | learned |
|---|---|---|---|---|
| invariant-innov | 0 | 0.00 / 0.07 | 0.00 / 0.02 | 0.70 / 1.00 |
| invariant-innov | 1 | 0.00 / 0.07 | 0.00 / 0.02 | 0.71 / 0.92 |
| invariant-innov | 2 | 0.00 / 0.07 | 0.00 / 0.02 | 0.70 / 1.00 |
| mlp | 0 | 0.00 / 0.07 | 0.00 / 0.02 | 0.64 / 1.00 |
| mlp | 1 | 0.00 / 0.07 | 0.00 / 0.02 | 0.67 / 1.00 |
| mlp | 2 | 0.00 / 0.07 | 0.00 / 0.02 | 0.70 / 1.00 |

`cost_maps.png`.

**Conclusion:** Symmetric heads, greedy right → left 0.69 / left → right 0.98 (see `experiments/2026-11-23-m4-planning-stage2-gate_key`).
