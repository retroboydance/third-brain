# Avenue A: learned step-counting distance (theory-notes §11)

Frozen encoders from `experiments/2026-11-23-m4-variants-stage2-gate_key-reflect0.1`; head: MLP 256×2 → 64, ℓ2. 3000 steps, 32 × 32 transitions and 2048 random pairs per step, dual ascent μ₀ = 10.0, η = 100.0, tolerance 0.001; symmetric, cap off.

**Hypothesis:** the learned d tracks the true step count, detours included (ρ near 1, greedy descent from the other room near 100%), where the straight-line and latent costs don't.

Evaluation: 24 goals in the right room, starts in the left, 40 starts each; truth = BFS steps on a lattice of agent positions.

| model | seed | straight line ρ / greedy | latent ρ / greedy | learned ρ / greedy | learned rel. error |
|---|---|---|---|---|---|
| invariant-innov | 0 | nan / 0.06 | nan / 0.01 | nan / 0.76 | – |
| invariant-innov | 1 | nan / 0.06 | nan / 0.01 | nan / 0.73 | – |
| invariant-innov | 2 | nan / 0.06 | nan / 0.01 | nan / 0.77 | – |
| mlp | 0 | nan / 0.06 | nan / 0.01 | nan / 0.74 | – |
| mlp | 1 | nan / 0.06 | nan / 0.01 | nan / 0.75 | – |
| mlp | 2 | nan / 0.06 | nan / 0.01 | nan / 0.77 | – |

Greedy descent by direction, right → left (needs key and door; the one-way gate is a false shortcut) / left → right (the gate is a real shortcut):

| model | seed | straight | latent | learned |
|---|---|---|---|---|
| invariant-innov | 0 | 0.00 / 0.12 | 0.00 / 0.02 | 0.70 / 0.83 |
| invariant-innov | 1 | 0.00 / 0.12 | 0.00 / 0.02 | 0.71 / 0.75 |
| invariant-innov | 2 | 0.00 / 0.12 | 0.00 / 0.02 | 0.70 / 0.83 |
| mlp | 0 | 0.00 / 0.12 | 0.00 / 0.02 | 0.64 / 0.83 |
| mlp | 1 | 0.00 / 0.12 | 0.00 / 0.02 | 0.67 / 0.83 |
| mlp | 2 | 0.00 / 0.12 | 0.00 / 0.02 | 0.70 / 0.83 |

`cost_maps.png`.

**Conclusion:** Superseded by the re-evaluation `…-reflect0.1-2` (goals on the key excluded): see the planning README.
