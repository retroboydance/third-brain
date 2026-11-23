# Ghosting: does imagination respect walls?

Episodes that keep pushing into walls (reflect_prob 0; agent pinned in 9% of steps), 4 filtered frames, then 32 imagined steps; decoded positions (linear probe) vs true. Ghost rate = decoded position in a different corridor than the true one. 256 episodes per model.

| world models | model | seeds | ghost @ 4 | ghost @ 8 | ghost @ 16 | ghost @ 32 | floor (real latents) | pos. error @ 32 (px) |
|---|---|---|---|---|---|---|---|---|
| 2026-11-22-m4-variants-stage2-serpentine-reflect0.1-2 | invariant-innov | 2 | 0.031 | 0.055 | 0.109 | 0.271 | 0.000 | 9.1 |
| 2026-11-22-m4-variants-stage2-serpentine-reflect0.1-2 | mlp | 2 | 0.029 | 0.049 | 0.146 | 0.324 | 0.016 | 10.8 |

**Conclusion:** seeds 3–4 of the collision-data comparison; see `experiments/2026-11-23-maze-collision-5seeds`.
