# Ghosting: does imagination respect walls?

Episodes that keep pushing into walls (reflect_prob 0; agent pinned in 9% of steps), 4 filtered frames, then 32 imagined steps; decoded positions (linear probe) vs true. Ghost rate = decoded position in a different corridor than the true one. 256 episodes per model.

| world models | model | seeds | ghost @ 4 | ghost @ 8 | ghost @ 16 | ghost @ 32 | floor (real latents) | pos. error @ 32 (px) |
|---|---|---|---|---|---|---|---|---|
| 2026-11-22-m4-variants-stage2-serpentine-reflect0.1 | invariant-innov | 3 | 0.027 | 0.052 | 0.117 | 0.305 | 0.005 | 9.7 |
| 2026-11-22-m4-variants-stage2-serpentine-reflect0.1 | mlp | 3 | 0.029 | 0.069 | 0.137 | 0.306 | 0.001 | 10.3 |
| 2026-11-22-m4-variants-stage2-serpentine | invariant-innov | 5 | 0.122 | 0.231 | 0.413 | 0.530 | 0.001 | 23.9 |
| 2026-11-22-m4-variants-stage2-serpentine | mlp | 5 | 0.131 | 0.223 | 0.399 | 0.561 | 0.001 | 32.4 |

**Conclusion:** training with collisions (`reflect_prob = 0.1`: 4.5% of training steps blocked by a wall, vs 0.1%) cuts ghosting ≈ 3–4× at short horizons: wrong corridor after 8 steps 5–7% (was 22–23%), 16 steps 12–14% (was 40–41%), 32 steps 31% (was 53–56%); position error at 32 steps 10 px (was 24–32). Same for P0 and P3 + innovation. Eval-set metrics (default policy, `experiments/2026-11-22-m4-variants-stage2-serpentine-reflect0.1`): 1-step error ÷ copy rises (0.033 → 0.050) — the eval set has almost no collisions, so the model now spends capacity on them — while 64-step error falls (P0 1.65 → 1.24, P3 + innovation 0.95 → 0.78). Distance heads on the new encoders: ρ = 0.997, greedy 88–96% (`experiments/2026-11-22-distance-heads-stage2-serpentine-2`).

