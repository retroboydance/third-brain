# Ghosting: does imagination respect walls?

Episodes that keep pushing into walls (reflect_prob 0; agent pinned in 9% of steps), 4 filtered frames, then 32 imagined steps; decoded positions (linear probe) vs true. Ghost rate = decoded position in a different corridor than the true one. 256 episodes per model.

| world models | model | seeds | ghost @ 4 | ghost @ 8 | ghost @ 16 | ghost @ 32 | floor (real latents) | pos. error @ 32 (px) |
|---|---|---|---|---|---|---|---|---|
| 2026-11-22-m4-variants-stage2-serpentine | invariant-innov | 5 | 0.122 | 0.231 | 0.413 | 0.530 | 0.001 | 23.9 |
| 2026-11-22-m4-variants-stage2-serpentine | mlp | 5 | 0.131 | 0.223 | 0.399 | 0.561 | 0.001 | 32.4 |
| 2026-11-22-m4-variants-stage2-serpentine | none | 5 | 0.124 | 0.214 | 0.394 | 0.589 | 0.001 | 36.9 |

**Conclusion (maze models trained with the default wall-reflecting data policy):** imagination walks through walls. When the agent keeps pushing into walls, the imagined position is in the wrong corridor after 4 steps in ≈ 12% of rollouts, 8 steps ≈ 22%, 16 steps ≈ 40%, 32 steps ≈ 55%, for all three models alike (decoding real latents gives 0.1%). P3 + innovation's smaller position error (24 vs 32 px at 32 steps) doesn't mean fewer wall crossings.

**Why (hypothesis):** the data policy reflects every push into a wall (to avoid pinning, environment-spec.md), so training almost never shows "push into a wall → don't move". Next: retrain with `reflect_prob = 0.5` and measure again.

