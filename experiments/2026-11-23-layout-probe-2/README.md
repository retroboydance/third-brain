# Layout probe: is the maze in the latent?

Ridge probe from z to the 40 wall bits, fitted on 300 training-bank layouts × 4 agent positions, tested on 100 held-out layouts. Majority baseline: guess each bit's more common value.

| run | SIGReg on | λ | wall-bit accuracy (held-out) | majority baseline | agent position R² (held-out, linear) |
|---|---|---|---|---|---|
| `2026-11-23-m4-variants-stage2-procedural-reflect0.1-centred-4/2026-11-23-mlp-s0` | episode_centred | 0.01 | 0.811 | 0.622 | 0.995 |
| `2026-11-23-m4-variants-stage2-procedural-reflect0.1-centred-4/2026-11-23-invariant-innov-s0` | episode_centred | 0.01 | 0.597 | 0.622 | 0.998 |
| `2026-11-23-m4-variants-stage2-procedural-reflect0.1-2/2026-11-23-none-s0` | frames | 0.01 | 0.869 | 0.622 | -0.128 |
| `2026-11-23-m4-variants-stage2-procedural-reflect0.1-3/2026-11-23-none-s0` | frames | 0.05 | 0.591 | 0.622 | 0.945 |
| `2026-11-23-m4-variants-stage2-procedural-reflect0.1-centred/2026-11-23-none-s0` | episode_centred | 0.01 | 0.598 | 0.622 | 0.999 |

**Conclusion (with `experiments/2026-11-23-layout-probe`, the other four runs).** Wall-bit accuracy on held-out layouts, against 0.622 for guessing each bit's majority:

| encoder | wall bits | agent position R² | its distance head, held-out ρ / greedy |
|---|---|---|---|
| SIGReg on frames, λ 0.01 (agent dropped) | **0.869** | −0.13 | — |
| SIGReg on frames, λ 0.05 (memoryless) | 0.591 | 0.945 | — |
| episode-centred, memoryless | 0.598 | 0.999 | — |
| episode-centred, P0 seed 0 | **0.811** | 0.995 | **0.72 / 0.39** |
| episode-centred, P0 seeds 1, 2 | 0.598, 0.596 | 0.998–0.999 | 0.64 / 0.21, 0.59 / 0.22 |
| episode-centred, P3 + innovation seeds 0–2 | 0.594–0.599 | 0.998 | 0.46–0.54 / 0.17–0.20 |

**Every encoder keeps either the agent or the layout, not both — except P0 seed 0.** Five of the six centred world models carry no linearly decodable layout (below the majority baseline), and the one that does has the best distance head by a margin. That is why the heads failed: they score latents in which the walls are mostly absent, so they can't know where the routes go. Fix under test: `sigreg_on = centred_and_means`, SIGReg on the centred latents plus SIGReg on the episode means, so both the agent (within-episode spread) and the layout (between-episode spread) must be represented.
