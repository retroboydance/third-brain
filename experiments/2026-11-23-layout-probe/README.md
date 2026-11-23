# Layout probe: is the maze in the latent?

Ridge probe from z to the 40 wall bits, fitted on 300 training-bank layouts × 4 agent positions, tested on 100 held-out layouts. Majority baseline: guess each bit's more common value.

| run | SIGReg on | λ | wall-bit accuracy (held-out) | majority baseline | agent position R² (held-out, linear) |
|---|---|---|---|---|---|
| `2026-11-23-m4-variants-stage2-procedural-reflect0.1-centred-4/2026-11-23-mlp-s1` | episode_centred | 0.01 | 0.598 | 0.622 | 0.999 |
| `2026-11-23-m4-variants-stage2-procedural-reflect0.1-centred-4/2026-11-23-mlp-s2` | episode_centred | 0.01 | 0.596 | 0.622 | 0.998 |
| `2026-11-23-m4-variants-stage2-procedural-reflect0.1-centred-4/2026-11-23-invariant-innov-s1` | episode_centred | 0.01 | 0.599 | 0.622 | 0.998 |
| `2026-11-23-m4-variants-stage2-procedural-reflect0.1-centred-4/2026-11-23-invariant-innov-s2` | episode_centred | 0.01 | 0.594 | 0.622 | 0.998 |

**Conclusion:** see `experiments/2026-11-23-layout-probe-2`.
