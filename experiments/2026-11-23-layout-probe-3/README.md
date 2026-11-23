# Layout probe: is the maze in the latent?

Ridge probe from z to the 40 wall bits, fitted on 300 training-bank layouts × 4 agent positions, tested on 100 held-out layouts. Majority baseline: guess each bit's more common value.

| run | SIGReg on | λ | wall-bit accuracy (held-out) | majority baseline | agent position R² (held-out, linear) |
|---|---|---|---|---|---|
| `2026-11-23-m4-variants-stage2-procedural-reflect0.1-centred-means/2026-11-23-none-s0` | centred_and_means | 0.01 | 0.590 | 0.622 | 0.989 |
| `2026-11-23-m4-variants-stage2-procedural-reflect0.1-centred-means-2/2026-11-23-none-s0` | centred_and_means | 0.01 | 0.588 | 0.622 | 0.995 |
| `2026-11-23-m4-variants-stage2-procedural-reflect0.1-centred-means-3/2026-11-23-none-s0` | centred_and_means | 0.05 | 0.589 | 0.622 | 0.834 |
| `2026-11-23-m4-variants-stage2-procedural-reflect0.1-centred-means-4/2026-11-23-none-s0` | centred_and_means | 0.05 | 0.587 | 0.622 | 0.919 |

**Conclusion:** `centred_and_means` does **not** bring the layout back: wall bits 0.587–0.590 for all four settings (λ 0.01 / 0.05 × means weight 1 / 0.3), below the 0.622 majority baseline, while the agent stays (R² 0.83–0.995). Why, in hindsight: SIGReg asks for spread, not for particular content. The episode means can be spread by the agent's *average position* in each episode, which differs between episodes as much as the layout does. So no SIGReg variant can force the layout in; only an objective that needs it can (prediction rarely does: walls matter only at collisions, 4.5% of steps).
