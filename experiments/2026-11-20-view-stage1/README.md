# Stage 1 episodes and data coverage

Hypothesis (environment-spec.md): temporally correlated (OU) actions cover the arena better than i.i.d.

| policy | arena per episode | frames at edge | KL(visits ‖ uniform) |
|---|---|---|---|
| OU, reflecting (default) | 29% | 8% | 0.041 |
| OU, no reflection | 21% | 48% | 0.183 |
| i.i.d. uniform | 14% | 11% | 0.034 |

**Conclusion:** plain OU explores more per episode but pins the agent to the edges; reflecting OU keeps the exploration and removes the edge bias.
