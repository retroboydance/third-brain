# Stage 2 episodes and data coverage

Hypothesis (environment-spec.md): temporally correlated (OU) actions cover the arena better than i.i.d.

| policy | arena per episode | frames at edge | KL(visits ‖ uniform) |
|---|---|---|---|
| OU, reflecting (default) | 18% | 11% | 0.244 |
| OU, no reflection | 13% | 43% | 0.293 |
| i.i.d. uniform | 9% | 15% | 0.231 |

**Conclusion:** plain OU explores more per episode but pins the agent to the edges; reflecting OU keeps the exploration and removes the edge bias.
