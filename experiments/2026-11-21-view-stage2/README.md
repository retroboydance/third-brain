# Stage 2 episodes and data coverage

Hypothesis (environment-spec.md): temporally correlated (OU) actions cover the arena better than i.i.d.

| policy | arena per episode | frames at edge | KL(visits ‖ uniform) |
|---|---|---|---|
| OU, reflecting (default) | 25% | 8% | 0.085 |
| OU, no reflection | 18% | 45% | 0.150 |
| i.i.d. uniform | 13% | 12% | 0.060 |

**Conclusion:** plain OU explores more per episode but pins the agent to the edges; reflecting OU keeps the exploration and removes the edge bias.
