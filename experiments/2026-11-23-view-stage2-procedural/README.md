# Stage 2 episodes and data coverage

Hypothesis (environment-spec.md): temporally correlated (OU) actions cover the arena better than i.i.d.

| policy | arena per episode | frames at edge | KL(visits ‖ uniform) |
|---|---|---|---|
| OU, reflecting (default) | 17% | 12% | 0.023 |
| OU, no reflection | 13% | 37% | 0.080 |
| i.i.d. uniform | 10% | 17% | 0.052 |

**Conclusion:** plain OU explores more per episode but pins the agent to the edges; reflecting OU keeps the exploration and removes the edge bias.
