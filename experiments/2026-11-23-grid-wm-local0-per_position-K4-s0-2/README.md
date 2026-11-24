# Grid world model (§13 step 2): encoder radius 0, SIGReg per_position, K = 4

**Hypothesis:** with walls kept in the local patch latents, imagined rollouts respect the walls of held-out mazes (few wall crossings, far below a wall-blind replay of the same actions).

Held-out mazes; imagination open loop from frame 0 with the true actions; grids decoded by nearest training-maze patch; agent = agent-coloured centroid.

| metric | value |
|---|---|
| err_k1 | 0.0457 |
| err_copy_k1 | 0.0941 |
| pos_err_imagined_k1 | 0.0172 |
| agent_lost_k1 | 0.0000 |
| err_k2 | 0.0512 |
| err_copy_k2 | 0.1596 |
| pos_err_imagined_k2 | 0.0193 |
| agent_lost_k2 | 0.0000 |
| err_k4 | 0.0754 |
| err_copy_k4 | 0.2942 |
| pos_err_imagined_k4 | 0.0232 |
| agent_lost_k4 | 0.0156 |
| err_k8 | 0.1226 |
| err_copy_k8 | 0.3701 |
| pos_err_imagined_k8 | 0.0307 |
| agent_lost_k8 | 0.0312 |
| err_k16 | 0.2301 |
| err_copy_k16 | 0.4738 |
| pos_err_imagined_k16 | 0.0553 |
| agent_lost_k16 | 0.0000 |
| err_k32 | 0.4005 |
| err_copy_k32 | 0.5133 |
| pos_err_imagined_k32 | 0.0904 |
| agent_lost_k32 | 0.0000 |
| pos_err_decoded_real | 0.0145 |
| agent_lost_real | 0.0090 |
| cross_rate_imagined | 0.0015 |
| cross_rate_wall_blind | 0.0103 |
| cross_rate_true | 0.0000 |
| walls_right_real | 0.9671 |
| walls_right_imagined_k32 | 0.9546 |
| wall_majority | 0.7573 |

`imagination.gif`, `eval.png`.

**Conclusion:** imagination respects the walls of held-out mazes. 32-step open-loop imagination crosses a wall in 0.15% of steps (2/64 episodes) vs 1.03% (9/64) for a wall-blind replay of the same actions; real paths 0. Imagined agent position error 0.017 / 0.031 / 0.056 / 0.090 at k = 1 / 8 / 16 / 32 (decoder floor 0.014) vs "nothing moves" 0.029 / 0.119 / 0.168 / 0.220. Agent lost in ≤ 3% of imagined frames; walls still right in the imagined grid after 32 steps (0.955 vs 0.967 for real latents). Caveat: 64 episodes and a low base rate of wall contacts (9 wall-blind episodes cross), so the crossing comparison is indicative; `eval.json` has the full re-evaluation.
