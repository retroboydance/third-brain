# Grid world model (§13 step 2): encoder radius 0, SIGReg per_position, K = 4

**Hypothesis:** with walls kept in the local patch latents, imagined rollouts respect the walls of held-out mazes (few wall crossings, far below a wall-blind replay of the same actions).

Held-out mazes; imagination open loop from frame 0 with the true actions; grids decoded by nearest training-maze patch; agent = agent-coloured centroid.

| metric | value |
|---|---|
| err_k1 | 0.0395 |
| err_copy_k1 | 0.0938 |
| pos_err_imagined_k1 | 0.0178 |
| agent_lost_k1 | 0.0000 |
| err_k2 | 0.0533 |
| err_copy_k2 | 0.1679 |
| pos_err_imagined_k2 | 0.0201 |
| agent_lost_k2 | 0.0156 |
| err_k4 | 0.0755 |
| err_copy_k4 | 0.2910 |
| pos_err_imagined_k4 | 0.0246 |
| agent_lost_k4 | 0.0000 |
| err_k8 | 0.1201 |
| err_copy_k8 | 0.3579 |
| pos_err_imagined_k8 | 0.0361 |
| agent_lost_k8 | 0.0000 |
| err_k16 | 0.2093 |
| err_copy_k16 | 0.4501 |
| pos_err_imagined_k16 | 0.0509 |
| agent_lost_k16 | 0.0000 |
| err_k32 | 0.3654 |
| err_copy_k32 | 0.4870 |
| pos_err_imagined_k32 | 0.0797 |
| agent_lost_k32 | 0.0156 |
| collapse_distance_k1 | 0.6832 |
| collapse_spread_k1 | 0.4595 |
| collapse_rank_k1 | 1.0333 |
| collapse_motion_norm_k1 | 0.7010 |
| patch_norm_ratio_k1 | 0.9751 |
| collapse_distance_k2 | 0.7557 |
| collapse_spread_k2 | 0.5458 |
| collapse_rank_k2 | 1.0510 |
| collapse_motion_norm_k2 | 0.7612 |
| patch_norm_ratio_k2 | 0.9630 |
| collapse_distance_k4 | 0.8001 |
| collapse_spread_k4 | 0.6385 |
| collapse_rank_k4 | 0.9637 |
| collapse_motion_norm_k4 | 0.8097 |
| patch_norm_ratio_k4 | 0.9537 |
| collapse_distance_k8 | 0.8851 |
| collapse_spread_k8 | 0.7709 |
| collapse_rank_k8 | 0.9860 |
| collapse_motion_norm_k8 | 0.9088 |
| patch_norm_ratio_k8 | 0.9577 |
| collapse_distance_k16 | 0.8983 |
| collapse_spread_k16 | 0.8129 |
| collapse_rank_k16 | 0.9758 |
| collapse_motion_norm_k16 | 0.9126 |
| patch_norm_ratio_k16 | 0.9622 |
| collapse_distance_k32 | 0.9595 |
| collapse_spread_k32 | 0.9636 |
| collapse_rank_k32 | 0.9850 |
| collapse_motion_norm_k32 | 1.0287 |
| patch_norm_ratio_k32 | 0.9977 |
| pos_err_decoded_real | 0.0139 |
| agent_lost_real | 0.0033 |
| cross_rate_imagined | 0.0005 |
| cross_rate_wall_blind | 0.0103 |
| cross_rate_true | 0.0000 |
| episodes_crossing_imagined | 0.0156 |
| episodes_crossing_wall_blind | 0.1406 |
| displacement_k1 | 0.0285 |
| displacement_k2 | 0.0496 |
| displacement_k4 | 0.0850 |
| displacement_k8 | 0.1193 |
| displacement_k16 | 0.1682 |
| displacement_k32 | 0.2203 |
| walls_right_real | 0.9654 |
| walls_right_imagined_k32 | 0.9417 |
| wall_majority | 0.7573 |

`imagination.gif`, `eval.png`.

**Conclusion (grid-P3 vs grid-P0, seed 0, same held-out episodes):** essentially tied, small edges to P3 on long rollouts. Latent error at k = 32: 0.365 vs 0.400; agent position error at k = 32: 0.080 vs 0.090 (k = 8: 0.036 vs 0.031); contraction of the imagined motion at k = 16: 0.91 vs 0.89, spread 0.81 vs 0.77; 1-step motion 0.70 vs 0.67 (the averaging at the source remains: β ≈ ½ blends old and new latents); episodes crossing a wall in 32 steps 1/64 vs 2/64 (wall-blind 9/64); walls right after 32 steps 0.942 vs 0.956. P3 learned faster (agent kept at k = 8 in 81% vs 6% of episodes at step 5,000) but P0 caught up by 15,000. One seed: not a demonstrated improvement; seeds 1–2 queued.
