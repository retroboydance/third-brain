# Masked-patch JEPA, step 1:, SIGReg pooled, mask ratio (0.25, 0.6), scale 1.0

**Hypothesis (§13):** predicting hidden patch latents forces the patch latents to carry the maze (walls), on mazes never seen in training, while keeping the agent.

Held-out mazes (maze_seed = 1). Probes fit on training mazes. Inpainting: walls read (with the wall probe) from the *predicted* latents of hidden patches; `copy` = nearest visible patch's label; `ceiling` = the probe on the true latents of the same patches.

| metric | random init (step 0) | trained |
|---|---|---|
| wall_acc | 0.954 | 0.759 |
| wall_majority | 0.758 | 0.758 |
| wall_acc_pixels | 0.960 | 0.960 |
| agent_acc | 0.926 | 0.021 |
| agent_chance | 0.016 | 0.016 |
| z_std_per_position | 0.062 | 0.739 |
| z_std_pooled | 0.079 | 0.994 |
| inpaint_wall_acc_r0.25 | 0.219 | 0.781 |
| inpaint_copy_baseline_r0.25 | 0.705 | 0.705 |
| inpaint_majority_r0.25 | 0.781 | 0.781 |
| inpaint_ceiling_r0.25 | 0.957 | 0.781 |
| inpaint_mse_r0.25 | 1.909 | 0.070 |
| sigma2_mean_r0.25 | 1.000 | 0.070 |
| sigma2_wall_r0.25 | 1.000 | 0.066 |
| sigma2_empty_r0.25 | 1.000 | 0.071 |
| sigma_err_spearman_r0.25 | -0.052 | 0.902 |
| inpaint_wall_acc_r0.5 | 0.244 | 0.757 |
| inpaint_copy_baseline_r0.5 | 0.673 | 0.673 |
| inpaint_majority_r0.5 | 0.756 | 0.756 |
| inpaint_ceiling_r0.5 | 0.952 | 0.757 |
| inpaint_mse_r0.5 | 2.126 | 0.190 |
| sigma2_mean_r0.5 | 1.000 | 0.191 |
| sigma2_wall_r0.5 | 1.000 | 0.195 |
| sigma2_empty_r0.5 | 1.000 | 0.189 |
| sigma_err_spearman_r0.5 | -0.005 | 0.967 |
| inpaint_wall_acc_r0.75 | 0.250 | 0.751 |
| inpaint_copy_baseline_r0.75 | 0.638 | 0.638 |
| inpaint_majority_r0.75 | 0.750 | 0.750 |
| inpaint_ceiling_r0.75 | 0.952 | 0.751 |
| inpaint_mse_r0.75 | 2.462 | 0.356 |
| sigma2_mean_r0.75 | 1.000 | 0.354 |
| sigma2_wall_r0.75 | 1.000 | 0.363 |
| sigma2_empty_r0.75 | 1.000 | 0.351 |
| sigma_err_spearman_r0.75 | -0.011 | 0.915 |

Plots: `curves.png`, `inpainting.png`.

**Conclusion:** walls dropped (0.759 = majority) and the agent too (0.02); own-pixel R² 0.06; same scrambled-agent latents as per-position (77% of variance). Not supported.
