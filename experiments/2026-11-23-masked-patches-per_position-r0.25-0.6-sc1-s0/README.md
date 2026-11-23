# Masked-patch JEPA, step 1:, SIGReg per_position, mask ratio (0.25, 0.6), scale 1.0

**Hypothesis (§13):** predicting hidden patch latents forces the patch latents to carry the maze (walls), on mazes never seen in training, while keeping the agent.

Held-out mazes (maze_seed = 1). Probes fit on training mazes. Inpainting: walls read (with the wall probe) from the *predicted* latents of hidden patches; `copy` = nearest visible patch's label; `ceiling` = the probe on the true latents of the same patches.

| metric | random init (step 0) | trained |
|---|---|---|
| wall_acc | 0.954 | 0.758 |
| wall_majority | 0.758 | 0.758 |
| wall_acc_pixels | 0.960 | 0.960 |
| agent_acc | 0.926 | 0.787 |
| agent_chance | 0.016 | 0.016 |
| z_std_per_position | 0.062 | 0.906 |
| z_std_pooled | 0.079 | 0.906 |
| inpaint_wall_acc_r0.25 | 0.219 | 0.781 |
| inpaint_copy_baseline_r0.25 | 0.705 | 0.705 |
| inpaint_majority_r0.25 | 0.781 | 0.781 |
| inpaint_ceiling_r0.25 | 0.957 | 0.781 |
| inpaint_mse_r0.25 | 1.909 | 0.079 |
| sigma2_mean_r0.25 | 1.000 | 0.078 |
| sigma2_wall_r0.25 | 1.000 | 0.070 |
| sigma2_empty_r0.25 | 1.000 | 0.080 |
| sigma_err_spearman_r0.25 | -0.052 | 0.931 |
| inpaint_wall_acc_r0.5 | 0.244 | 0.756 |
| inpaint_copy_baseline_r0.5 | 0.673 | 0.673 |
| inpaint_majority_r0.5 | 0.756 | 0.756 |
| inpaint_ceiling_r0.5 | 0.952 | 0.756 |
| inpaint_mse_r0.5 | 2.126 | 0.249 |
| sigma2_mean_r0.5 | 1.000 | 0.241 |
| sigma2_wall_r0.5 | 1.000 | 0.241 |
| sigma2_empty_r0.5 | 1.000 | 0.241 |
| sigma_err_spearman_r0.5 | -0.005 | 0.943 |
| inpaint_wall_acc_r0.75 | 0.250 | 0.750 |
| inpaint_copy_baseline_r0.75 | 0.638 | 0.638 |
| inpaint_majority_r0.75 | 0.750 | 0.750 |
| inpaint_ceiling_r0.75 | 0.952 | 0.750 |
| inpaint_mse_r0.75 | 2.462 | 0.498 |
| sigma2_mean_r0.75 | 1.000 | 0.462 |
| sigma2_wall_r0.75 | 1.000 | 0.465 |
| sigma2_empty_r0.75 | 1.000 | 0.460 |
| sigma_err_spearman_r0.75 | -0.011 | 0.884 |

Plots: `curves.png`, `inpainting.png`.

**Conclusion:** walls dropped: wall probe at the majority (0.758); own-pixel R² 0.15 (random init 0.96); inpainting can't be judged. Latents are a scrambled global function of the agent's exact position (79% of variance when only the agent moves; far patches change as much as near ones); this passes SIGReg (2.5; theory-notes §13 check 5). Diagnostics in `diagnostics/` (`scripts/patch_recon_probe.py`, `scripts/patch_agent_probe.py`). Not supported.
