# Masked-patch JEPA, step 1:, SIGReg per_position, mask ratio (0.25, 0.6), scale 1.0

**Hypothesis (§13):** predicting hidden patch latents forces the patch latents to carry the maze (walls), on mazes never seen in training, while keeping the agent.

Held-out mazes (maze_seed = 1). Probes fit on training mazes. Inpainting: walls read (with the wall probe) from the *predicted* latents of hidden patches; `copy` = nearest visible patch's label; `ceiling` = the probe on the true latents of the same patches.

| metric | random init (step 0) | trained |
|---|---|---|
| wall_acc | 0.909 | 0.758 |
| wall_majority | 0.758 | 0.758 |
| wall_acc_pixels | 0.960 | 0.960 |
| agent_acc | 0.848 | 0.715 |
| agent_chance | 0.016 | 0.016 |
| z_std_per_position | 0.228 | 0.633 |
| z_std_pooled | 0.357 | 0.671 |
| inpaint_wall_acc_r0.25 | 0.219 | 0.781 |
| inpaint_copy_baseline_r0.25 | 0.705 | 0.705 |
| inpaint_majority_r0.25 | 0.781 | 0.781 |
| inpaint_ceiling_r0.25 | 0.915 | 0.781 |
| inpaint_mse_r0.25 | 1.862 | 0.381 |
| sigma2_mean_r0.25 | 1.000 | 0.377 |
| sigma2_wall_r0.25 | 1.000 | 0.473 |
| sigma2_empty_r0.25 | 1.000 | 0.350 |
| sigma_err_spearman_r0.25 | -0.035 | 0.730 |
| inpaint_wall_acc_r0.5 | 0.244 | 0.756 |
| inpaint_copy_baseline_r0.5 | 0.673 | 0.673 |
| inpaint_majority_r0.5 | 0.756 | 0.756 |
| inpaint_ceiling_r0.5 | 0.908 | 0.756 |
| inpaint_mse_r0.5 | 2.090 | 0.429 |
| sigma2_mean_r0.5 | 1.000 | 0.426 |
| sigma2_wall_r0.5 | 1.000 | 0.504 |
| sigma2_empty_r0.5 | 1.000 | 0.401 |
| sigma_err_spearman_r0.5 | -0.017 | 0.677 |
| inpaint_wall_acc_r0.75 | 0.317 | 0.750 |
| inpaint_copy_baseline_r0.75 | 0.638 | 0.638 |
| inpaint_majority_r0.75 | 0.750 | 0.750 |
| inpaint_ceiling_r0.75 | 0.906 | 0.750 |
| inpaint_mse_r0.75 | 2.421 | 0.457 |
| sigma2_mean_r0.75 | 1.000 | 0.451 |
| sigma2_wall_r0.75 | 1.000 | 0.522 |
| sigma2_empty_r0.75 | 1.000 | 0.427 |
| sigma_err_spearman_r0.75 | -0.002 | 0.642 |

Plots: `curves.png`, `inpainting.png`.

**Conclusion:** walls kept: 1-NN readout from true latents 0.989 (global run 0.777); σ² higher at walls (0.47 vs 0.35). The shared linear probe (0.758) can't see it: per-position SIGReg scatters each position's few configurations. Predicted latents carry only the position prior (AUC 0.88 = prior 0.88 at every hidden fraction; `scripts/patch_pred_probe.py`). Keep: supported; infer: not.
