# M4 B3: planning with belief-state models (H3)

Models from `experiments/2026-11-21-m4-variants-stage2`: memoryless × 5 seeds, P0 mlp × 5 seeds, P3 + innovation × 5 seeds. CEM: 256 samples, 32 elites, 5 iterations; 128 episodes (seed 1), T = 80, goals: auto (auto = other room on stage 2), identical across models, H and k.

**Hypothesis (H3):** the model whose imagination stays on the N(0, I) manifold (P3 + innovation) plans better at long horizons and with open-loop execution (k > 1), where drift isn't corrected away; P0's better 16–32-step accuracy (H1) predicts the opposite.

## Success rate

| mode | k | H | memoryless | P0 mlp | P3 + innovation | true (oracle) |
|---|---|---|---|---|---|---|
| latent | 1 | 8 | 0.09 ± 0.02 | 0.10 ± 0.05 | 0.10 ± 0.03 | 0.74 |
| latent | 1 | 16 | 0.85 ± 0.04 | 0.90 ± 0.03 | 0.81 ± 0.08 | 0.84 |
| latent | 1 | 32 | 0.70 ± 0.06 | 0.68 ± 0.03 | 0.81 ± 0.07 | 0.88 |
| latent | 1 | 48 | 0.33 ± 0.10 | 0.30 ± 0.06 | 0.44 ± 0.08 | 0.88 |
| latent | 8 | 8 | 0.06 ± 0.01 | 0.06 ± 0.03 | 0.07 ± 0.02 | 0.71 |
| latent | 8 | 16 | 0.79 ± 0.05 | 0.82 ± 0.08 | 0.70 ± 0.08 | 0.81 |
| latent | 8 | 32 | 0.90 ± 0.05 | 0.91 ± 0.02 | 0.88 ± 0.04 | 0.87 |
| latent | 8 | 48 | 0.42 ± 0.04 | 0.53 ± 0.12 | 0.50 ± 0.09 | 0.88 |
| probe | 1 | 8 | 0.62 ± 0.01 | 0.59 ± 0.04 | 0.66 ± 0.04 | 0.74 |
| probe | 1 | 16 | 0.67 ± 0.04 | 0.61 ± 0.03 | 0.66 ± 0.03 | 0.84 |
| probe | 1 | 32 | 0.76 ± 0.04 | 0.72 ± 0.04 | 0.74 ± 0.07 | 0.88 |
| probe | 1 | 48 | 0.83 ± 0.06 | 0.85 ± 0.08 | 0.79 ± 0.05 | 0.88 |
| probe | 8 | 8 | 0.61 ± 0.02 | 0.60 ± 0.02 | 0.61 ± 0.03 | 0.71 |
| probe | 8 | 16 | 0.66 ± 0.02 | 0.62 ± 0.03 | 0.62 ± 0.03 | 0.81 |
| probe | 8 | 32 | 0.77 ± 0.02 | 0.73 ± 0.01 | 0.71 ± 0.04 | 0.87 |
| probe | 8 | 48 | 0.85 ± 0.03 | 0.86 ± 0.03 | 0.79 ± 0.03 | 0.88 |
| distance | 1 | 8 | 0.99 ± 0.02 | 0.99 ± 0.02 | 1.00 ± 0.00 | 0.74 |
| distance | 1 | 16 | 0.95 ± 0.02 | 0.97 ± 0.01 | 0.97 ± 0.01 | 0.84 |
| distance | 1 | 32 | 0.93 ± 0.02 | 0.94 ± 0.01 | 0.95 ± 0.03 | 0.88 |
| distance | 1 | 48 | 0.93 ± 0.02 | 0.93 ± 0.02 | 0.95 ± 0.03 | 0.88 |
| distance | 8 | 8 | 0.98 ± 0.01 | 0.98 ± 0.02 | 0.99 ± 0.01 | 0.71 |
| distance | 8 | 16 | 0.95 ± 0.03 | 0.93 ± 0.02 | 0.94 ± 0.02 | 0.81 |
| distance | 8 | 32 | 0.96 ± 0.01 | 0.96 ± 0.02 | 0.95 ± 0.01 | 0.87 |
| distance | 8 | 48 | 0.91 ± 0.03 | 0.94 ± 0.02 | 0.93 ± 0.02 | 0.88 |

## Mean final distance to goal (lower is better)

| mode | k | H | memoryless | P0 mlp | P3 + innovation | true (oracle) |
|---|---|---|---|---|---|---|
| latent | 1 | 8 | 0.58 ± 0.02 | 0.55 ± 0.04 | 0.56 ± 0.01 | 0.08 |
| latent | 1 | 16 | 0.12 ± 0.03 | 0.07 ± 0.02 | 0.14 ± 0.05 | 0.06 |
| latent | 1 | 32 | 0.17 ± 0.02 | 0.17 ± 0.01 | 0.12 ± 0.02 | 0.06 |
| latent | 1 | 48 | 0.32 ± 0.01 | 0.30 ± 0.02 | 0.27 ± 0.03 | 0.07 |
| latent | 8 | 8 | 0.58 ± 0.01 | 0.57 ± 0.03 | 0.57 ± 0.02 | 0.09 |
| latent | 8 | 16 | 0.15 ± 0.04 | 0.11 ± 0.04 | 0.20 ± 0.05 | 0.06 |
| latent | 8 | 32 | 0.09 ± 0.01 | 0.08 ± 0.01 | 0.09 ± 0.02 | 0.08 |
| latent | 8 | 48 | 0.27 ± 0.01 | 0.22 ± 0.04 | 0.23 ± 0.03 | 0.08 |
| probe | 1 | 8 | 0.14 ± 0.01 | 0.15 ± 0.01 | 0.13 ± 0.01 | 0.08 |
| probe | 1 | 16 | 0.13 ± 0.01 | 0.16 ± 0.01 | 0.14 ± 0.01 | 0.06 |
| probe | 1 | 32 | 0.12 ± 0.01 | 0.14 ± 0.01 | 0.13 ± 0.02 | 0.06 |
| probe | 1 | 48 | 0.12 ± 0.01 | 0.10 ± 0.02 | 0.13 ± 0.02 | 0.07 |
| probe | 8 | 8 | 0.15 ± 0.00 | 0.15 ± 0.01 | 0.16 ± 0.01 | 0.09 |
| probe | 8 | 16 | 0.13 ± 0.01 | 0.15 ± 0.01 | 0.16 ± 0.01 | 0.06 |
| probe | 8 | 32 | 0.12 ± 0.01 | 0.12 ± 0.00 | 0.14 ± 0.01 | 0.08 |
| probe | 8 | 48 | 0.12 ± 0.01 | 0.10 ± 0.01 | 0.13 ± 0.01 | 0.08 |
| distance | 1 | 8 | 0.02 ± 0.01 | 0.02 ± 0.01 | 0.02 ± 0.00 | 0.08 |
| distance | 1 | 16 | 0.06 ± 0.01 | 0.05 ± 0.01 | 0.05 ± 0.01 | 0.06 |
| distance | 1 | 32 | 0.07 ± 0.01 | 0.07 ± 0.01 | 0.07 ± 0.01 | 0.06 |
| distance | 1 | 48 | 0.08 ± 0.00 | 0.08 ± 0.01 | 0.09 ± 0.01 | 0.07 |
| distance | 8 | 8 | 0.03 ± 0.00 | 0.02 ± 0.00 | 0.04 ± 0.00 | 0.09 |
| distance | 8 | 16 | 0.05 ± 0.01 | 0.05 ± 0.01 | 0.06 ± 0.01 | 0.06 |
| distance | 8 | 32 | 0.07 ± 0.01 | 0.07 ± 0.01 | 0.08 ± 0.01 | 0.08 |
| distance | 8 | 48 | 0.09 ± 0.00 | 0.09 ± 0.01 | 0.10 ± 0.01 | 0.08 |

## Paired by seed: P3 + innovation minus P0 (final distance; negative = P3 + innovation better)

| mode | k | H | per seed | P3+innov better in |
|---|---|---|---|---|
| latent | 1 | 8 | -0.036, +0.005, +0.014, +0.013, +0.053 | 1/5 |
| latent | 1 | 16 | +0.112, +0.100, +0.060, +0.035, +0.018 | 0/5 |
| latent | 1 | 32 | -0.069, -0.062, -0.031, -0.012, -0.056 | 5/5 |
| latent | 1 | 48 | -0.049, -0.047, -0.030, -0.020, -0.027 | 5/5 |
| latent | 8 | 8 | -0.036, -0.001, +0.030, -0.013, +0.032 | 3/5 |
| latent | 8 | 16 | +0.134, +0.125, +0.082, +0.032, +0.068 | 0/5 |
| latent | 8 | 32 | +0.026, -0.005, +0.005, +0.014, +0.009 | 1/5 |
| latent | 8 | 48 | +0.055, -0.004, +0.020, -0.003, -0.017 | 3/5 |
| probe | 1 | 8 | -0.025, -0.019, -0.024, -0.031, -0.008 | 5/5 |
| probe | 1 | 16 | -0.027, -0.018, -0.026, -0.006, -0.012 | 5/5 |
| probe | 1 | 32 | -0.043, +0.023, +0.028, -0.009, -0.013 | 3/5 |
| probe | 1 | 48 | -0.021, +0.050, +0.079, -0.013, +0.027 | 2/5 |
| probe | 8 | 8 | -0.011, +0.025, +0.013, +0.015, +0.009 | 1/5 |
| probe | 8 | 16 | -0.009, +0.013, +0.011, +0.009, +0.028 | 1/5 |
| probe | 8 | 32 | +0.015, +0.032, +0.040, +0.008, +0.006 | 0/5 |
| probe | 8 | 48 | +0.022, +0.053, +0.053, +0.014, +0.037 | 0/5 |
| distance | 1 | 8 | +0.007, -0.008, +0.012, +0.005, +0.004 | 1/5 |
| distance | 1 | 16 | +0.012, -0.024, +0.012, -0.010, +0.003 | 2/5 |
| distance | 1 | 32 | +0.005, -0.000, +0.029, -0.005, +0.003 | 2/5 |
| distance | 1 | 48 | +0.007, -0.004, +0.031, -0.001, +0.017 | 2/5 |
| distance | 8 | 8 | +0.024, +0.009, +0.027, +0.018, +0.015 | 0/5 |
| distance | 8 | 16 | +0.039, -0.004, +0.019, +0.001, +0.018 | 1/5 |
| distance | 8 | 32 | +0.010, +0.002, +0.033, +0.005, +0.015 | 0/5 |
| distance | 8 | 48 | +0.024, -0.005, +0.034, -0.000, +0.015 | 2/5 |

Plots: `success.png`, `final_dist.png`.

Latent and probe rows reused from `experiments/2026-11-21-m4-planning-stage2` (`reused_from`); distance rows new, heads from `experiments/2026-11-22-distance-heads-stage2`.

**Conclusion (avenue A on stage 2, 5 seeds per model):**

| success, replan every step | H = 8 | 16 | 32 | 48 |
|---|---|---|---|---|
| true dynamics, straight-line cost (oracle) | 0.74 | 0.84 | 0.88 | 0.88 |
| latent cost (P0) | 0.10 | 0.90 | 0.68 | 0.30 |
| **learned distance cost (P0)** | **0.99** | **0.97** | **0.94** | **0.93** |

1. **The learned step-distance cost beats the true-dynamics oracle at every horizon and replanning interval** (0.91–1.00 vs 0.71–0.88), with a learned model and no ground truth. The oracle's failures were the straight-line cost's; a cost that knows the detour removes them.
2. **It removes the need for long horizons.** At H = 8 it reaches 98–100% (latent cost: 6–10%; oracle: 71–74%) and ends 0.02–0.04 from the goal. A cost that already counts steps needs only enough lookahead to take the next good step.
3. **Success falls slightly with horizon** (≈ 0.99 at H = 8 to ≈ 0.93 at H = 48): the head is applied to imagined latents, so longer rollouts feed it less accurate inputs. This is where model drift reaches the cost.
4. **The world model barely matters:** memoryless, P0 and P3 + innovation within ±0.05 per seed at every setting, mixed in sign; P3 + innovation's mean is marginally highest at H = 48 with k = 1 (0.95 vs 0.93), not significant.

**Avenue A: works.** On stage 2, planning was limited by the cost, and a cost learned self-supervised from frame order (theory-notes §11) fixes it. Open: does it scale to longer detours (mazes) and irreversible events (quasimetric)? Does joint training (§11 option b) help or fight SIGReg? Does the slight decline with H shrink with better imagination?
