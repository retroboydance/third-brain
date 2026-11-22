# M4 variants: drift in imagination (H1)

**Hypothesis (H1):** an N(0, I)-preserving recurrence (P3) drifts less from N(0, I) over long open-loop imagination, and has lower long-horizon error, than an unconstrained MLP recurrence (P0). The innovation input should help P3 when latents are temporally correlated (theory-notes §5).

Caveat: P3's guarantee is for the belief b given N(0, I) inputs. In imagination its input is the predicted ẑ from a residual head, so ẑ can drift and pull b̃ with it; compare the ẑ and b̃ norm columns.

Stage 2, 0 dots, λ = 0.01, K = 4, training windows T = 16 × 32 episodes, 3000 steps, seeds [0, 1, 2, 3, 4]. Drift: 4 filtered frames, then 64 imagined steps. Real-latent SIGReg at the same N: 10.1. `drift.png`.

| model | seed | agent lin R² | 1-step ÷ copy | 16-step ÷ copy | 64-step ÷ copy | SIGReg @64 | ‖ẑ‖/√D @64 | ‖b̃‖/√D_b @64 | agent pos from b | learned β | learned ρ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| none | 0 | 1.00 | 0.032 | 0.035 | 8.009 | 116.9 | 2.60 | nan | nan | nan | nan |
| none | 1 | 1.00 | 0.033 | 0.031 | 2.960 | 49.0 | 1.77 | nan | nan | nan | nan |
| none | 2 | 1.00 | 0.033 | 0.036 | 6.518 | 110.5 | 2.63 | nan | nan | nan | nan |
| none | 3 | 1.00 | 0.033 | 0.037 | 5.049 | 94.5 | 2.39 | nan | nan | nan | nan |
| none | 4 | 1.00 | 0.033 | 0.036 | 6.507 | 92.1 | 2.45 | nan | nan | nan | nan |
| mlp | 0 | 1.00 | 0.031 | 0.023 | 2.093 | 30.5 | 1.59 | 0.54 | 0.92 | nan | nan |
| mlp | 1 | 1.00 | 0.034 | 0.023 | 1.613 | 16.7 | 1.40 | 0.48 | 0.93 | nan | nan |
| mlp | 2 | 1.00 | 0.033 | 0.023 | 1.236 | 15.2 | 1.31 | 0.44 | 0.96 | nan | nan |
| mlp | 3 | 1.00 | 0.030 | 0.020 | 1.094 | 8.1 | 1.20 | 0.42 | 0.96 | nan | nan |
| mlp | 4 | 1.00 | 0.033 | 0.023 | 1.657 | 24.7 | 1.49 | 0.49 | 0.94 | nan | nan |
| invariant-innov | 0 | 1.00 | 0.033 | 0.041 | 0.937 | 10.0 | 1.16 | 0.98 | 0.95 | 0.147 | 0.896 |
| invariant-innov | 1 | 1.00 | 0.033 | 0.041 | 1.006 | 14.9 | 1.24 | 1.07 | 0.95 | 0.146 | 0.894 |
| invariant-innov | 2 | 1.00 | 0.035 | 0.039 | 0.916 | 6.7 | 1.13 | 0.97 | 0.96 | 0.150 | 0.897 |
| invariant-innov | 3 | 1.00 | 0.035 | 0.038 | 0.673 | 6.7 | 1.05 | 0.88 | 0.95 | 0.149 | 0.896 |
| invariant-innov | 4 | 1.00 | 0.034 | 0.038 | 0.970 | 12.4 | 1.20 | 1.02 | 0.96 | 0.146 | 0.895 |

**Conclusion (maze, 5 seeds per model):**

| mean | memoryless | P0 mlp | P3 + innovation |
|---|---|---|---|
| 16-step error ÷ copy | 0.035 | **0.022** | 0.039 |
| 32-step error ÷ copy | 0.251 | **0.108** | 0.167 |
| 64-step error ÷ copy | 5.81 | 1.54 ± 0.35 | **0.90 ± 0.12** |
| ‖ẑ‖/√D at 64 (ideal 1) | 2.37 | 1.40 | **1.15** |
| SIGReg of imagined latents at 64 | 93 | 19 | **10** |

1. **In the maze, P3 + innovation is more accurate at 64 steps in 5/5 paired seeds** (0.90 vs 1.54; P0 is worse than copying) and drifts less in scale and in Gaussianity, every seed.
2. **P0 is still more accurate at 16 and 32 steps, 5/5 seeds** (≈ 1.5–1.8×).
3. **Memoryless diverges** (64-step error 5.8× copying, scale 2.4).

**H1 in the maze: supported for long horizons (64 steps), not short ones.** Unlike stage 2 (one wall), where P0 led everywhere, many walls make long open-loop imagination fragile, and there the N(0, I)-preserving recurrence holds up better. The same crossover as stage 1, but clearer and consistent across seeds.

