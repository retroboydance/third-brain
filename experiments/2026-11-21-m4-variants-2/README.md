# M4 variants: drift in imagination (H1)

**Hypothesis (H1):** an N(0, I)-preserving recurrence (P3) drifts less from N(0, I) over long open-loop imagination, and has lower long-horizon error, than an unconstrained MLP recurrence (P0). The innovation input should help P3 when latents are temporally correlated (theory-notes §5).

Caveat: P3's guarantee is for the belief b given N(0, I) inputs. In imagination its input is the predicted ẑ from a residual head, so ẑ can drift and pull b̃ with it; compare the ẑ and b̃ norm columns.

Stage 1, 0 dots, λ = 0.01, K = 4, 3000 steps, seeds [0, 1, 2, 3, 4]. Drift: 4 filtered frames, then 64 imagined steps. Real-latent SIGReg at the same N: 10.5. `drift.png`.

| model | seed | agent lin R² | 1-step ÷ copy | 16-step ÷ copy | 64-step ÷ copy | SIGReg @64 | ‖ẑ‖/√D @64 | ‖b̃‖/√D_b @64 | agent pos from b | learned β | learned ρ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| mlp | 0 | 1.00 | 0.036 | 0.021 | 0.620 | 7.3 | 1.12 | 0.42 | 0.98 | nan | nan |
| mlp | 1 | 1.00 | 0.037 | 0.020 | 0.539 | 6.3 | 1.08 | 0.40 | 0.97 | nan | nan |
| mlp | 2 | 1.00 | 0.037 | 0.021 | 0.675 | 9.0 | 1.14 | 0.44 | 0.97 | nan | nan |
| mlp | 3 | 1.00 | 0.036 | 0.021 | 0.554 | 7.5 | 1.04 | 0.42 | 0.97 | nan | nan |
| mlp | 4 | 1.00 | 0.037 | 0.022 | 0.750 | 10.9 | 1.18 | 0.44 | 0.98 | nan | nan |
| invariant | 0 | 1.00 | 0.199 | 0.197 | 2.744 | 129.2 | 2.04 | 6.27 | 0.73 | 0.071 | nan |
| invariant | 1 | 1.00 | 0.176 | 0.201 | 2.665 | 124.0 | 2.03 | 5.99 | 0.76 | 0.075 | nan |
| invariant | 2 | 1.00 | 0.218 | 0.230 | 3.051 | 164.7 | 2.20 | 6.59 | 0.75 | 0.071 | nan |
| invariant | 3 | 1.00 | 0.220 | 0.217 | 2.192 | 103.0 | 1.81 | 5.48 | 0.72 | 0.066 | nan |
| invariant | 4 | 1.00 | 0.216 | 0.215 | 2.390 | 125.8 | 1.94 | 6.00 | 0.78 | 0.070 | nan |
| invariant-innov | 0 | 1.00 | 0.040 | 0.039 | 0.598 | 7.9 | 1.06 | 0.85 | 0.95 | 0.148 | 0.895 |
| invariant-innov | 1 | 1.00 | 0.039 | 0.037 | 0.599 | 8.6 | 1.06 | 0.85 | 0.95 | 0.146 | 0.895 |
| invariant-innov | 2 | 1.00 | 0.042 | 0.041 | 0.518 | 8.5 | 1.00 | 0.81 | 0.96 | 0.150 | 0.894 |
| invariant-innov | 3 | 1.00 | 0.042 | 0.039 | 0.509 | 8.2 | 0.98 | 0.79 | 0.96 | 0.152 | 0.894 |
| invariant-innov | 4 | 1.00 | 0.040 | 0.044 | 0.626 | 8.2 | 1.00 | 0.81 | 0.96 | 0.147 | 0.895 |

**Conclusion (5 seeds; seed 0 reproduces `experiments/2026-11-21-m4-variants`):**

| mean ± sd | P0 mlp | P3 (z input) | P3 + innovation |
|---|---|---|---|
| 16-step error ÷ copy | **0.021 ± 0.001** | 0.212 ± 0.013 | 0.040 ± 0.003 |
| 32-step error ÷ copy | **0.091 ± 0.005** | 0.668 ± 0.051 | 0.140 ± 0.013 |
| 64-step error ÷ copy | 0.628 ± 0.087 | 2.61 ± 0.33 | **0.570 ± 0.053** |
| ‖ẑ‖/√D at 64 (ideal 1) | 1.11 ± 0.05 | 2.00 ± 0.14 | **1.02 ± 0.04** |
| ‖b‖/√D filtering → imagined @64 | 0.40 → 0.42 | 4.28 → 6.07 | 0.76 → 0.82 |
| 1-step ÷ copy | 0.037 | 0.206 | 0.041 |

1. **Plain P3 fails on every seed, as theory-notes §5 predicts** (belief norm while filtering 4.28 ± 0.18 vs ≈ 4.65 predicted from ρ = 0.946, β ≈ 0.07).
2. **P3 + innovation keeps imagined latents at the right scale** (1.02 ± 0.04 vs 1.11 ± 0.05 for P0, all seeds) with a stable belief. Learned ρ = 0.894–0.895, β = 0.146–0.152 across seeds.
3. **Accuracy: P0 is ≈ 2× better at 16 and 32 steps (5/5 seeds); P3 + innovation is lower only at 64 steps (4/5 seeds, mean −9%, paired t-test p ≈ 0.2, not significant).** The one-seed run overstated the accuracy advantage.

**H1, precisely:** the §5-corrected invariant recurrence buys distributional stability in long imagination, not (yet) accuracy, except possibly beyond ≈ 50 steps. Whether stability or short-horizon accuracy matters more for planning at H = 16–32 is H3.

