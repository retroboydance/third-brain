# M4 variants: drift in imagination (H1)

**Hypothesis (H1):** an N(0, I)-preserving recurrence (P3) drifts less from N(0, I) over long open-loop imagination, and has lower long-horizon error, than an unconstrained MLP recurrence (P0). The innovation input should help P3 when latents are temporally correlated (theory-notes §5).

Caveat: P3's guarantee is for the belief b given N(0, I) inputs. In imagination its input is the predicted ẑ from a residual head, so ẑ can drift and pull b̃ with it; compare the ẑ and b̃ norm columns.

Stage 2, 0 dots, λ = 0.01, K = 4, training windows T = 64 × 8 episodes, 3000 steps, seeds [0, 1, 2, 3, 4]. Drift: 4 filtered frames, then 64 imagined steps. Real-latent SIGReg at the same N: 8.1. `drift.png`.

| model | seed | agent lin R² | 1-step ÷ copy | 16-step ÷ copy | 64-step ÷ copy | SIGReg @64 | ‖ẑ‖/√D @64 | ‖b̃‖/√D_b @64 | agent pos from b | learned β | learned ρ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| mlp | 0 | 0.80 | 0.037 | 0.023 | 0.374 | 9.8 | 0.92 | 0.36 | 0.97 | nan | nan |
| mlp | 1 | 0.86 | 0.037 | 0.027 | 1.216 | 8.1 | 1.10 | 0.43 | 0.97 | nan | nan |
| mlp | 2 | 0.84 | 0.040 | 0.024 | 0.469 | 9.4 | 0.94 | 0.38 | 0.98 | nan | nan |
| mlp | 3 | 0.76 | 0.037 | 0.025 | 0.560 | 8.4 | 1.01 | 0.40 | 0.97 | nan | nan |
| mlp | 4 | 0.85 | 0.037 | 0.026 | 0.545 | 8.9 | 0.98 | 0.37 | 0.97 | nan | nan |
| invariant-innov | 0 | 0.95 | 0.034 | 0.032 | 0.631 | 7.4 | 1.03 | 0.91 | 0.75 | 0.160 | 0.915 |
| invariant-innov | 1 | 0.98 | 0.039 | 0.038 | 0.473 | 7.7 | 0.98 | 0.87 | 0.77 | 0.161 | 0.915 |
| invariant-innov | 2 | 0.91 | 0.037 | 0.037 | 0.599 | 7.7 | 1.03 | 0.91 | 0.65 | 0.160 | 0.916 |
| invariant-innov | 3 | 0.91 | 0.033 | 0.030 | 0.593 | 7.4 | 1.06 | 0.95 | 0.67 | 0.162 | 0.916 |
| invariant-innov | 4 | 0.95 | 0.034 | 0.032 | 0.672 | 7.9 | 1.08 | 0.96 | 0.62 | 0.160 | 0.916 |

**Conclusion (avenue C: long training windows; compare `experiments/2026-11-21-m4-variants-stage2`, T = 16 × 32):**

| mean ± sd, 5 seeds | P0, T = 16 | P0, T = 64 | P3 + innov, T = 16 | P3 + innov, T = 64 |
|---|---|---|---|---|
| 1-step ÷ copy | 0.037 | 0.038 | 0.044 | **0.035** |
| 16-step ÷ copy | **0.021** | 0.025 | 0.042 | 0.034 |
| 32-step ÷ copy | **0.076** | 0.095 | 0.139 | 0.122 |
| 64-step ÷ copy | **0.45 ± 0.08** | 0.63 ± 0.30 | 0.51 ± 0.09 | 0.59 ± 0.07 |
| \|‖ẑ‖/√D − 1\| at 64 | **0.035** | 0.053 | 0.068 | 0.043 |
| SIGReg of imagined latents at 64 | **7.5** | 8.9 | 10.0 | 7.6 |
| agent linear R² (kNN R²) | 0.998 (0.999) | 0.82 (0.999) | 0.999 (0.999) | 0.94 (0.999) |

1. **Long windows help P3 + innovation and hurt P0**, narrowing the 16–32-step gap from ≈ 2× to ≈ 1.3×. P0 is still more accurate at 16 and 32 steps in 5/5 paired seeds and at 64 in 4/5 (P3 + innovation's lower 64-step mean comes from one P0 seed at 1.22).
2. **No sign of P0 training instability:** gradient norms (median ≈ 0.64, max ≤ 9.3) and late-loss noise match T = 16.
3. **Confound:** with 8 episodes per batch instead of 32, linear readout of position drops (P0 0.82, P3 + innovation 0.94; kNN R² unchanged at 0.999), i.e. SIGReg folds the position map more on a less diverse batch (as in M2). Holding frames per step fixed changed batch diversity; the encoder, not only the recurrence, differs between conditions.
4. P3 + innovation learned β = 0.16, ρ = 0.92 (T = 16: 0.15, 0.89).

**Verdict:** short training windows were not hiding a P3 advantage at this scale. The direction of the change is in P3's favour, so the memory stages (long dependencies, H2) remain the place where it could still matter; for prediction on stages 1–2, P0 is better. Prediction before the run ("P0 stays ahead", ≈ 70%): right.

