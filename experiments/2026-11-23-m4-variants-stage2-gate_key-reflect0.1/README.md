# M4 variants: drift in imagination (H1)

**Hypothesis (H1):** an N(0, I)-preserving recurrence (P3) drifts less from N(0, I) over long open-loop imagination, and has lower long-horizon error, than an unconstrained MLP recurrence (P0). The innovation input should help P3 when latents are temporally correlated (theory-notes §5).

Caveat: P3's guarantee is for the belief b given N(0, I) inputs. In imagination its input is the predicted ẑ from a residual head, so ẑ can drift and pull b̃ with it; compare the ẑ and b̃ norm columns.

Stage 2, 0 dots, λ = 0.01, K = 4, training windows T = 16 × 32 episodes, 3000 steps, seeds [0, 1, 2]. Drift: 4 filtered frames, then 64 imagined steps. Real-latent SIGReg at the same N: 9.1. `drift.png`.

| model | seed | agent lin R² | 1-step ÷ copy | 16-step ÷ copy | 64-step ÷ copy | SIGReg @64 | ‖ẑ‖/√D @64 | ‖b̃‖/√D_b @64 | agent pos from b | learned β | learned ρ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| mlp | 0 | 1.00 | 0.049 | 0.031 | 0.507 | 8.5 | 0.95 | 0.36 | 0.95 | nan | nan |
| mlp | 1 | 1.00 | 0.050 | 0.034 | 0.490 | 7.7 | 0.98 | 0.39 | 0.94 | nan | nan |
| mlp | 2 | 1.00 | 0.048 | 0.032 | 0.455 | 7.4 | 0.97 | 0.40 | 0.95 | nan | nan |
| invariant-innov | 0 | 1.00 | 0.052 | 0.062 | 0.558 | 8.5 | 0.95 | 0.78 | 0.94 | 0.170 | 0.888 |
| invariant-innov | 1 | 1.00 | 0.053 | 0.055 | 0.434 | 11.1 | 0.90 | 0.76 | 0.94 | 0.167 | 0.888 |
| invariant-innov | 2 | 1.00 | 0.053 | 0.064 | 0.681 | 8.8 | 1.00 | 0.84 | 0.95 | 0.170 | 0.887 |

**Conclusion:** World models for the §12 test; see `experiments/2026-11-23-m4-planning-stage2-gate_key`.
