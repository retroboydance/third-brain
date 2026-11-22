# M4 variants: drift in imagination (H1)

**Hypothesis (H1):** an N(0, I)-preserving recurrence (P3) drifts less from N(0, I) over long open-loop imagination, and has lower long-horizon error, than an unconstrained MLP recurrence (P0). The innovation input should help P3 when latents are temporally correlated (theory-notes §5).

Caveat: P3's guarantee is for the belief b given N(0, I) inputs. In imagination its input is the predicted ẑ from a residual head, so ẑ can drift and pull b̃ with it; compare the ẑ and b̃ norm columns.

Stage 2, 0 dots, λ = 0.01, K = 4, training windows T = 16 × 32 episodes, 3000 steps, seeds [0, 1, 2]. Drift: 4 filtered frames, then 64 imagined steps. Real-latent SIGReg at the same N: 9.8. `drift.png`.

| model | seed | agent lin R² | 1-step ÷ copy | 16-step ÷ copy | 64-step ÷ copy | SIGReg @64 | ‖ẑ‖/√D @64 | ‖b̃‖/√D_b @64 | agent pos from b | learned β | learned ρ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| mlp | 0 | 1.00 | 0.051 | 0.032 | 1.332 | 8.4 | 1.20 | 0.46 | 0.95 | nan | nan |
| mlp | 1 | 1.00 | 0.049 | 0.032 | 1.279 | 7.7 | 1.20 | 0.44 | 0.93 | nan | nan |
| mlp | 2 | 1.00 | 0.051 | 0.034 | 1.116 | 8.2 | 1.17 | 0.43 | 0.94 | nan | nan |
| invariant-innov | 0 | 1.00 | 0.047 | 0.053 | 0.937 | 8.3 | 1.10 | 0.93 | 0.93 | 0.164 | 0.889 |
| invariant-innov | 1 | 1.00 | 0.047 | 0.054 | 0.759 | 7.2 | 1.05 | 0.87 | 0.93 | 0.160 | 0.890 |
| invariant-innov | 2 | 1.00 | 0.051 | 0.051 | 0.652 | 6.8 | 0.99 | 0.82 | 0.95 | 0.163 | 0.891 |

**Conclusion:** (to fill in)
