# M4 variants: drift in imagination (H1)

**Hypothesis (H1):** an N(0, I)-preserving recurrence (P3) drifts less from N(0, I) over long open-loop imagination, and has lower long-horizon error, than an unconstrained MLP recurrence (P0). The innovation input should help P3 when latents are temporally correlated (theory-notes §5).

Caveat: P3's guarantee is for the belief b given N(0, I) inputs. In imagination its input is the predicted ẑ from a residual head, so ẑ can drift and pull b̃ with it; compare the ẑ and b̃ norm columns.

Stage 2, 0 dots, λ = 0.1, K = 4, training windows T = 16 × 32 episodes, 3000 steps, seeds [0]. Drift: 4 filtered frames, then 64 imagined steps. Real-latent SIGReg at the same N: 1014.9. `drift.png`.

| model | seed | agent lin R² | 1-step ÷ copy | 16-step ÷ copy | 64-step ÷ copy | SIGReg @64 | ‖ẑ‖/√D @64 | ‖b̃‖/√D_b @64 | agent pos from b | learned β | learned ρ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| none | 0 | 0.36 | 1.000 | 1.001 | 1.019 | 1047.3 | 36.28 | nan | nan | nan | nan |

**Conclusion:** part of the SIGReg sweep; see `experiments/2026-11-23-procedural-sigreg-sweep`.
