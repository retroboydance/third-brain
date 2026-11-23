# M4 variants: drift in imagination (H1)

**Hypothesis (H1):** an N(0, I)-preserving recurrence (P3) drifts less from N(0, I) over long open-loop imagination, and has lower long-horizon error, than an unconstrained MLP recurrence (P0). The innovation input should help P3 when latents are temporally correlated (theory-notes §5).

Caveat: P3's guarantee is for the belief b given N(0, I) inputs. In imagination its input is the predicted ẑ from a residual head, so ẑ can drift and pull b̃ with it; compare the ẑ and b̃ norm columns.

Stage 2, 0 dots, λ = 0.01, K = 4, training windows T = 16 × 32 episodes, 3000 steps, seeds [3, 4]. Drift: 4 filtered frames, then 64 imagined steps. Real-latent SIGReg at the same N: 9.7. `drift.png`.

| model | seed | agent lin R² | 1-step ÷ copy | 16-step ÷ copy | 64-step ÷ copy | SIGReg @64 | ‖ẑ‖/√D @64 | ‖b̃‖/√D_b @64 | agent pos from b | learned β | learned ρ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| mlp | 3 | 1.00 | 0.056 | 0.037 | 0.885 | 8.6 | 1.05 | 0.42 | 0.88 | nan | nan |
| mlp | 4 | 1.00 | 0.056 | 0.038 | 2.034 | 16.6 | 1.45 | 0.51 | 0.92 | nan | nan |
| invariant-innov | 3 | 1.00 | 0.058 | 0.060 | 0.857 | 7.8 | 1.08 | 0.92 | 0.93 | 0.168 | 0.883 |
| invariant-innov | 4 | 1.00 | 0.055 | 0.057 | 1.019 | 8.2 | 1.14 | 0.98 | 0.92 | 0.164 | 0.886 |

**Conclusion:** seeds 3–4 of the collision-data comparison; see `experiments/2026-11-23-maze-collision-5seeds`.
