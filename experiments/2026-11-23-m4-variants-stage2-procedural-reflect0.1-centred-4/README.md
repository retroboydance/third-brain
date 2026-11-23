# M4 variants: drift in imagination (H1)

**Hypothesis (H1):** an N(0, I)-preserving recurrence (P3) drifts less from N(0, I) over long open-loop imagination, and has lower long-horizon error, than an unconstrained MLP recurrence (P0). The innovation input should help P3 when latents are temporally correlated (theory-notes §5).

Caveat: P3's guarantee is for the belief b given N(0, I) inputs. In imagination its input is the predicted ẑ from a residual head, so ẑ can drift and pull b̃ with it; compare the ẑ and b̃ norm columns.

Stage 2, 0 dots, λ = 0.01, K = 4, training windows T = 16 × 32 episodes, 6000 steps, seeds [0, 1, 2]. Drift: 4 filtered frames, then 64 imagined steps. Real-latent SIGReg at the same N: 997.2. `drift.png`.

| model | seed | agent lin R² | 1-step ÷ copy | 16-step ÷ copy | 64-step ÷ copy | SIGReg @64 | ‖ẑ‖/√D @64 | ‖b̃‖/√D_b @64 | agent pos from b | learned β | learned ρ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| mlp | 0 | 0.99 | 0.996 | 0.962 | 0.919 | 1038.6 | 9.08 | 6.28 | 0.98 | nan | nan |
| mlp | 1 | 1.00 | 0.061 | 0.166 | 0.728 | 179.8 | 1.99 | 0.37 | 0.67 | nan | nan |
| mlp | 2 | 1.00 | 0.059 | 0.162 | 1.051 | 183.2 | 2.25 | 0.46 | 0.70 | nan | nan |
| invariant-innov | 0 | 1.00 | 0.062 | 0.186 | 0.889 | 142.4 | 1.97 | 1.52 | 0.91 | 0.300 | 0.864 |
| invariant-innov | 1 | 1.00 | 0.059 | 0.213 | 0.882 | 152.8 | 2.04 | 1.68 | 0.92 | 0.251 | 0.871 |
| invariant-innov | 2 | 1.00 | 0.059 | 0.201 | 0.816 | 128.5 | 1.92 | 1.56 | 0.90 | 0.256 | 0.869 |

**Conclusion:** world models keep the agent (linear R² 0.995–0.997); P3 + innovation predicts far better (1-step 0.06 vs 0.37 × copy); 5/6 encoders drop the layout (`experiments/2026-11-23-layout-probe-2`); planning `experiments/2026-11-23-m4-planning-stage2-procedural-2`.
