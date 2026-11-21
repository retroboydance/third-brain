# M4 variants: drift in imagination (H1)

**Hypothesis (H1):** an N(0, I)-preserving recurrence (P3) drifts less from N(0, I) over long open-loop imagination, and has lower long-horizon error, than an unconstrained MLP recurrence (P0). The innovation input should help P3 when latents are temporally correlated (theory-notes §5).

Caveat: P3's guarantee is for the belief b given N(0, I) inputs. In imagination its input is the predicted ẑ from a residual head, so ẑ can drift and pull b̃ with it; compare the ẑ and b̃ norm columns.

Stage 2, 0 dots, λ = 0.01, K = 4, 3000 steps, seeds [0, 1, 2, 3, 4]. Drift: 4 filtered frames, then 64 imagined steps. Real-latent SIGReg at the same N: 9.5. `drift.png`.

| model | seed | agent lin R² | 1-step ÷ copy | 16-step ÷ copy | 64-step ÷ copy | SIGReg @64 | ‖ẑ‖/√D @64 | ‖b̃‖/√D_b @64 | agent pos from b | learned β | learned ρ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| none | 0 | 1.00 | 0.040 | 0.034 | 1.063 | 9.5 | 1.20 | nan | nan | nan | nan |
| none | 1 | 1.00 | 0.040 | 0.033 | 1.410 | 14.6 | 1.33 | nan | nan | nan | nan |
| none | 2 | 1.00 | 0.043 | 0.035 | 1.206 | 14.1 | 1.27 | nan | nan | nan | nan |
| none | 3 | 1.00 | 0.037 | 0.030 | 1.080 | 7.9 | 1.10 | nan | nan | nan | nan |
| none | 4 | 1.00 | 0.041 | 0.035 | 1.525 | 18.4 | 1.38 | nan | nan | nan | nan |
| mlp | 0 | 1.00 | 0.036 | 0.019 | 0.328 | 8.2 | 0.94 | 0.37 | 0.97 | nan | nan |
| mlp | 1 | 1.00 | 0.037 | 0.022 | 0.518 | 7.3 | 1.01 | 0.40 | 0.97 | nan | nan |
| mlp | 2 | 1.00 | 0.040 | 0.021 | 0.452 | 7.2 | 1.04 | 0.41 | 0.98 | nan | nan |
| mlp | 3 | 1.00 | 0.036 | 0.021 | 0.390 | 7.4 | 1.00 | 0.40 | 0.98 | nan | nan |
| mlp | 4 | 1.00 | 0.035 | 0.023 | 0.546 | 7.3 | 1.06 | 0.40 | 0.97 | nan | nan |
| invariant-innov | 0 | 1.00 | 0.043 | 0.041 | 0.484 | 8.6 | 0.97 | 0.80 | 0.95 | 0.148 | 0.891 |
| invariant-innov | 1 | 1.00 | 0.045 | 0.044 | 0.544 | 11.4 | 0.93 | 0.77 | 0.96 | 0.150 | 0.891 |
| invariant-innov | 2 | 1.00 | 0.046 | 0.043 | 0.511 | 10.7 | 0.92 | 0.76 | 0.96 | 0.151 | 0.890 |
| invariant-innov | 3 | 1.00 | 0.040 | 0.038 | 0.368 | 11.6 | 0.91 | 0.76 | 0.97 | 0.153 | 0.890 |
| invariant-innov | 4 | 1.00 | 0.045 | 0.045 | 0.628 | 7.5 | 1.06 | 0.88 | 0.96 | 0.154 | 0.891 |

**Conclusion (stage 2, 5 seeds per model):**

| mean ± sd | memoryless | P0 mlp | P3 + innovation |
|---|---|---|---|
| 16-step error ÷ copy | 0.033 ± 0.002 | **0.021 ± 0.001** | 0.042 ± 0.002 |
| 32-step error ÷ copy | 0.158 ± 0.018 | **0.076 ± 0.009** | 0.139 ± 0.013 |
| 64-step error ÷ copy | 1.26 ± 0.18 | **0.447 ± 0.080** | 0.507 ± 0.085 |
| ‖ẑ‖/√D at 64 (ideal 1); mean \|·−1\| | 1.26; 0.256 | 1.01; **0.035** | 0.96; 0.068 |
| SIGReg of imagined latents at 64 | 12.9 ± 3.8 | **7.5 ± 0.3** | 10.0 ± 1.6 |

1. **P0 is the most accurate at every horizon**, including 64 steps (P3 + innovation lower in 1/5 seeds). P3 + innovation's 64-step edge on stage 1 (4/5 seeds, n.s.) doesn't survive the walls.
2. **P3 + innovation's stability advantage is gone too:** P0's imagined scale stays at 1.01 ± 0.04 after 64 steps (it crept to 1.11 on stage 1); P3 + innovation now undershoots (0.96 ± 0.06). Its belief is stable as before (0.80); learned β = 0.15, ρ = 0.89, as on stage 1.
3. **Memory helps long rollouts even though stage 2 is Markov in position:** the memoryless model is ≈ 2× worse than P0 at 32 steps and diverges at 64 (scale 1.26, error above copying).

**H1 on stage 2: not supported.** The unconstrained MLP recurrence is both more accurate and at least as stable. Predictions made before the run (chat, 2026-11-21): 1 (P0 ≈ 2× more accurate at 16–32) right; 2 (larger errors than stage 1) wrong — ratios to copy are similar or smaller; 4 (memoryless ≈ P0) wrong at long horizons; 5 (P3 + innovation keeps scale near 1, P0 creeps to 1.1) wrong.

