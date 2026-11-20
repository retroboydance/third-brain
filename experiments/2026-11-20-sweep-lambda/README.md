# λ sweep (stage 1)

**Hypothesis:** lowering λ trades Gaussianity (SIGReg) for linear readout of position and for long-range geometry (latent distance tracking physical distance), which a goal-distance planner needs. Too low λ should collapse the latents.

Steps 3000, seeds [0], other settings default. `summary.png`.

| λ | seed | linear R² x / y | 5-NN R² | SIGReg | geo rank corr | range90 | pred/copy MSE |
|---|---|---|---|---|---|---|---|
| 0.001 | 0 | 1.00 / 1.00 | 0.999 | 48.69 | 0.33 | 0.28 | 0.012 |
| 0.003 | 0 | 1.00 / 1.00 | 0.999 | 27.98 | 0.20 | 0.23 | 0.015 |
| 0.01 | 0 | 0.98 / 0.99 | 0.999 | 16.38 | 0.08 | 0.18 | 0.026 |
| 0.03 | 0 | 0.62 / 0.56 | 0.999 | 9.44 | 0.01 | 0.12 | 0.052 |
| 0.05 | 0 | -0.08 / 0.15 | 0.999 | 7.37 | -0.04 | 0.12 | 0.080 |
| 0.1 | 0 | -0.34 / -0.07 | 0.999 | 5.06 | -0.09 | 0.12 | 0.148 |
| 0.3 | 0 | -0.25 / -0.08 | 0.992 | 3.16 | -0.06 | 0.08 | 0.367 |

Reference: linear encoder rank corr ≈ 0.99, range90 ≈ 0.63; hash-like encoder ≈ 0.00, ≈ 0.08. Gaussian null for SIGReg 1.05.

**Conclusion (one seed per λ):**

1. **Linear readout breaks sharply between λ = 0.01 and 0.03.** λ ≤ 0.01: linear position R² ≥ 0.98, velocity from two frames up to 0.97, predictor 40–80× better than copying. λ ≥ 0.05 (LeJEPA's default): linear R² ≈ 0. 5-NN R² ≥ 0.99 everywhere, so information is never lost, only its arrangement changes.
2. **Gaussianity moves the other way.** SIGReg falls from 49 (λ = 0.001) to 3.2 (λ = 0.3); null 1.05. At low λ the covariance has ≈ 16 dimensions ≥ 1 and the rest ≈ 1e-4 (partial dimensional collapse, "empty dimensions"); at high λ all dimensions are filled by folding the 2-D position sheet. No λ gives both in stage 1.
3. **Geometry for planning is poor at every λ.** Best rank correlation 0.33 and range90 0.28 (λ = 0.001), vs 0.99 and 0.63 for an ideal linear encoder: even when x, y are linear, the other active dimensions are wiggly and dominate ‖Δz‖².
4. **Working value: λ = 0.01** (the knee). Next: K-step prediction and smaller D, judged on geometry (research-plan.md, Queue).

