# k-trap

**Hypothesis:** multi-step prediction (larger K) and/or a smaller latent (D) give long-range geometry (latent distance tracking physical distance) without losing linear readout. See research-plan.md, Queue.

Steps 1500; dots move: billiard; cues [False] × dots [4] × λ [0.01] × K [1, 2, 4] × D [64] × seeds [0, 1]. `summary.png`.

| dots | cue | λ | K | D | seed | linear R² x / y | 5-NN R² | dots pos lin R² | dots vel lin R² | SIGReg | geo rank corr | range90 | 8-step / copy |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 0 | 0.01 | 1 | 64 | 0 | -0.26 / -0.18 | -0.527 | 0.13 | -0.09 | 16.48 | 0.32 | 0.28 | 0.774 |
| 4 | 0 | 0.01 | 1 | 64 | 1 | 0.96 / 0.97 | 0.999 | -0.17 | -0.10 | 22.55 | 0.13 | 0.18 | 0.118 |
| 4 | 0 | 0.01 | 2 | 64 | 0 | -0.08 / -0.09 | -0.492 | 0.10 | -0.08 | 27.72 | 0.51 | 0.33 | 0.715 |
| 4 | 0 | 0.01 | 2 | 64 | 1 | 0.99 / 0.99 | 0.999 | -0.16 | -0.09 | 32.57 | 0.24 | 0.23 | 0.046 |
| 4 | 0 | 0.01 | 4 | 64 | 0 | 1.00 / 1.00 | 0.999 | -0.14 | -0.08 | 39.14 | 0.33 | 0.28 | 0.024 |
| 4 | 0 | 0.01 | 4 | 64 | 1 | 0.99 / 1.00 | 0.999 | -0.14 | -0.08 | 46.55 | 0.33 | 0.28 | 0.026 |

References: linear encoder rank corr ≈ 0.99, range90 ≈ 0.63; hash-like ≈ 0.00, ≈ 0.08. SIGReg Gaussian null 1.05.

**Conclusion:** (to fill in)
