# sweep-K-D

**Hypothesis:** multi-step prediction (larger K) and/or a smaller latent (D) give long-range geometry (latent distance tracking physical distance) without losing linear readout. See research-plan.md, Queue.

Steps 3000; grid λ [0.01] × K [1, 4, 8] × D [8, 64] × seeds [0]. `summary.png`.

| λ | K | D | seed | linear R² x / y | 5-NN R² | SIGReg | geo rank corr | range90 | 8-step / copy |
|---|---|---|---|---|---|---|---|---|---|
| 0.01 | 1 | 8 | 0 | -0.20 / -0.07 | 0.999 | 6.15 | -0.08 | 0.18 | 0.052 |
| 0.01 | 1 | 64 | 0 | 0.98 / 0.99 | 0.999 | 16.26 | 0.07 | 0.18 | 0.063 |
| 0.01 | 4 | 8 | 0 | -0.22 / -0.08 | 0.999 | 9.96 | 0.10 | 0.23 | 0.011 |
| 0.01 | 4 | 64 | 0 | 1.00 / 1.00 | 0.999 | 31.74 | 0.25 | 0.23 | 0.012 |
| 0.01 | 8 | 8 | 0 | 0.14 / 0.24 | 0.999 | 15.68 | 0.21 | 0.28 | 0.007 |
| 0.01 | 8 | 64 | 0 | 1.00 / 1.00 | 0.999 | 44.09 | 0.33 | 0.28 | 0.012 |

References: linear encoder rank corr ≈ 0.99, range90 ≈ 0.63; hash-like ≈ 0.00, ≈ 0.08. SIGReg Gaussian null 1.05.

**Conclusion:** (to fill in)
