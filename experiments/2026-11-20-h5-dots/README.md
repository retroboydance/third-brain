# h5-dots

**Hypothesis:** multi-step prediction (larger K) and/or a smaller latent (D) give long-range geometry (latent distance tracking physical distance) without losing linear readout. See research-plan.md, Queue.

Steps 3000; grid dots [0, 2, 4, 6] × λ [0.003, 0.01, 0.03, 0.1] × K [1] × D [64] × seeds [0]. `summary.png`.

| dots | λ | K | D | seed | linear R² x / y | 5-NN R² | dots lin R² | SIGReg | geo rank corr | range90 | 8-step / copy |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.003 | 1 | 64 | 0 | 1.00 / 1.00 | 0.999 | nan | 27.97 | 0.20 | 0.23 | 0.027 |
| 0 | 0.01 | 1 | 64 | 0 | 0.98 / 0.99 | 0.999 | nan | 16.54 | 0.08 | 0.18 | 0.063 |
| 0 | 0.03 | 1 | 64 | 0 | 0.49 / 0.55 | 0.999 | nan | 9.64 | 0.00 | 0.12 | 0.171 |
| 0 | 0.1 | 1 | 64 | 0 | -0.33 / -0.07 | 0.999 | nan | 5.09 | -0.09 | 0.12 | 0.415 |
| 2 | 0.003 | 1 | 64 | 0 | 1.00 / 1.00 | 0.999 | -0.19 | 28.95 | 0.19 | 0.23 | 0.020 |
| 2 | 0.01 | 1 | 64 | 0 | 0.99 / 0.98 | 0.999 | -0.22 | 15.68 | 0.06 | 0.18 | 0.052 |
| 2 | 0.03 | 1 | 64 | 0 | 0.50 / 0.74 | 0.999 | -0.19 | 9.02 | -0.00 | 0.12 | 0.130 |
| 2 | 0.1 | 1 | 64 | 0 | -0.19 / 0.08 | 0.999 | -0.17 | 5.98 | -0.08 | 0.12 | 0.305 |
| 4 | 0.003 | 1 | 64 | 0 | 1.00 / 1.00 | 0.999 | -0.13 | 29.46 | 0.20 | 0.23 | 0.020 |
| 4 | 0.01 | 1 | 64 | 0 | 0.98 / 0.98 | 0.999 | -0.16 | 16.84 | 0.08 | 0.18 | 0.053 |
| 4 | 0.03 | 1 | 64 | 0 | 0.55 / 0.86 | 0.999 | -0.16 | 10.74 | -0.01 | 0.12 | 0.142 |
| 4 | 0.1 | 1 | 64 | 0 | -0.01 / 0.33 | 0.999 | -0.13 | 5.16 | -0.04 | 0.12 | 0.340 |
| 6 | 0.003 | 1 | 64 | 0 | 1.00 / 1.00 | 0.999 | -0.15 | 29.09 | 0.19 | 0.23 | 0.021 |
| 6 | 0.01 | 1 | 64 | 0 | 0.99 / 0.98 | 0.999 | -0.17 | 16.33 | 0.07 | 0.18 | 0.053 |
| 6 | 0.03 | 1 | 64 | 0 | 0.26 / 0.82 | 0.999 | -0.16 | 10.46 | -0.04 | 0.12 | 0.146 |
| 6 | 0.1 | 1 | 64 | 0 | -0.02 / 0.22 | 0.999 | -0.13 | 5.70 | -0.07 | 0.12 | 0.333 |

References: linear encoder rank corr ≈ 0.99, range90 ≈ 0.63; hash-like ≈ 0.00, ≈ 0.08. SIGReg Gaussian null 1.05.

**Conclusion (one seed per cell): H5 not tested by this run — the encoder discards the dots.**

1. **Dots are not encoded at all**, at any λ or count: dot-position R² ≈ −0.15 (linear) and −0.35 to −0.41 (5-NN), i.e. no information (5-NN built from unrelated neighbours is slightly worse than the mean).
2. **So the agent's results don't change with the number of dots**: the linear-readout break point stays between λ = 0.01 and 0.03; SIGReg, covariance and geometry match the no-dot runs. A hint that y improves at λ = 0.03 with more dots is not matched by x.
3. **Mechanism:** these dots move randomly, so their next position isn't predictable from one frame. Encoding them can only add prediction error, leaving them out costs nothing, and SIGReg gets its spread from folding the (predictable) agent position instead. The JEPA objective filters unpredictable nuisance by itself, which matters for H2 and H4.
4. **Next:** billiard dots with an optional direction cue (`experiments/*h5-billiards*`): predictable from one frame with the cue, not without.

