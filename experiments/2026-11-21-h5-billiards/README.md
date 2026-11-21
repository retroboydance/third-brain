# h5-billiards

**Hypothesis:** multi-step prediction (larger K) and/or a smaller latent (D) give long-range geometry (latent distance tracking physical distance) without losing linear readout. See research-plan.md, Queue.

Steps 3000; dots move: billiard; cues [False, True] × dots [0, 4, 6] × λ [0.003, 0.01, 0.03, 0.1] × K [1] × D [64] × seeds [0]. `summary.png`.

| dots | cue | λ | K | D | seed | linear R² x / y | 5-NN R² | dots pos lin R² | dots vel lin R² | SIGReg | geo rank corr | range90 | 8-step / copy |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 0.003 | 1 | 64 | 0 | 1.00 / 1.00 | 0.999 | nan | nan | 28.18 | 0.20 | 0.23 | 0.027 |
| 0 | 0 | 0.01 | 1 | 64 | 0 | 0.98 / 0.99 | 0.999 | nan | nan | 16.59 | 0.08 | 0.18 | 0.063 |
| 0 | 0 | 0.03 | 1 | 64 | 0 | 0.54 / 0.49 | 0.999 | nan | nan | 9.37 | 0.00 | 0.12 | 0.167 |
| 0 | 0 | 0.1 | 1 | 64 | 0 | -0.24 / -0.10 | 0.999 | nan | nan | 5.20 | -0.10 | 0.12 | 0.415 |
| 4 | 0 | 0.003 | 1 | 64 | 0 | -0.22 / -0.09 | -0.603 | 0.14 | -0.07 | 37.47 | 0.47 | 0.58 | 0.835 |
| 4 | 0 | 0.01 | 1 | 64 | 0 | -0.27 / -0.16 | -0.568 | 0.13 | -0.08 | 16.51 | 0.31 | 0.28 | 0.753 |
| 4 | 0 | 0.03 | 1 | 64 | 0 | -0.29 / -0.17 | -0.483 | 0.11 | -0.09 | 8.09 | 0.17 | 0.12 | 0.687 |
| 4 | 0 | 0.1 | 1 | 64 | 0 | -0.26 / -0.15 | -0.385 | -0.06 | -0.08 | 4.45 | 0.11 | 0.12 | 0.607 |
| 6 | 0 | 0.003 | 1 | 64 | 0 | -0.31 / -0.10 | -0.605 | 0.04 | -0.07 | 36.66 | 0.42 | 0.58 | 0.842 |
| 6 | 0 | 0.01 | 1 | 64 | 0 | -0.24 / -0.12 | -0.601 | 0.00 | -0.08 | 14.57 | 0.33 | 0.38 | 0.761 |
| 6 | 0 | 0.03 | 1 | 64 | 0 | -0.29 / -0.10 | -0.403 | 0.02 | -0.10 | 8.06 | 0.21 | 0.18 | 0.684 |
| 6 | 0 | 0.1 | 1 | 64 | 0 | -0.21 / -0.14 | -0.431 | -0.08 | -0.08 | 3.59 | 0.23 | 0.18 | 0.606 |
| 4 | 1 | 0.003 | 1 | 64 | 0 | -0.24 / -0.09 | -0.608 | 0.14 | -0.07 | 37.20 | 0.48 | 0.58 | 0.835 |
| 4 | 1 | 0.01 | 1 | 64 | 0 | -0.29 / -0.16 | -0.566 | 0.12 | -0.09 | 16.78 | 0.30 | 0.28 | 0.755 |
| 4 | 1 | 0.03 | 1 | 64 | 0 | -0.30 / -0.19 | -0.491 | 0.11 | -0.09 | 8.08 | 0.18 | 0.12 | 0.687 |
| 4 | 1 | 0.1 | 1 | 64 | 0 | -0.26 / -0.16 | -0.393 | -0.07 | -0.09 | 4.30 | 0.10 | 0.12 | 0.607 |
| 6 | 1 | 0.003 | 1 | 64 | 0 | -0.31 / -0.11 | -0.611 | 0.03 | -0.07 | 36.48 | 0.42 | 0.58 | 0.843 |
| 6 | 1 | 0.01 | 1 | 64 | 0 | -0.25 / -0.12 | -0.607 | -0.00 | -0.08 | 14.46 | 0.34 | 0.43 | 0.764 |
| 6 | 1 | 0.03 | 1 | 64 | 0 | -0.29 / -0.09 | -0.406 | 0.01 | -0.10 | 7.40 | 0.19 | 0.18 | 0.689 |
| 6 | 1 | 0.1 | 1 | 64 | 0 | -0.22 / -0.14 | -0.415 | -0.08 | -0.08 | 3.62 | 0.20 | 0.18 | 0.606 |

References: linear encoder rank corr ≈ 0.99, range90 ≈ 0.63; hash-like ≈ 0.00, ≈ 0.08. SIGReg Gaussian null 1.05.

**Conclusion: not interpretable for H5 yet — training failure mode under investigation.**

With billiard dots (cue or not) the encoder stops encoding the agent within the first 1000 steps (agent linear R² −0.27, 5-NN −0.57; with random dots: 0.98 / 1.00) and the predictor is no better than copying (ratio ≈ 0.98 vs 0.03). Ruled out: rendering (frames and agent position correct), probe weakness (a trained MLP probe on 7k fresh frames also finds neither agent nor dots), encoding of time, sub-pixel aliasing. Saliency: 30% of encoder sensitivity on the dots (8% of the image), 5% on the agent (21% for random dots). Ablation: `scripts/ablate_billiards.py`.

