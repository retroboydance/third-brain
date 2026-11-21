# k-trap-seeds

**Hypothesis:** multi-step prediction (larger K) and/or a smaller latent (D) give long-range geometry (latent distance tracking physical distance) without losing linear readout. See research-plan.md, Queue.

Steps 1500; dots move: billiard; cues [False] × dots [4] × λ [0.01] × K [1, 4] × D [64] × seeds [0, 1, 2, 3, 4]. `summary.png`.

| dots | cue | λ | K | D | seed | linear R² x / y | 5-NN R² | dots pos lin R² | dots vel lin R² | SIGReg | geo rank corr | range90 | 8-step / copy |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 0 | 0.01 | 1 | 64 | 0 | -0.25 / -0.17 | -0.529 | 0.13 | -0.09 | 16.33 | 0.32 | 0.28 | 0.774 |
| 4 | 0 | 0.01 | 1 | 64 | 1 | 0.97 / 0.97 | 0.999 | -0.17 | -0.10 | 22.56 | 0.13 | 0.18 | 0.117 |
| 4 | 0 | 0.01 | 1 | 64 | 2 | 0.74 / 0.70 | 0.978 | -0.10 | -0.10 | 23.97 | 0.33 | 0.23 | 0.421 |
| 4 | 0 | 0.01 | 1 | 64 | 3 | 0.91 / 0.91 | 0.998 | -0.15 | -0.10 | 19.92 | 0.18 | 0.23 | 0.181 |
| 4 | 0 | 0.01 | 1 | 64 | 4 | -0.25 / -0.16 | -0.532 | 0.13 | -0.09 | 16.44 | 0.33 | 0.58 | 0.773 |
| 4 | 0 | 0.01 | 4 | 64 | 0 | 1.00 / 1.00 | 0.999 | -0.14 | -0.08 | 40.19 | 0.33 | 0.28 | 0.024 |
| 4 | 0 | 0.01 | 4 | 64 | 1 | 0.99 / 1.00 | 0.999 | -0.14 | -0.08 | 45.36 | 0.34 | 0.28 | 0.026 |
| 4 | 0 | 0.01 | 4 | 64 | 2 | 0.99 / 0.99 | 0.999 | -0.14 | -0.08 | 41.86 | 0.35 | 0.28 | 0.026 |
| 4 | 0 | 0.01 | 4 | 64 | 3 | 0.99 / 0.99 | 0.999 | -0.15 | -0.07 | 38.70 | 0.33 | 0.28 | 0.026 |
| 4 | 0 | 0.01 | 4 | 64 | 4 | 0.99 / 0.99 | 0.999 | -0.14 | -0.08 | 43.53 | 0.35 | 0.28 | 0.029 |

References: linear encoder rank corr ≈ 0.99, range90 ≈ 0.63; hash-like ≈ 0.00, ≈ 0.08. SIGReg Gaussian null 1.05.

**Conclusion (5 seeds per K; billiard dots, no memory, λ = 0.01):**

| seed | K = 1 agent R² | K = 1 pred ÷ copy | K = 4 agent R² | K = 4 pred ÷ copy |
|---|---|---|---|---|
| 0 | −0.21 (trapped) | 0.98 | 1.00 | 0.081 |
| 1 | 0.97 | 0.10 | 1.00 | 0.085 |
| 2 | 0.72 (partly) | 0.43 | 0.99 | 0.085 |
| 3 | 0.91 | 0.17 | 0.99 | 0.088 |
| 4 | −0.20 (trapped) | 0.98 | 0.99 | 0.097 |

1. **K = 1 is a lottery:** 2/5 fully trapped, 1 partly, 2 escaped. **K = 4: 5/5 escaped**, with little spread across seeds (agent R² 0.99–1.00, 8-step error 0.024–0.029 × copy).
2. **Paired by seed:** every seed that went wrong at K = 1 (0, 2, 4) was fine at K = 4; never the reverse.
3. **K = 4 recovers from bad starts:** seed 4 at K = 4 read the agent at only 0.31 at step 200 (trapped K = 1 runs: 0.25–0.27) and still reached 0.99.
4. **Statistics:** 2/5 vs 0/5 alone is not significant (Fisher exact p ≈ 0.44); paired sign test over the 3 differing seeds p = 0.125 one-sided; the drop in cross-seed variance is the strongest signal. Consistent, well-supported evidence, not proof.
5. **Mechanism (consistent, not proven):** over K steps a dot moves K× as far, so slow latents that track unpredictable dots cost ≈ K² more under the K-step loss; the encoder drops them and keeps the agent.
6. **Reproducibility:** seeds 0–1 match `experiments/2026-11-21-k-trap` closely but not bit-for-bit (GPU reduction order). Use `XLA_FLAGS=--xla_gpu_deterministic_ops=true` for exact repeats.

**Decision:** default K = 4 (decisions.md).

