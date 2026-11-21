# M4 memory test

**Hypothesis:** billiard dots trap a memoryless model because their direction isn't visible in one frame; a belief state (P0) that sees consecutive frames escapes the trap: it keeps the agent, its predictor beats copying, and dot velocity becomes readable from the belief.

4 dots, λ = 0.01, K = 4, 1500 steps, seeds [0]. `curves.png`.

| variant | seed | agent lin R² | agent 5-NN R² | predictor ÷ copy | dots pos lin R² (z) | dots vel lin R² (b) | dots pos lin R² (b) | SIGReg |
|---|---|---|---|---|---|---|---|---|
| no memory, random dots | 0 | 1.00 | 1.00 | 0.078 | -0.13 | nan | nan | 36.3 |
| no memory, billiard dots | 0 | 1.00 | 1.00 | 0.080 | -0.15 | nan | nan | 38.8 |
| memory (P0), random dots | 0 | 1.00 | 1.00 | 0.083 | -0.14 | -0.08 | -0.15 | 34.4 |
| memory (P0), billiard dots | 0 | 1.00 | 1.00 | 0.089 | -0.16 | -0.10 | -0.15 | 37.4 |

**Conclusion:** (to fill in)
