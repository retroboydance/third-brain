# M4 variants: drift in imagination (H1)

**Hypothesis (H1):** an N(0, I)-preserving recurrence (P3) drifts less from N(0, I) over long open-loop imagination, and has lower long-horizon error, than an unconstrained MLP recurrence (P0). The innovation input should help P3 when latents are temporally correlated (theory-notes §5).

Caveat: P3's guarantee is for the belief b given N(0, I) inputs. In imagination its input is the predicted ẑ from a residual head, so ẑ can drift and pull b̃ with it; compare the ẑ and b̃ norm columns.

Stage 1, 0 dots, λ = 0.01, K = 4, 3000 steps, seeds [0]. Drift: 4 filtered frames, then 64 imagined steps. Real-latent SIGReg at the same N: 11.9. `drift.png`.

| model | seed | agent lin R² | 1-step ÷ copy | 16-step ÷ copy | 64-step ÷ copy | SIGReg @64 | ‖ẑ‖/√D @64 | ‖b̃‖/√D_b @64 | agent pos from b | learned β | learned ρ |
|---|---|---|---|---|---|---|---|---|---|---|---|
| none | 0 | 1.00 | 0.037 | 0.029 | 0.866 | 10.7 | 1.18 | nan | nan | nan | nan |
| mlp | 0 | 1.00 | 0.035 | 0.022 | 0.652 | 7.5 | 1.14 | 0.42 | 0.98 | nan | nan |
| lru | 0 | 1.00 | 0.052 | 0.058 | 3.893 | 22.1 | 1.50 | 0.88 | 0.84 | nan | nan |
| selective | 0 | 1.00 | 0.038 | 0.040 | 1.439 | 18.3 | 1.36 | 0.54 | 0.91 | nan | nan |
| invariant | 0 | 1.00 | 0.198 | 0.194 | 2.510 | 117.8 | 1.95 | 6.02 | 0.74 | 0.071 | nan |
| invariant-innov | 0 | 1.00 | 0.040 | 0.037 | 0.546 | 7.4 | 1.02 | 0.82 | 0.95 | 0.148 | 0.895 |
| invariant-sel | 0 | 1.00 | 0.160 | 0.177 | 2.386 | 102.4 | 1.87 | 4.77 | 0.77 | nan | nan |

**Conclusion (one seed): H1 as first stated fails; H1 with the theory-notes §5 fix holds on this run.**

| model | 64-step error ÷ copy | ‖ẑ‖/√D @64 | imagined ‖b̃‖/√D_b, k = 1 → 64 | 1-step ÷ copy |
|---|---|---|---|---|
| none (memoryless) | 0.87 | 1.18 | – | 0.037 |
| P0 mlp | 0.65 | 1.14 | 0.40 → 0.42 | 0.035 |
| P1 lru | 3.89 | 1.50 | 0.34 → 0.88 | 0.052 |
| P2 selective | 1.44 | 1.36 | 0.26 → 0.54 | 0.038 |
| **P3 invariant (z input)** | **2.51** | **1.95** | **3.13 → 6.02** | **0.198** |
| **P3 + innovation** | **0.55** | **1.02** | **0.74 → 0.82** | 0.040 |
| P3-sel | 2.39 | 1.87 | 2.55 → 4.77 | 0.160 |

1. **Plain P3 is the worst of the belief models**, and theory-notes §5 says why: real latents are strongly correlated in time (lag-1 autocorrelation ρ = 0.946), and with the learned β = 0.071 the §5 formula predicts the belief norm inflates to ≈ 4.65 (R ≈ I). Measured while filtering real frames: **4.32** (rotations reduce it slightly). Inflated beliefs then make even one-step prediction 5× worse than P0. P3-sel fails the same way.
2. **P3 with the innovation input is the best model on every long-horizon measure**: lowest 64-step error (0.55 × copy vs 0.65 for P0, 0.87 memoryless), imagined latents at the right scale (‖ẑ‖/√D 1.02 vs 1.14–1.95), the flattest imagined belief (0.74 → 0.82), and one-step error as good as the best (0.040). Learned ρ = 0.895 (empirical 0.941), β = 0.148.
3. **LRU and selective drift most at 64 steps** (3.9× and 1.4× copy), despite good short-horizon error.
4. Imagined SIGReg is not very discriminating here (7–22 for most models vs 11 for real latents at the same N ≈ 576; plain P3/P3-sel reach 100+). The norm and error columns carry the result.

**Superseded on accuracy by the 5-seed run (`experiments/2026-11-21-m4-variants-2`): P3 + innovation's error advantage holds only at 64 steps and isn't significant; P0 is ≈ 2× better at 16–32 steps. The stability and P3-failure findings hold.**

**Caveats:** one seed; P3-innovation vs P0 is a 16% gap at 64 steps — needs seeds before it's a claim. Stage 1 only (no hidden state worth remembering). The innovation's learned ρ (0.895) is below the empirical 0.94, so whitening is partial (belief norm 0.75, not 1).

