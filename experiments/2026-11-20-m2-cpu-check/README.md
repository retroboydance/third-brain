# m2-cpu-check: first M2 training run (CPU, reduced size)

**Run:** 1500 steps, batch 16 episodes × 8 steps (half the default batch), λ = 0.05, D = 64, residual MLP predictor, seed 0. On the sandbox CPU (2 cores, 3.4 steps/s). Eval: 64 held-out episodes (seed 12345).

**Hypothesis (M2):** one-step latent prediction + SIGReg on stage-1 frames gives latents where the agent's position is linearly decodable (R² > 0.9), with Gaussian-looking projections and isotropic covariance.

| check | step 500 | step 1500 | M2 target |
|---|---|---|---|
| position R² (x, y), linear probe | 0.94, 0.94 | **0.86**, 0.91 | > 0.9 |
| position R², 5-NN (nonlinear) probe | | **0.999**, 0.999 | |
| velocity R², two frames | 0.11 | 0.07 | |
| SIGReg, 2048 eval latents | 30.4 | 21.2 | < 2 × null (2.1) |
| covariance eigenvalues | [0.00, 4.7] | [0.00, 4.0] | [0.5, 2] |
| one-step prediction MSE / copy-last MSE | 0.049 / 0.146 | 0.025 / 0.186 | pred < copy ✅ |

**Conclusion: M2 criteria not met, and the reason is structural, not under-training.**

1. **Position is fully encoded, but not linearly.** 5-NN reads it at R² = 0.999. As SIGReg falls, linear R² *drops* (0.94 → 0.86). The latent dimensions are bumpy Fourier-like functions of position (`neurons.png`); the linear map of a position grid comes back tangled (`latent_map.png` (a), 6.6 px mean error).
2. **Linear decodability competes with Gaussianity, up to a hard ceiling.** Positions are ~uniform on the square, and a projection w·z that SIGReg makes Gaussian can correlate with a uniform x by at most √(3/π) (Stein's lemma; theory-notes §10). So **linear R² ≤ 3/π ≈ 0.955** for an exactly Gaussian direction: the M2 target (0.9) is reachable in principle but close to the ceiling, and it needs the encoder to put the specific shape Φ⁻¹(F(x)) along one direction. Measured: EP along the x-probe direction = 23 (Gaussian null 1.05; an exactly uniform variable gives 30), so this run is far from that ideal.
3. **Stage 1 has 2 degrees of freedom**, so z lies on a 2-D surface in ℝ⁶⁴; the covariance spectrum decays smoothly (~22 eigenvalues above 1) instead of being flat.
4. **For planning (M3): latent distance stops tracking physical distance beyond ≈ 0.15** (`distance.png`): ‖Δz‖² rises until the agent discs stop overlapping, then plateaus near 2D = 128 and even falls. A goal-distance cost would only "see" the goal from close by.

Caveats: reduced batch, 1500 steps, one seed, CPU. The full-size GPU run (`uv run python -m third_brain.train`) should be checked, but the ceiling in (2) and the distance plateau in (4) are not training-length effects.
