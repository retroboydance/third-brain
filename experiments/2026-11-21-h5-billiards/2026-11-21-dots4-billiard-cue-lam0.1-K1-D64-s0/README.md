# dots4-billiard-cue-lam0.1-K1-D64-s0

**Hypothesis (M2):** an encoder trained only with one-step latent prediction + SIGReg on stage-1 frames learns latents from which the agent's position is linearly decodable (R² > 0.9), with Gaussian-looking 1-D projections and isotropic covariance.

| check | result |
|---|---|
| position linearly decodable (R² > 0.9, x and y) | ❌ |
| SIGReg < 2 × Gaussian null | ❌ |
| axis-aligned EP < 2 × null | ❌ |
| covariance eigenvalues in [0.5, 2] | ❌ |
| predictor beats copying the last latent | ✅ |

Position R² = (-0.263, -0.158); velocity R² from one frame -0.09, from two frames -0.12. SIGReg 4.30 (Gaussian null 1.05), axis EP 4.01, covariance eigenvalues [0.28, 1.62], ‖z‖/√D = 0.980 ± 0.138. 5-NN position R² -0.393. Geometry: rank correlation of latent vs physical distance 0.10, latent distance reaches 90% of its plateau at 0.12 (a linear encoder: ≈ 0.63; a hash-like one: ≈ 0.08).

Note: stage-1 frames have 2 degrees of freedom, so z lies on a 2-D surface in ℝ^D. 'Gaussian' can only mean that 1-D projections and the covariance look like N(0, I), not the full distribution.

**Conclusion:** M2 criteria NOT all met; see table.
Plots: `uv run python scripts/viz/inspect_encoder.py experiments/2026-11-21-h5-billiards/2026-11-21-dots4-billiard-cue-lam0.1-K1-D64-s0`
