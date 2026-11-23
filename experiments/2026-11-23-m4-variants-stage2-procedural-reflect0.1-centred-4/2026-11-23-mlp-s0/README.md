# mlp-s0

**Hypothesis (M2):** an encoder trained only with one-step latent prediction + SIGReg on stage-1 frames learns latents from which the agent's position is linearly decodable (R² > 0.9), with Gaussian-looking 1-D projections and isotropic covariance.

| check | result |
|---|---|
| position linearly decodable (R² > 0.9, x and y) | ✅ |
| SIGReg < 2 × Gaussian null | ❌ |
| axis-aligned EP < 2 × null | ❌ |
| covariance eigenvalues in [0.5, 2] | ❌ |
| predictor beats copying the last latent | ✅ |

Position R² = (0.993, 0.990); velocity R² from one frame -0.02, from two frames 0.93. SIGReg 3382.14 (Gaussian null 1.05), axis EP 3669.50, covariance eigenvalues [0.00, 86.24], ‖z‖/√D = 9.275 ± 0.245. 5-NN position R² 0.997. Geometry: rank correlation of latent vs physical distance 0.98, latent distance reaches 90% of its plateau at 0.58 (a linear encoder: ≈ 0.63; a hash-like one: ≈ 0.08).

Note: stage-1 frames have 2 degrees of freedom, so z lies on a 2-D surface in ℝ^D. 'Gaussian' can only mean that 1-D projections and the covariance look like N(0, I), not the full distribution.

**Conclusion:** M2 criteria NOT all met; see table.
Plots: `uv run python scripts/viz/inspect_encoder.py experiments/2026-11-23-m4-variants-stage2-procedural-reflect0.1-centred-4/2026-11-23-mlp-s0`
