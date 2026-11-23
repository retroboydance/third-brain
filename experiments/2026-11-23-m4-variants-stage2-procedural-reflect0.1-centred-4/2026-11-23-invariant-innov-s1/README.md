# invariant-innov-s1

**Hypothesis (M2):** an encoder trained only with one-step latent prediction + SIGReg on stage-1 frames learns latents from which the agent's position is linearly decodable (R² > 0.9), with Gaussian-looking 1-D projections and isotropic covariance.

| check | result |
|---|---|
| position linearly decodable (R² > 0.9, x and y) | ✅ |
| SIGReg < 2 × Gaussian null | ❌ |
| axis-aligned EP < 2 × null | ❌ |
| covariance eigenvalues in [0.5, 2] | ❌ |
| predictor beats copying the last latent | ✅ |

Position R² = (0.995, 0.996); velocity R² from one frame 0.02, from two frames 0.82. SIGReg 521.20 (Gaussian null 1.05), axis EP 549.47, covariance eigenvalues [0.00, 22.86], ‖z‖/√D = 1.865 ± 0.193. 5-NN position R² 0.998. Geometry: rank correlation of latent vs physical distance 0.47, latent distance reaches 90% of its plateau at 0.33 (a linear encoder: ≈ 0.63; a hash-like one: ≈ 0.08).

Note: stage-1 frames have 2 degrees of freedom, so z lies on a 2-D surface in ℝ^D. 'Gaussian' can only mean that 1-D projections and the covariance look like N(0, I), not the full distribution.

**Conclusion:** M2 criteria NOT all met; see table.
Plots: `uv run python scripts/viz/inspect_encoder.py experiments/2026-11-23-m4-variants-stage2-procedural-reflect0.1-centred-4/2026-11-23-invariant-innov-s1`
