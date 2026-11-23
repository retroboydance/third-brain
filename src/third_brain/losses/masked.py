"""Masked-patch JEPA loss (theory-notes §13).

For a batch of frames x (N, 64, 64, 3) and visibility v (N, P):

    z      = f(x)                 targets: every patch, full frame          (N, P, D)
    c      = f(x, v)              context: visible patches only             (N, P, D)
    μ, s   = g(c, v)              s = log σ²                                (N, P, D)

    L_pred  = Σ_{hidden} ‖μ − z‖² / D / #hidden       (MSE on hidden patches; no stop-gradient,
                                                        as LeJEPA: SIGReg prevents collapse)
    L_sigma = Σ_{hidden} mean_d ½ (s + r / e^s) / #hidden,  r = sg((μ − z)²)
    L       = (1 − λ) L_pred + λ SIGReg(z) + L_sigma

σ learns from the *stopped* residual r, so it is a calibrated readout of the predictor's error
and cannot move μ or the encoder: no new route to collapse (a likelihood loss on targets the
encoder controls would reward making the targets easy). Minimiser of ½(s + r e^{−s}) over s is
s = log r: σ² → the mean squared error at that patch.

SIGReg on the target grid, two ways (`sigreg_on`):
  "per_position": across the N frames at each patch position, averaged over positions. A
                  position embedding alone can't satisfy it: identical latents at a position
                  are a collapsed batch there. The spread must come from what is in the patch
                  (and around it).
  "pooled":       all N·P patch latents together.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from third_brain.losses.sigreg import SIGRegConfig, epps_pulley, sample_directions


def sigreg_per_position(key: jax.Array, z: jax.Array, cfg: SIGRegConfig = SIGRegConfig()) -> jax.Array:
    """z (N, P, D): same M directions at every position; Epps–Pulley across N per position.
    Returns the mean over positions and directions."""
    u = sample_directions(key, z.shape[-1], cfg.num_slices)  # (D, M)
    s = jnp.einsum("npd,dm->pnm", z, u)  # (P, N, M)
    return jax.vmap(lambda si: epps_pulley(si, cfg.t_max, cfg.n_points))(s).mean()


def sigreg_pooled(key: jax.Array, z: jax.Array, cfg: SIGRegConfig = SIGRegConfig()) -> jax.Array:
    u = sample_directions(key, z.shape[-1], cfg.num_slices)  # (D, M)
    return epps_pulley(z.reshape(-1, z.shape[-1]) @ u, cfg.t_max, cfg.n_points).mean()


def masked_losses(model, key: jax.Array, x: jax.Array, visible: jax.Array, lam: float, sigreg_on: str = "per_position",
                  cfg: SIGRegConfig = SIGRegConfig()) -> tuple[jax.Array, dict]:
    """model: MaskedJEPA; x (N, 64, 64, 3) float in [0, 1]; visible (N, P) bool."""
    z = model.encoder(x)  # (N, P, D)
    c = model.encoder(x, visible)  # (N, P, D)
    mu, logvar = model.predictor(c, visible)  # (N, P, D) each
    hidden = (~visible).astype(jnp.float32)  # (N, P)
    n_hidden = jnp.maximum(hidden.sum(), 1.0)
    sq = (mu - z) ** 2  # (N, P, D)
    l_pred = (sq.mean(-1) * hidden).sum() / n_hidden
    r = jax.lax.stop_gradient(sq)
    l_sigma = ((0.5 * (logvar + r * jnp.exp(-logvar))).mean(-1) * hidden).sum() / n_hidden
    sig = sigreg_per_position if sigreg_on == "per_position" else sigreg_pooled  # static
    l_sig = sig(key, z, cfg)
    loss = (1 - lam) * l_pred + lam * l_sig + l_sigma
    calib = ((jnp.exp(logvar) - r).mean(-1) * hidden).sum() / n_hidden  # E[σ²] − E[err²]; 0 when calibrated
    return loss, {"loss": loss, "pred": l_pred, "sigreg": l_sig, "sigma_nll": l_sigma, "sigma_bias": calib,
                  "z_std": z.std(0).mean()}
