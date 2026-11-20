"""Prediction loss and the total LeJEPA-style loss.

    L_pred = mean ‖ẑ_{t+1} − z_{t+1}‖² / D        (mean over batch, time and dimensions)
    L      = (1 − λ) · L_pred + λ · SIGReg(z)        (LeJEPA pseudocode form, λ = 0.05)

The paper's Eq. 9 writes L_pred + λ·SIGReg instead; the two differ by a
rescaling of λ and the learning rate (decisions.md).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp


def prediction_loss(z_pred: jax.Array, z_target: jax.Array, stop_grad_target: bool = False) -> jax.Array:
    """Mean squared error over all axes. stop_grad_target=False is LeJEPA's default (no
    stop-gradient: SIGReg prevents collapse); True is the ablation."""
    if stop_grad_target:  # static flag
        z_target = jax.lax.stop_gradient(z_target)
    return jnp.mean((z_pred - z_target) ** 2)


def total_loss(l_pred: jax.Array, l_sigreg: jax.Array, lam: float) -> jax.Array:
    return (1.0 - lam) * l_pred + lam * l_sigreg
