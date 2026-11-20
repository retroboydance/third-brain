"""Prediction losses and the total LeJEPA-style loss.

    L_pred = mean ‖ẑ_{t+1} − z_{t+1}‖² / D        (one step; mean over batch, time and dimensions)
    L_pred = mean_k mean ‖ẑ_{t+k} − z_{t+k}‖² / D  (K-step open-loop, multistep_loss)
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


def multistep_predictions(predictor, z: jax.Array, actions: jax.Array, horizon: int) -> tuple[jax.Array, jax.Array]:
    """Open-loop K-step rollouts from every start that fits in the sequence.

        ẑ_{t+1} = h(z_t, a_t),  ẑ_{t+k} = h(ẑ_{t+k−1}, a_{t+k−1})   for k = 2..K

    z (B, T+1, D), actions (B, T, A), K = horizon ≤ T. Starts t = 0..T−K (S = T−K+1 of them).
    Returns predictions and targets, both (B, S, K, D); targets[:, t, k−1] = z_{t+k}.
    K is static, so the k-loop is unrolled (K ≤ ~16 keeps compile time small).
    """
    T = actions.shape[1]
    S = T - horizon + 1
    idx = jnp.arange(S)[:, None] + jnp.arange(horizon)[None, :]  # (S, K): action index for step k from start t
    a_win = actions[:, idx]  # (B, S, K, A)
    targets = z[:, idx + 1]  # (B, S, K, D)
    zc = z[:, :S]  # (B, S, D)
    preds = []
    for k in range(horizon):
        zc = predictor(zc, a_win[:, :, k])
        preds.append(zc)
    return jnp.stack(preds, axis=2), targets  # (B, S, K, D) each


def multistep_loss(predictor, z, actions, horizon: int, stop_grad_target: bool = False):
    """L_pred = mean over starts, k = 1..K and dims of ‖ẑ_{t+k} − z_{t+k}‖²
    (architecture.md). Returns (scalar, per-k loss (K,)). K = 1 equals prediction_loss."""
    preds, targets = multistep_predictions(predictor, z, actions, horizon)
    if stop_grad_target:
        targets = jax.lax.stop_gradient(targets)
    per_k = jnp.mean((preds - targets) ** 2, axis=(0, 1, 3))  # (K,)
    return per_k.mean(), per_k
