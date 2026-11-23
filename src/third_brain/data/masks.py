"""Patch masks for masked-patch JEPA training (theory-notes §13).

Two dials:
  ratio  fraction of the P patches hidden; exact (round(ratio · P) patches), and drawn per frame
         uniformly from [ratio_lo, ratio_hi] when a range is given.
  scale  how blob-like the hidden region is, in patches. 0: independent random patches (like
         MAE's random masking); 1–2: contiguous blocks (like I-JEPA / V-JEPA's block masks).

How: draw white noise on the g × g patch grid, smooth it with a Gaussian kernel of width
`scale` (separable: K n Kᵀ), and hide the patches with the k highest values. Smoothing makes
neighbouring patches rank together, so the hidden set comes in blobs, while the count stays
exactly k whatever the scale.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp


def smoothing_matrix(g: int, scale: float) -> jax.Array:
    """(g, g) row-normalised Gaussian kernel; identity when scale = 0."""
    if scale <= 0:  # static
        return jnp.eye(g)
    i = jnp.arange(g)
    k = jnp.exp(-0.5 * ((i[:, None] - i[None, :]) / scale) ** 2)  # (g, g)
    return k / k.sum(1, keepdims=True)


def hidden_mask(key: jax.Array, grid: int, ratio: jax.Array | float, scale: float = 1.0) -> jax.Array:
    """(grid², ) bool, True = hidden. Exactly round(ratio · grid²) patches hidden."""
    P = grid * grid
    K = smoothing_matrix(grid, scale)
    field = (K @ jax.random.normal(key, (grid, grid)) @ K.T).reshape(P)  # (P,)
    rank = jnp.argsort(jnp.argsort(-field))  # 0 = highest
    k = jnp.round(jnp.asarray(ratio) * P).astype(jnp.int32)
    return rank < k


def batch_visible(key: jax.Array, n: int, grid: int, ratio_lo: float, ratio_hi: float, scale: float = 1.0) -> jax.Array:
    """(n, grid²) bool, True = visible. Ratio per frame ~ U[ratio_lo, ratio_hi]."""
    k_ratio, k_mask = jax.random.split(key)
    ratios = jax.random.uniform(k_ratio, (n,), minval=ratio_lo, maxval=ratio_hi)  # (n,)
    hidden = jax.vmap(lambda k, r: hidden_mask(k, grid, r, scale))(jax.random.split(k_mask, n), ratios)  # (n, P)
    return ~hidden
