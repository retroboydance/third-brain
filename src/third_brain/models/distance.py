"""A learned step-counting distance on latents (theory-notes §11).

    d(z, z') = ‖φ(z) − φ(z')‖₂,   φ = MLP head on (frozen) encoder latents.

A norm of a difference is symmetric and satisfies the triangle inequality by
construction, so training only needs to enforce d ≤ 1 on observed one-step
transitions while pushing random pairs apart (losses/distance.py). §11's
theorem: the largest such d is the shortest-path step count. ℓ2 rather than ℓ∞:
ℓ∞ is flat in most directions, so descent stalls on ties (s11 check: 91% vs 100%).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import nnx

from third_brain.models.predictors.belief import mlp, run_mlp


class DistanceHead(nnx.Module):
    def __init__(self, latent_dim: int = 64, out_dim: int = 64, hidden: int = 256, depth: int = 2, *,
                 rngs: nnx.Rngs):
        self.layers = mlp((latent_dim, *([hidden] * depth), out_dim), rngs)

    def __call__(self, z: jax.Array) -> jax.Array:  # (..., D) -> (..., out_dim)
        return run_mlp(self.layers, z)


def pair_distance(phi_a: jax.Array, phi_b: jax.Array) -> jax.Array:
    """ℓ2 distance between embeddings (..., m) -> (...). The ε keeps the gradient finite at 0."""
    return jnp.sqrt(jnp.sum((phi_a - phi_b) ** 2, axis=-1) + 1e-8)
