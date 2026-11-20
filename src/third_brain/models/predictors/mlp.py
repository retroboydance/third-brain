"""P0 one-step predictor (architecture.md, P0 without a belief state):

    residual=True  (default)  ẑ_{t+1} = z_t + MLP([z_t, a_t])
    residual=False            ẑ_{t+1} = MLP([z_t, a_t])

Residual by default: the agent moves ≤ 0.05 per step, so z_{t+1} ≈ z_t and the
MLP only has to learn the change. Without it, after 100 training steps the
predictor was worse than simply copying z_t (eval MSE 0.125 vs 0.060).

M2 uses it directly on observation latents. M4 adds the belief recurrence g and
the variants P1–P3; the prediction head h stays an MLP for all of them.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import nnx


class MLPPredictor(nnx.Module):
    def __init__(self, latent_dim: int = 64, action_dim: int = 2, hidden: int = 256, depth: int = 2,
                 residual: bool = True, *, rngs: nnx.Rngs):
        self.residual = residual
        dims = (latent_dim + action_dim, *([hidden] * depth))
        self.layers = nnx.List([nnx.Linear(dims[i], dims[i + 1], rngs=rngs) for i in range(depth)])
        self.out = nnx.Linear(hidden, latent_dim, rngs=rngs)

    def __call__(self, z: jax.Array, a: jax.Array) -> jax.Array:
        """z (..., D), a (..., A) -> ẑ_next (..., D)."""
        h = jnp.concatenate([z, a], axis=-1)
        for layer in self.layers:
            h = nnx.gelu(layer(h))
        delta = self.out(h)
        return z + delta if self.residual else delta
