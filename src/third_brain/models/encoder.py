"""Encoder f_θ: 64×64 RGB frame -> z ∈ ℝ^D (architecture.md).

4 conv layers, kernel 4, stride 2 (64 → 32 → 16 → 8 → 4), channels 32 → 64 →
128 → 128, ReLU; flatten 4·4·128 = 2048; linear -> D. No normalisation on the
output: SIGReg sets the scale.

Written against Flax 0.12.12 NNX (checked: nnx.Conv / nnx.Linear take `rngs=`).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import nnx


class Encoder(nnx.Module):
    def __init__(self, latent_dim: int = 64, channels: tuple[int, ...] = (32, 64, 128, 128), image_size: int = 64,
                 *, rngs: nnx.Rngs):
        chans = (3, *channels)
        self.convs = nnx.List([nnx.Conv(chans[i], chans[i + 1], (4, 4), strides=2, padding="SAME", rngs=rngs)
                               for i in range(len(channels))])
        side = image_size // 2 ** len(channels)
        self.head = nnx.Linear(side * side * channels[-1], latent_dim, rngs=rngs)
        self.latent_dim = latent_dim

    def __call__(self, x: jax.Array) -> jax.Array:
        """x: (..., 64, 64, 3) float32 in [0, 1] -> (..., D)."""
        lead = x.shape[:-3]
        h = x.reshape(-1, *x.shape[-3:])  # (N, 64, 64, 3)
        for conv in self.convs:
            h = nnx.relu(conv(h))  # (N, 32, 32, 32) ... (N, 4, 4, 128)
        z = self.head(h.reshape(h.shape[0], -1))  # (N, D)
        return z.reshape(*lead, self.latent_dim)


def encode_uint8(encoder: Encoder, obs: jax.Array) -> jax.Array:
    """uint8 frames (..., 64, 64, 3) -> latents (..., D). Converts at the model boundary."""
    return encoder(obs.astype(jnp.float32) / 255.0)
