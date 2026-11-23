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
    """φ: z -> embedding. asym=True (theory-notes §12) adds ψ, and the distance becomes the
    quasimetric d(x, y) = ‖φ(x) − φ(y)‖ + max_i relu(ψ_i(x) − ψ_i(y)) (embedding = [φ, ψ])."""

    def __init__(self, latent_dim: int = 64, out_dim: int = 64, hidden: int = 256, depth: int = 2, *,
                 asym: bool = False, rngs: nnx.Rngs):
        self.asym = asym
        self.out_dim = out_dim
        self.layers = mlp((latent_dim, *([hidden] * depth), out_dim * (2 if asym else 1)), rngs)

    def __call__(self, z: jax.Array) -> jax.Array:  # (..., D) -> (..., out_dim) or (..., 2·out_dim)
        return run_mlp(self.layers, z)

    def distance(self, ea: jax.Array, eb: jax.Array) -> jax.Array:
        """d(a → b) from embeddings (..., ·) -> (...)."""
        if not self.asym:
            return pair_distance(ea, eb)
        m = self.out_dim
        sym = pair_distance(ea[..., :m], eb[..., :m])
        return sym + jnp.max(jax.nn.relu(ea[..., m:] - eb[..., m:]), axis=-1)


def pair_distance(phi_a: jax.Array, phi_b: jax.Array) -> jax.Array:
    """ℓ2 distance between embeddings (..., m) -> (...). The ε keeps the gradient finite at 0."""
    return jnp.sqrt(jnp.sum((phi_a - phi_b) ** 2, axis=-1) + 1e-8)


class MaxHead(nnx.Module):
    """d(x, y) = max(d_a(x, y), d_b(x, y)) for two trained heads (e.g. symmetric and asymmetric).

    Why the max (theory-notes §12): every distance trained to be ≤ 1 per observed step and to satisfy
    the triangle inequality is ≤ the true directed step count d_G. The symmetric head is such a
    distance too (undirected steps ≤ directed steps). The maximum of two quasimetrics is a
    quasimetric, still ≤ 1 per step, so still ≤ d_G: a tighter lower bound than either."""

    def __init__(self, a: DistanceHead, b: DistanceHead):
        self.a, self.b = a, b
        self.split_at = a.out_dim * (2 if a.asym else 1)

    def __call__(self, z: jax.Array) -> jax.Array:
        return jnp.concatenate([self.a(z), self.b(z)], axis=-1)

    def distance(self, ea: jax.Array, eb: jax.Array) -> jax.Array:
        k = self.split_at
        return jnp.maximum(self.a.distance(ea[..., :k], eb[..., :k]), self.b.distance(ea[..., k:], eb[..., k:]))


class LayoutDistanceHead(nnx.Module):
    """Distance conditioned on the layout, read from a real frame (procedural mazes).

        e = CNN(frame)                       layout embedding, from the current real observation
        d(x, y | e) = ‖φ([z_x, e]) − φ([z_y, e])‖₂

    The world model's latent z need not carry the walls (its encoder mostly drops them:
    experiments/2026-11-23-layout-probe-2); the layout comes from the frame, which the planner
    always has, and stays fixed within an episode, so it applies to every imagined state too.
    The CNN is trained by the distance objective, which needs the walls."""

    layout_cond = True

    def __init__(self, latent_dim: int = 64, out_dim: int = 64, hidden: int = 256, depth: int = 2, layout_dim: int = 64,
                 channels: tuple[int, ...] = (16, 32, 64, 64), *, rngs: nnx.Rngs):
        from third_brain.models.encoder import Encoder

        self.layout_enc = Encoder(layout_dim, channels, rngs=rngs)
        self.layers = mlp((latent_dim + layout_dim, *([hidden] * depth), out_dim), rngs)
        # Start with short distances (edges ≪ 1): otherwise the first steps violate d ≤ 1 everywhere, dual ascent
        # drives μ up and the pair term stalls (seen in a CPU check: μ ≈ 1100, pair distance stuck near 1).
        self.layers[-1].kernel.value = 0.1 * self.layers[-1].kernel.value
        self.asym, self.out_dim = False, out_dim

    def layout(self, frame: jax.Array) -> jax.Array:  # uint8 (..., 64, 64, 3) -> (..., layout_dim)
        return self.layout_enc(frame.astype(jnp.float32) / 255.0)

    def __call__(self, z: jax.Array, e: jax.Array) -> jax.Array:  # (..., D), (..., layout_dim) broadcastable
        e = jnp.broadcast_to(e, (*z.shape[:-1], e.shape[-1]))
        return run_mlp(self.layers, jnp.concatenate([z, e], axis=-1))

    def distance(self, ea: jax.Array, eb: jax.Array) -> jax.Array:
        return pair_distance(ea, eb)
