"""Belief-state dynamics (architecture.md, "Why there are two latent variables").

A single frame can't show velocity, so the model carries a belief state b that
summarises the frames seen so far:

    filter   b_t     = g(b_{t−1}, z_t, a_{t−1})          b_{−1} = 0, a_{−1} = 0
    predict  ẑ_{t+1} = z_t + h(b_t, z_t, a_t)            (residual, as in M2's predictor)

Imagination (planning, open-loop rollouts) feeds predictions back in place of
observations: b̃ ← g(b̃, ẑ, a). With b ignored, `predict` is exactly M2's
residual MLP predictor, so "with vs without memory" is a clean comparison.

This file has P0 (g is an MLP; no distributional guarantee). P1–P3 (LRU,
selective, N(0, I)-preserving) share the same interface: update / predict / init.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import nnx


def mlp(dims: tuple[int, ...], rngs: nnx.Rngs) -> nnx.List:
    return nnx.List([nnx.Linear(dims[i], dims[i + 1], rngs=rngs) for i in range(len(dims) - 1)])


def run_mlp(layers, x):
    for layer in layers[:-1]:
        x = nnx.gelu(layer(x))
    return layers[-1](x)


class BeliefMLP(nnx.Module):
    """P0: b' = MLP_g([b, z, a]);  ẑ_next = z + MLP_h([b, z, a])."""

    def __init__(self, latent_dim: int = 64, action_dim: int = 2, belief_dim: int = 64, hidden: int = 256,
                 depth: int = 2, *, rngs: nnx.Rngs):
        inp = belief_dim + latent_dim + action_dim
        self.g = mlp((inp, *([hidden] * depth), belief_dim), rngs)
        self.h = mlp((inp, *([hidden] * depth), latent_dim), rngs)
        self.belief_dim = belief_dim

    def init(self, batch_shape: tuple[int, ...]) -> jax.Array:
        return jnp.zeros((*batch_shape, self.belief_dim))

    def update(self, b, z, a):
        return run_mlp(self.g, jnp.concatenate([b, z, a], axis=-1))

    def predict(self, b, z, a):
        return z + run_mlp(self.h, jnp.concatenate([b, z, a], axis=-1))


def filter_beliefs(dynamics, z: jax.Array, actions: jax.Array) -> jax.Array:
    """Run the filter over a sequence. z (B, T+1, D), actions (B, T, A) -> b (B, T+1, Db),
    b[:, t] having seen z_0..z_t. lax.scan over time via split/merge (works inside grad)."""
    graphdef, state = nnx.split(dynamics)
    a_prev = jnp.concatenate([jnp.zeros_like(actions[:, :1]), actions], axis=1)  # (B, T+1, A): a_{t−1}

    def body(b, inp):
        z_t, a_t = inp
        b = nnx.merge(graphdef, state).update(b, z_t, a_t)
        return b, b

    b0 = dynamics.init(z.shape[:1])
    _, bs = jax.lax.scan(body, b0, (jnp.swapaxes(z, 0, 1), jnp.swapaxes(a_prev, 0, 1)))
    return jnp.swapaxes(bs, 0, 1)


def belief_multistep(dynamics, z: jax.Array, b: jax.Array, actions: jax.Array, horizon: int):
    """Open-loop K-step rollouts from every start t = 0..T−K, starting from the filtered (b_t, z_t).
    Returns predictions and targets (B, S, K, D); targets[:, t, k−1] = z_{t+k}."""
    T = actions.shape[1]
    S = T - horizon + 1
    idx = jnp.arange(S)[:, None] + jnp.arange(horizon)[None, :]  # (S, K)
    a_win = actions[:, idx]  # (B, S, K, A)
    targets = z[:, idx + 1]  # (B, S, K, D)
    zc, bc = z[:, :S], b[:, :S]
    preds = []
    for k in range(horizon):  # static, unrolled
        zc = dynamics.predict(bc, zc, a_win[:, :, k])
        bc = dynamics.update(bc, zc, a_win[:, :, k])  # imagination: the prediction stands in for z
        preds.append(zc)
    return jnp.stack(preds, axis=2), targets


def belief_multistep_loss(dynamics, z, actions, horizon: int, stop_grad_target: bool = False):
    """Filter, then K-step open-loop error from every start. Returns (scalar, per-k (K,))."""
    b = filter_beliefs(dynamics, z, actions)
    preds, targets = belief_multistep(dynamics, z, b, actions, horizon)
    if stop_grad_target:
        targets = jax.lax.stop_gradient(targets)
    per_k = jnp.mean((preds - targets) ** 2, axis=(0, 1, 3))
    return per_k.mean(), per_k
