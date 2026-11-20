"""Trajectory generation: lax.scan over time, vmap over episodes.

    rollout(key, params, policy, T)           -> obs (T+1, S, S, 3) uint8, actions (T, 2), gt (T+1, ...)
    rollout_batch(key, params, policy, T, n)  -> same with a leading (n,) axis
    generate(key, params, policy, n, T, chunk) -> yields batches of ≤ chunk episodes

gt[t] describes obs[t]; actions[t] takes obs[t] to obs[t+1].

Memory: one episode at T = 100 is 101 × 64 × 64 × 3 bytes = 1.24 MB, so 10k
episodes are 12.4 GB, more than an 8 GB GPU holds. `generate` makes them in
chunks; training draws fresh batches the same way.
"""

from __future__ import annotations

import functools
from typing import Any, Iterator

import jax
import jax.numpy as jnp

from third_brain.env import EnvParams, ground_truth, reset, step


@functools.partial(jax.jit, static_argnames=("params", "policy", "T"))
def rollout(key: jax.Array, params: EnvParams, policy: Any, T: int | None = None):
    T = params.episode_len if T is None else T
    k_reset, k_policy, k_loop = jax.random.split(key, 3)
    state0, obs0 = reset(k_reset, params)
    carry0 = policy.init(k_policy)

    def body(c, k):
        state, carry, obs = c
        k_act, k_step = jax.random.split(k)
        action, carry = policy.act(k_act, carry, obs, state)
        state, obs, info = step(k_step, state, action, params)
        return (state, carry, obs), (obs, action, info["gt"])

    _, (obs, actions, gt) = jax.lax.scan(body, (state0, carry0, obs0), jax.random.split(k_loop, T))
    obs = jnp.concatenate([obs0[None], obs], axis=0)  # (T+1, S, S, 3)
    gt = jax.tree.map(lambda g0, g: jnp.concatenate([g0[None], g], axis=0), ground_truth(state0), gt)  # (T+1, ...)
    return obs, actions, gt


@functools.partial(jax.jit, static_argnames=("params", "policy", "T", "n"))
def rollout_batch(key: jax.Array, params: EnvParams, policy: Any, T: int | None = None, n: int = 1):
    """n independent episodes. obs (n, T+1, S, S, 3), actions (n, T, 2), gt leaves (n, T+1, ...)."""
    return jax.vmap(lambda k: rollout(k, params, policy, T))(jax.random.split(key, n))


def generate(key: jax.Array, params: EnvParams, policy: Any, n: int, T: int | None = None,
             chunk: int = 1000) -> Iterator[tuple[jax.Array, jax.Array, Any]]:
    """Yield n episodes in chunks of ≤ chunk. Each chunk has its own key (fold_in),
    so the result doesn't depend on chunk boundaries' timing, only on (key, chunk)."""
    for i, start in enumerate(range(0, n, chunk)):
        yield rollout_batch(jax.random.fold_in(key, i), params, policy, T, min(chunk, n - start))
