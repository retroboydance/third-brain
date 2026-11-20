"""Cross-Entropy Method (CEM) planner over action sequences.

One planning call:

    for i in 1..n_iters:
        sample N sequences   a⁽ⁿ⁾ = clip(μ + σ ⊙ ε⁽ⁿ⁾),  ε⁽ⁿ⁾ ~ N(0, I)    (N, H, A)
        roll out and score   c⁽ⁿ⁾ = cost(rollout(a⁽ⁿ⁾))                       (N,)
        keep the K cheapest  ("elites")
        refit                μ ← mean(elites),  σ ← std(elites)    (smoothed, σ ≥ min_std)
    return μ

μ and σ are per time step and per action dimension, shape (H, A): a diagonal
Gaussian over whole sequences. See docs/planning.md.
"""

from __future__ import annotations

import dataclasses
import functools
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp

from third_brain.planning.common import CostFn, RolloutFn, evaluate


@dataclasses.dataclass(frozen=True)
class CEMConfig:
    horizon: int = 16  # H: steps planned ahead
    action_dim: int = 2  # A
    n_samples: int = 256  # N: candidates per iteration
    n_elites: int = 32  # K: how many of the best are refitted to
    n_iters: int = 5  # refits per planning call
    init_std: float = 0.5  # σ at the start of each call
    min_std: float = 0.05  # floor on σ, keeps some exploration
    momentum: float = 0.1  # weight on the OLD μ, σ when refitting (0 = no smoothing)
    action_low: float = -1.0
    action_high: float = 1.0


class CEMInfo(NamedTuple):
    mean: jax.Array  # (H, A) final μ
    std: jax.Array  # (H, A) final σ
    best_actions: jax.Array  # (H, A) cheapest single sample seen in any iteration
    best_cost: jax.Array  # ()
    elite_cost: jax.Array  # (n_iters,) mean elite cost per iteration; should fall


@functools.partial(jax.jit, static_argnames=("cfg", "rollout_fn", "cost_fn"))
def cem_plan(
    key: jax.Array,
    cfg: CEMConfig,
    rollout_fn: RolloutFn,
    cost_fn: CostFn,
    model: Any,
    start: Any,
    goal: Any,
    init_mean: jax.Array | None = None,  # (H, A); e.g. shift_plan(previous plan)
) -> tuple[jax.Array, CEMInfo]:
    """Plan an action sequence. Returns (actions (H, A), info).

    `actions` is the final mean μ, clipped to the bounds. In MPC, execute
    actions[0], then call again next step with init_mean=shift_plan(actions).
    """
    shape = (cfg.horizon, cfg.action_dim)
    mean = jnp.zeros(shape) if init_mean is None else init_mean  # (H, A)
    std = jnp.full(shape, cfg.init_std)  # (H, A)

    def iteration(carry, key):
        mean, std = carry
        eps = jax.random.normal(key, (cfg.n_samples, *shape))  # (N, H, A)
        actions = jnp.clip(mean + std * eps, cfg.action_low, cfg.action_high)  # (N, H, A)
        _, costs = evaluate(rollout_fn, cost_fn, model, start, goal, actions)  # (N,)

        # top_k finds the largest, so negate costs to get the cheapest.
        neg_elite_costs, idx = jax.lax.top_k(-costs, cfg.n_elites)  # (K,), (K,)
        elites = actions[idx]  # (K, H, A)

        m = cfg.momentum
        new_mean = m * mean + (1 - m) * elites.mean(axis=0)  # (H, A)
        new_std = m * std + (1 - m) * elites.std(axis=0)  # (H, A)
        new_std = jnp.maximum(new_std, cfg.min_std)

        out = (elites[0], -neg_elite_costs[0], -neg_elite_costs.mean())
        return (new_mean, new_std), out

    keys = jax.random.split(key, cfg.n_iters)
    (mean, std), (best_per_iter, best_cost_per_iter, elite_cost) = jax.lax.scan(
        iteration, (mean, std), keys
    )  # best_per_iter (n_iters, H, A)

    i_best = jnp.argmin(best_cost_per_iter)
    info = CEMInfo(
        mean=mean,
        std=std,
        best_actions=best_per_iter[i_best],
        best_cost=best_cost_per_iter[i_best],
        elite_cost=elite_cost,
    )
    return jnp.clip(mean, cfg.action_low, cfg.action_high), info
