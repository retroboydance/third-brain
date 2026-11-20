"""Model Predictive Path Integral (MPPI) planner.

Where CEM keeps the K best samples and discards the rest, MPPI averages ALL
samples, weighted by a softmax of their cost:

    a⁽ⁿ⁾ = clip(μ + σ ε⁽ⁿ⁾),   ε⁽ⁿ⁾ ~ N(0, I)                   (N, H, A)
    w⁽ⁿ⁾ = exp(−(c⁽ⁿ⁾ − min c) / λ) / Σ_m exp(−(c⁽ᵐ⁾ − min c) / λ)
    μ   ← Σ_n w⁽ⁿ⁾ a⁽ⁿ⁾

λ (temperature) sets how greedy the average is:
    λ → 0   all weight on the single best sample
    λ → ∞   plain mean of all samples (ignores cost)

normalize_costs=True (default) divides (c − min c) by std(c) before the
softmax, so λ has no units. Textbook MPPI (False) uses raw cost units, and a
fixed λ then gets less greedy as the plan improves and the costs bunch up,
which stalls refinement. See docs/planning.md §MPPI for the numbers.

Classic MPPI does ONE update per control step (n_iters=1) and relies on the
warm start (shift_plan) to improve the plan over time. n_iters > 1 refines
within a step. σ stays fixed (unlike CEM). See docs/planning.md.
"""

from __future__ import annotations

import dataclasses
import functools
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp

from third_brain.planning.common import CostFn, RolloutFn, evaluate


@dataclasses.dataclass(frozen=True)
class MPPIConfig:
    horizon: int = 16  # H
    action_dim: int = 2  # A
    n_samples: int = 256  # N
    n_iters: int = 1  # updates per planning call
    noise_std: float = 0.3  # σ, fixed
    temperature: float = 0.1  # λ; unitless if normalize_costs, else in cost units
    normalize_costs: bool = True  # divide cost gaps by std(c) before the softmax
    action_low: float = -1.0
    action_high: float = 1.0


class MPPIInfo(NamedTuple):
    best_actions: jax.Array  # (H, A) cheapest sample in the last iteration
    best_cost: jax.Array  # ()
    mean_cost: jax.Array  # (n_iters,) weighted mean cost per iteration
    ess: jax.Array  # (n_iters,) effective sample size 1/Σw², in [1, N]


@functools.partial(jax.jit, static_argnames=("cfg", "rollout_fn", "cost_fn"))
def mppi_plan(
    key: jax.Array,
    cfg: MPPIConfig,
    rollout_fn: RolloutFn,
    cost_fn: CostFn,
    model: Any,
    start: Any,
    goal: Any,
    init_mean: jax.Array | None = None,  # (H, A); e.g. shift_plan(previous plan)
) -> tuple[jax.Array, MPPIInfo]:
    """Plan an action sequence. Returns (actions (H, A), info).

    Tuning λ: watch info.ess. ESS near 1 means λ is too small (greedy, noisy);
    ESS near N means λ is too large (the cost barely matters). Aim for roughly
    5–30% of N. With normalize_costs, λ ≈ 0.1–0.3 is a good start.
    """
    shape = (cfg.horizon, cfg.action_dim)
    mean = jnp.zeros(shape) if init_mean is None else init_mean  # (H, A)

    def iteration(mean, key):
        eps = jax.random.normal(key, (cfg.n_samples, *shape))  # (N, H, A)
        actions = jnp.clip(mean + cfg.noise_std * eps, cfg.action_low, cfg.action_high)  # (N, H, A)
        _, costs = evaluate(rollout_fn, cost_fn, model, start, goal, actions)  # (N,)

        # Subtracting min c doesn't change the softmax but avoids exp overflow.
        gaps = costs - costs.min()  # (N,) all ≥ 0
        if cfg.normalize_costs:  # static config flag, so a Python `if` is fine
            gaps = gaps / (costs.std() + 1e-8)
        w = jax.nn.softmax(-gaps / cfg.temperature)  # (N,)
        new_mean = jnp.einsum("n,nha->ha", w, actions)  # (H, A)

        i = jnp.argmin(costs)
        out = (actions[i], costs[i], jnp.sum(w * costs), 1.0 / jnp.sum(w**2))
        return new_mean, out

    keys = jax.random.split(key, cfg.n_iters)
    mean, (best, best_cost, mean_cost, ess) = jax.lax.scan(iteration, mean, keys)

    info = MPPIInfo(best_actions=best[-1], best_cost=best_cost[-1], mean_cost=mean_cost, ess=ess)
    return mean, info
