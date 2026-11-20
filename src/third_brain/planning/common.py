"""Shared pieces for the latent-space planners (CEM and MPPI).

The planners know nothing about the world model. They only need two pure
functions, which you write once (at module level or once at startup, not per
call: they are static arguments to `jax.jit`, so a new function object means a
recompile):

    rollout_fn(model, start, actions) -> latents
        model:   any pytree of parameters/state (e.g. `nnx.state(world_model)`)
        start:   any pytree (e.g. the current belief state b_t)
        actions: (H, A) one candidate action sequence
        returns: (H, D) predicted latents ẑ_{t+1}, ..., ẑ_{t+H}

    cost_fn(latents, actions, goal) -> ()   scalar, lower is better
        latents: (H, D), actions: (H, A), goal: any pytree (e.g. z_goal (D,))

Both are written for ONE sequence; the planners `vmap` them over samples.

See docs/planning.md for the maths and how to plug in the world model.
"""

from __future__ import annotations

from typing import Any, Callable

import jax
import jax.numpy as jnp

RolloutFn = Callable[[Any, Any, jax.Array], jax.Array]
CostFn = Callable[[jax.Array, jax.Array, Any], jax.Array]


def goal_cost(
    latents: jax.Array,
    actions: jax.Array,
    z_goal: jax.Array,
    running_weight: float = 1.0,
    action_weight: float = 0.0,
) -> jax.Array:
    """Distance-to-goal cost from architecture.md.

        C = ‖ẑ_H − z_goal‖²
            + running_weight · mean_{t<H} ‖ẑ_t − z_goal‖²
            + action_weight  · mean_t ‖a_t‖²

    The running term rewards getting close early (shorter paths) and gives
    the optimiser signal at intermediate steps. Fix the weights with
    `functools.partial(goal_cost, running_weight=...)` once, then pass that
    object as `cost_fn`.

    Scale: if ẑ and z_goal are both ~N(0, I_D) and independent,
    E‖ẑ − z_goal‖² = 2D. MPPI's temperature is in these units.
    """
    sq = jnp.sum((latents - z_goal) ** 2, axis=-1)  # (H,)
    horizon = sq.shape[0]  # static, so a Python max is fine
    terminal = sq[-1]
    running = jnp.sum(sq[:-1]) / max(horizon - 1, 1)
    effort = jnp.mean(jnp.sum(actions**2, axis=-1))
    return terminal + running_weight * running + action_weight * effort


def evaluate(
    rollout_fn: RolloutFn,
    cost_fn: CostFn,
    model: Any,
    start: Any,
    goal: Any,
    actions: jax.Array,  # (N, H, A)
) -> tuple[jax.Array, jax.Array]:
    """Roll out N candidate sequences and score them.

    Returns latents (N, H, D) and costs (N,).
    """
    latents = jax.vmap(rollout_fn, in_axes=(None, None, 0))(model, start, actions)  # (N, H, D)
    costs = jax.vmap(cost_fn, in_axes=(0, 0, None))(latents, actions, goal)  # (N,)
    return latents, costs


def sample_noise(key: jax.Array, shape: tuple[int, int, int], corr: float = 0.0) -> jax.Array:
    """Standard-normal exploration noise (N, H, A), optionally correlated in time.

    AR(1) along the horizon axis:

        ε_0 = ξ_0,    ε_t = ρ ε_{t-1} + √(1 − ρ²) ξ_t,    ξ_t ~ N(0, I)

    Each ε_t is still N(0, I) (variance ρ² + (1 − ρ²) = 1, by induction),
    but neighbouring steps point the same way, so a sample makes sustained
    moves instead of jittering. Corr(ε_s, ε_t) = ρ^|t−s|, so the noise summed
    over k steps has variance

        k + 2 Σ_{j=1}^{k−1} (k − j) ρ^j        (→ k (1 + ρ)/(1 − ρ) for large k)

    instead of k. ρ = 0 is i.i.d. noise. See docs/planning.md, "Exploration".
    """
    xi = jax.random.normal(key, shape)  # (N, H, A)
    if corr == 0.0:  # static float, so a Python `if` is fine
        return xi

    def body(prev, x):  # prev, x: (N, A)
        e = corr * prev + jnp.sqrt(1.0 - corr**2) * x
        return e, e

    _, rest = jax.lax.scan(body, xi[:, 0], jnp.swapaxes(xi[:, 1:], 0, 1))  # (H-1, N, A)
    return jnp.concatenate([xi[:, :1], jnp.swapaxes(rest, 0, 1)], axis=1)  # (N, H, A)


def shift_plan(actions: jax.Array, fill_value: float = 0.0) -> jax.Array:
    """Warm start for the next MPC step.

    After executing a_0, the remaining plan a_1..a_{H-1} is still a good
    guess. Shift it left by one and append `fill_value` at the end.

    (H, A) -> (H, A)
    """
    tail = jnp.full_like(actions[:1], fill_value)  # (1, A)
    return jnp.concatenate([actions[1:], tail], axis=0)
