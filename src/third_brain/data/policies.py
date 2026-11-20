"""Data-collection policies.

A policy is a frozen (hashable, so jit-static) object with two pure methods:

    init(key) -> carry
    act(key, carry, obs, state) -> (action (A,), carry)

`state` is passed so scripted policies can use ground truth; random policies
ignore it. Data collection is not training, so this doesn't break the
"ground truth for evaluation only" rule, but a *learned* policy must use only obs.
"""

from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp


@dataclasses.dataclass(frozen=True)
class OUPolicy:
    """Temporally correlated random actions: a discrete Ornstein–Uhlenbeck (AR(1)) process.

        u_{t+1} = ρ u_t + σ √(1 − ρ²) ξ_t,   ξ_t ~ N(0, I),   u_0 ~ N(0, σ² I)
        a_t = clip(u_t, −1, 1), or with probability p_iid a fresh Uniform[−1, 1]² action

    u is stationary with std σ and lag-k correlation ρ^k, so the agent moves in
    sustained strokes (≈ 1/(1 − ρ) steps) rather than jittering in place: the
    same reason the planner uses correlated noise (docs/planning.md).

    reflect=True: when the agent touches the arena edge and u pushes outward,
    that component of u flips sign. Without it the agent spends ~47% of frames
    pinned at an edge, pushing uselessly (measured; docs/environment-spec.md).
    Arena edges only; interior walls (stage 2) will need the same treatment.
    """

    rho: float = 0.9
    sigma: float = 0.6
    p_iid: float = 0.1
    reflect: bool = True  # flip the push component when the agent touches the arena edge
    r_agent: float = 0.05  # used only by `reflect`; must match EnvParams.r_agent
    action_dim: int = 2

    def init(self, key: jax.Array) -> jax.Array:
        return self.sigma * jax.random.normal(key, (self.action_dim,))

    def act(self, key, carry, obs, state):
        del obs
        k_noise, k_mix, k_iid = jax.random.split(key, 3)
        if self.reflect:  # static flag
            # At an edge, an outward push does nothing for many steps (the OU state changes slowly),
            # so the agent sits pinned there. Reflect the pushing component instead, like a ball.
            p = state.agent_pos
            low = (p <= self.r_agent + 1e-4) & (carry < 0)
            high = (p >= 1 - self.r_agent - 1e-4) & (carry > 0)
            carry = jnp.where(low | high, -carry, carry)
        a = jnp.clip(carry, -1.0, 1.0)
        a = jnp.where(jax.random.uniform(k_mix) < self.p_iid, jax.random.uniform(k_iid, (self.action_dim,), minval=-1.0, maxval=1.0), a)
        u = self.rho * carry + self.sigma * jnp.sqrt(1 - self.rho**2) * jax.random.normal(k_noise, (self.action_dim,))
        return a, u


@dataclasses.dataclass(frozen=True)
class IIDPolicy:
    """Uniform[−1, 1]² actions, independent every step (baseline for coverage comparisons)."""

    action_dim: int = 2

    def init(self, key: jax.Array) -> jax.Array:
        return jnp.zeros(())

    def act(self, key, carry, obs, state):
        return jax.random.uniform(key, (self.action_dim,), minval=-1.0, maxval=1.0), carry
