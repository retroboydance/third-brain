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

from third_brain.env.dynamics import wall_contact_normals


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
    Interior walls (`walls`, stage 2) get the same treatment: a component of u
    pushing into a touched wall flips. Build with `default_policy(params)` so
    r_agent and walls match the environment.

    reflect_prob < 1: a push into an edge or wall is reflected only with this probability per
    step, so the data also contains the agent pushing against walls and *not* moving, which
    is what teaches a world model that walls block (maze diagnostic: imagined routes went
    through walls).
    """

    rho: float = 0.9
    sigma: float = 0.6
    p_iid: float = 0.1
    reflect: bool = True  # flip the push component when the agent touches the arena edge
    r_agent: float = 0.05  # used only by `reflect`; must match EnvParams.r_agent
    action_dim: int = 2
    walls: tuple = ()  # used only by `reflect`; must match EnvParams.walls
    reflect_prob: float = 1.0  # each touch reflects with this probability; < 1 keeps some pushes into walls

    def init(self, key: jax.Array) -> jax.Array:
        return self.sigma * jax.random.normal(key, (self.action_dim,))

    def act(self, key, carry, obs, state):
        del obs
        k_noise, k_mix, k_iid = jax.random.split(key, 3)
        # Separate stream (fold_in), so reflect_prob = 1 leaves every existing episode bit-identical.
        keep = (jax.random.uniform(jax.random.fold_in(key, 7), (self.action_dim,)) < self.reflect_prob
                if self.reflect_prob < 1 else True)
        if self.reflect:  # static flag
            # At an edge, an outward push does nothing for many steps (the OU state changes slowly),
            # so the agent sits pinned there. Reflect the pushing component instead, like a ball.
            p = state.agent_pos
            low = (p <= self.r_agent + 1e-4) & (carry < 0)
            high = (p >= 1 - self.r_agent - 1e-4) & (carry > 0)
            carry = jnp.where((low | high) & keep, -carry, carry)
            if self.walls or state.walls.shape[0]:  # static: fixed walls, or this episode's maze walls
                walls = state.walls if state.walls.shape[0] else jnp.asarray(self.walls, jnp.float32).reshape(-1, 4)
                n = wall_contact_normals(p, walls, self.r_agent)  # (W, 2), away from each touched wall
                into = jnp.any((n * carry < 0) & (jnp.abs(n) > 1e-6), axis=0)  # (2,) pushing into a wall
                carry = jnp.where(into & keep, -carry, carry)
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


def default_policy(params) -> OUPolicy:
    """The data-collection policy for an environment: reflecting OU with matching r_agent and walls."""
    return OUPolicy(r_agent=params.r_agent, walls=params.walls)
