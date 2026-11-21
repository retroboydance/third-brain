"""Belief-transition variants P1–P3 (architecture.md, "Belief-transition variants").

All share BeliefMLP's interface, so filtering, imagination, losses and probes are
unchanged:

    init(batch_shape) -> state            update(state, z, a) -> state
    predict(state, z, a) -> ẑ_next        belief_dim: the first belief_dim entries of the state are b

and the same prediction head h: ẑ_{t+1} = z_t + MLP_h([b_t, z_t, a_t]). Only the
recurrence g differs.

  P1  LRU         diagonal complex recurrence, λ_j = exp(−exp(ν_j) + i·exp(φ_j)), |λ_j| < 1,
                  input scaled by √(1 − |λ_j|²) (variance-normalised; not exactly N(0, I))
  P2  selective   b' = d ⊙ b + (1 − d) ⊙ W_in [z, a],  d = exp(−softplus(W_Δ [z, a]) ⊙ exp(A_log)) ∈ (0, 1)
  P3  invariant   b' = √(1 − β) R(a) b + √β W u,  R(a), W orthogonal, β ∈ (0, 1) learned
                  u = z (default), or the innovation u = (z_t − ρ z_{t−1}) / √(1 − ρ²) (theory §5 fix)
      P3-sel      same, with β = β(z, a) per dimension (selective forgetting; no longer exact)

Rotations use the Cayley transform R = (I − A)⁻¹(I + A) of a skew-symmetric A,
exactly orthogonal like exp(A) but one linear solve instead of a matrix exponential
(decisions.md). R(a) = Cayley(a_1 K_1 + a_2 K_2) with learned skew K_i.

P3's exactness (theory §4): if b ~ N(0, I) and u ~ N(0, I) independent, b' ~ N(0, I) for
any β, R, W. With correlated inputs it isn't (theory §5); the innovation input fixes the
AR(1) case exactly.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
from flax import nnx

from third_brain.models.predictors.belief import mlp, run_mlp


def skew(S: jax.Array) -> jax.Array:
    return S - jnp.swapaxes(S, -1, -2)


def cayley(A: jax.Array) -> jax.Array:
    """Orthogonal matrix from a skew-symmetric A (..., D, D): (I − A)⁻¹(I + A)."""
    eye = jnp.eye(A.shape[-1], dtype=A.dtype)
    return jnp.linalg.solve(eye - A, jnp.broadcast_to(eye + A, A.shape))


class _Head(nnx.Module):
    """Shared prediction head: ẑ_next = z + MLP([b, z, a])."""

    def __init__(self, belief_dim, latent_dim, action_dim, hidden, depth, rngs):
        self.h = mlp((belief_dim + latent_dim + action_dim, *([hidden] * depth), latent_dim), rngs)

    def __call__(self, b, z, a):
        return z + run_mlp(self.h, jnp.concatenate([b, z, a], axis=-1))


class BeliefLRU(nnx.Module):
    """P1: linear recurrent unit (diagonal complex). State: [Re b, Im b], belief_dim = 2·n_units."""

    def __init__(self, latent_dim: int = 64, action_dim: int = 2, belief_dim: int = 64, hidden: int = 256,
                 depth: int = 2, r_min: float = 0.9, r_max: float = 0.999, max_phase: float = math.pi / 4,
                 *, rngs: nnx.Rngs):
        n = belief_dim // 2
        k1, k2 = jax.random.split(rngs.params())
        r = jax.random.uniform(k1, (n,), minval=r_min, maxval=r_max)  # |λ| at init
        self.nu_log = nnx.Param(jnp.log(-jnp.log(r)))  # |λ| = exp(−exp(ν_log))
        self.phase_log = nnx.Param(jnp.log(jax.random.uniform(k2, (n,), minval=1e-3, maxval=max_phase)))
        self.B_re = nnx.Linear(latent_dim + action_dim, n, rngs=rngs)
        self.B_im = nnx.Linear(latent_dim + action_dim, n, rngs=rngs)
        self.head = _Head(2 * n, latent_dim, action_dim, hidden, depth, rngs)
        self.belief_dim = 2 * n

    def eigenvalues(self):
        mod = jnp.exp(-jnp.exp(self.nu_log.value))
        ph = jnp.exp(self.phase_log.value)
        return mod * jnp.cos(ph), mod * jnp.sin(ph), mod  # Re λ, Im λ, |λ|

    def init(self, batch_shape):
        return jnp.zeros((*batch_shape, self.belief_dim))

    def update(self, s, z, a):
        n = self.belief_dim // 2
        lr, li, mod = self.eigenvalues()
        gamma = jnp.sqrt(1 - mod**2)  # keeps Var(b) ≈ Var(input) at stationarity
        u = jnp.concatenate([z, a], axis=-1)
        ur, ui = gamma * self.B_re(u), gamma * self.B_im(u)
        br, bi = s[..., :n], s[..., n:]
        return jnp.concatenate([lr * br - li * bi + ur, lr * bi + li * br + ui], axis=-1)

    def predict(self, s, z, a):
        return self.head(s, z, a)


class BeliefSelective(nnx.Module):
    """P2: diagonal selective recurrence; the forgetting rate depends on (z, a)."""

    def __init__(self, latent_dim: int = 64, action_dim: int = 2, belief_dim: int = 64, hidden: int = 256,
                 depth: int = 2, *, rngs: nnx.Rngs):
        self.W_delta = nnx.Linear(latent_dim + action_dim, belief_dim, rngs=rngs)
        self.W_in = nnx.Linear(latent_dim + action_dim, belief_dim, rngs=rngs)
        # decay d = exp(−Δ·exp(A_log)); with Δ ≈ softplus(0) = 0.69 at init, d ≈ 0.9
        self.A_log = nnx.Param(jnp.full((belief_dim,), math.log(-math.log(0.9) / math.log(2.0))))
        self.head = _Head(belief_dim, latent_dim, action_dim, hidden, depth, rngs)
        self.belief_dim = belief_dim

    def decay(self, z, a):
        u = jnp.concatenate([z, a], axis=-1)
        return jnp.exp(-jax.nn.softplus(self.W_delta(u)) * jnp.exp(self.A_log.value))

    def init(self, batch_shape):
        return jnp.zeros((*batch_shape, self.belief_dim))

    def update(self, s, z, a):
        d = self.decay(z, a)
        return d * s + (1 - d) * self.W_in(jnp.concatenate([z, a], axis=-1))

    def predict(self, s, z, a):
        return self.head(s, z, a)


class BeliefInvariant(nnx.Module):
    """P3 (and P3-sel): N(0, I)-preserving recurrence b' = √(1−β) R(a) b + √β W u.

    belief_dim = latent_dim. State layout: [b (D), z_prev (D), started (1)]; z_prev and
    started are only used by the innovation input."""

    def __init__(self, latent_dim: int = 64, action_dim: int = 2, hidden: int = 256, depth: int = 2,
                 selective: bool = False, input_mode: str = "z", beta_init: float = 0.1, rho_init: float = 0.9,
                 rot_scale: float = 0.1, *, rngs: nnx.Rngs):
        D = latent_dim
        k1, k2 = jax.random.split(rngs.params())
        self.K = nnx.Param(rot_scale * jax.random.normal(k1, (action_dim, D, D)) / math.sqrt(D))  # R(a) generators
        self.S_W = nnx.Param(0.01 * jax.random.normal(k2, (D, D)) / math.sqrt(D))  # W = Cayley(skew(S_W)) ≈ I
        logit = math.log(beta_init / (1 - beta_init))
        self.selective = selective
        if selective:
            self.W_beta = nnx.Linear(latent_dim + action_dim, D, rngs=rngs)
            self.W_beta.bias.value = jnp.full((D,), logit)
            self.W_beta.kernel.value = 0.01 * self.W_beta.kernel.value
        else:
            self.beta_logit = nnx.Param(jnp.array(logit))
        if input_mode not in ("z", "innovation"):
            raise ValueError(f"input_mode must be 'z' or 'innovation', got {input_mode!r}")
        self.input_mode = input_mode
        self.rho_logit = nnx.Param(jnp.array(math.log(rho_init / (1 - rho_init))))
        self.head = _Head(D, latent_dim, action_dim, hidden, depth, rngs)
        self.belief_dim = D
        self.latent_dim = D

    def rotation(self, a):  # (..., A) -> (..., D, D)
        A = jnp.einsum("...i,ijk->...jk", a, skew(self.K.value))
        return cayley(A)

    def W(self):
        return cayley(skew(self.S_W.value))

    def beta(self, z, a):
        if self.selective:
            return jax.nn.sigmoid(self.W_beta(jnp.concatenate([z, a], axis=-1)))
        return jax.nn.sigmoid(self.beta_logit.value)

    def rho(self):
        return jax.nn.sigmoid(self.rho_logit.value)

    def init(self, batch_shape):
        return jnp.zeros((*batch_shape, 2 * self.belief_dim + 1))

    def update(self, s, z, a):
        D = self.belief_dim
        b, z_prev, started = s[..., :D], s[..., D : 2 * D], s[..., 2 * D :]
        if self.input_mode == "innovation":
            rho = self.rho()
            innov = (z - rho * z_prev) / jnp.sqrt(1 - rho**2)
            u = jnp.where(started > 0, innov, z)  # first frame: no previous z
        else:
            u = z
        beta = self.beta(z, a)
        Rb = jnp.einsum("...jk,...k->...j", self.rotation(a), b)
        b_new = jnp.sqrt(1 - beta) * Rb + jnp.sqrt(beta) * (u @ self.W().T)
        return jnp.concatenate([b_new, z, jnp.ones_like(started)], axis=-1)

    def predict(self, s, z, a):
        return self.head(s[..., : self.belief_dim], z, a)
