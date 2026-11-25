"""Top level of the two-level grid world model (theory-notes §15).

The low level is the trained GridWorldModel (one env step per transition). The top level jumps
Δ env steps at a time on the *same* patch-grid latents, conditioned on a learned macro-action code
c = A(a_t, …, a_{t+Δ−1}) (HWM, Zhang et al. 2026). SIGReg on the codes makes them N(0, I), so the
top-level planner can search a unit Gaussian with a norm penalty (ID-WM, Zhou et al. 2026), which keeps
it near the codes real action chunks produce (the guard against planner exploitation, Hi-LeWM).

    codes   c = MacroEncoder(actions (…, Δ, A)) ∈ ℝ^m
    jump    μ, log σ² = dynamics(z_t (…, P, D), c)       # GridDynamics ("free") or GridVPDynamics ("vp")
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import nnx

from third_brain.models.patch import GridDynamics, GridVPDynamics


class MacroEncoder(nnx.Module):
    """Action chunk (…, Δ, A) -> macro-action code (…, m). A small MLP on the flattened chunk: the order
    of the actions matters (walls), so it is not a sum."""

    def __init__(self, stride: int, action_dim: int, macro_dim: int = 8, hidden: int = 128, *, rngs: nnx.Rngs):
        self.l1 = nnx.Linear(stride * action_dim, hidden, rngs=rngs)
        self.l2 = nnx.Linear(hidden, hidden, rngs=rngs)
        self.out = nnx.Linear(hidden, macro_dim, rngs=rngs)
        self.stride, self.action_dim, self.macro_dim = stride, action_dim, macro_dim

    def __call__(self, a: jax.Array) -> jax.Array:
        x = a.reshape(*a.shape[:-2], self.stride * self.action_dim)  # (…, Δ·A)
        return self.out(jax.nn.gelu(self.l2(jax.nn.gelu(self.l1(x)))))  # (…, m)


class TopLevel(nnx.Module):
    """Δ-step transition on the patch grid, conditioned on a macro-action code."""

    def __init__(self, latent_dim: int = 32, n_patches: int = 64, action_dim: int = 2, stride: int = 8,
                 macro_dim: int = 8, width: int = 128, depth: int = 4, heads: int = 4, dynamics: str = "free",
                 *, rngs: nnx.Rngs):
        if dynamics not in ("free", "vp"):
            raise ValueError(f"dynamics must be 'free' or 'vp', got {dynamics!r}")
        self.macro = MacroEncoder(stride, action_dim, macro_dim, rngs=rngs)
        cls = GridDynamics if dynamics == "free" else GridVPDynamics
        self.dynamics = cls(latent_dim, n_patches, macro_dim, width, depth, heads, rngs=rngs)
        self.stride, self.macro_dim, self.kind = stride, macro_dim, dynamics

    def encode(self, actions: jax.Array) -> jax.Array:
        """(…, Δ, A) -> (…, m)"""
        return self.macro(actions)

    def __call__(self, z: jax.Array, c: jax.Array) -> tuple[jax.Array, jax.Array]:
        """z (…, P, D), c (…, m) -> μ, log σ² of z_{t+Δ} (…, P, D)."""
        return self.dynamics(z, c)

    def rollout(self, z: jax.Array, codes: jax.Array) -> jax.Array:
        """Open loop on μ: z (P, D), codes (H, m) -> (H, P, D)."""
        def body(zz, c):
            mu, _ = self(zz, c)
            return mu, mu
        return jax.lax.scan(body, z, codes)[1]
