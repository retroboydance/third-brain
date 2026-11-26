"""Propagation distance head (theory-notes §16): a learned, differentiable BFS on the patch grid.

Why: an MLP / transformer head maps each frame to a vector and measures ℓ2 between vectors. Its
depth is fixed, but the shortest route through a maze is an iterated quantity: the distance of a cell
is 1 + the distance of its best neighbour (Bellman). The trained heads saturate at about 20–28 steps
(experiments/2026-11-26-grid-planning-3). This head computes the route length by iterating that
equation on the 8×8 patch grid, so the depth of the computation grows with the number of rounds,
not with the network.

  per patch p (from the patch latent z_p, shared MLP):  locator logit l_p, features f_p ∈ R^F
  goal frame b:   u⁰_p = min(max_q l^b_q − l^b_p, BIG)               "how much this patch is not the goal"
                  (the logit gap: 0 at the most likely goal patch, so d(b → b) ≈ 0, and every u⁰ is small
                  at init, so training starts inside the "≤ 1 per step" constraint)
                  c(p→q) = softplus(MLP[f^b_p, f^b_q, dir]) for the 4 neighbours, ∞ off the grid
                  uᵏ⁺¹_p = min(uᵏ_p, min_q c(p→q) + uᵏ_q)            Bellman–Ford, K rounds
  current frame a: d(a → b) = Σ_p softmax(l^a)_p u^K_p + 1.5·tanh(MLP[f̄^a, f̄^b])
                   (agent attention over patches, plus an offset inside the patch: a patch is ~2.5 steps)

Directed (asym): the field comes from b only. When b is not batched (planning: one goal, many
candidate futures) the field is computed once and read at every candidate.
Hard min, not soft-min: soft-min is below the min by up to τ·log 5 per round, which compounds over K
rounds; the hard min's gradient flows along the best route's edge costs, which is the credit we want.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import nnx

DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))  # neighbour q = p + (dr, dc): up, down, left, right


def shift(x: jax.Array, dr: int, dc: int, fill: float, ax: int) -> jax.Array:
    """y[..., r, c, ...] = x[..., r + dr, c + dc, ...], `fill` off the grid. ax = the row axis (col = ax + 1)."""
    ax %= x.ndim
    pad = [(0, 0)] * x.ndim
    pad[ax], pad[ax + 1] = (max(-dr, 0), max(dr, 0)), (max(-dc, 0), max(dc, 0))
    xp = jnp.pad(x, pad, constant_values=fill)
    xp = jax.lax.slice_in_dim(xp, max(dr, 0), max(dr, 0) + x.shape[ax], axis=ax)
    return jax.lax.slice_in_dim(xp, max(dc, 0), max(dc, 0) + x.shape[ax + 1], axis=ax + 1)


def _mlp(dims, rngs):
    return nnx.List([nnx.Linear(a, b, rngs=rngs) for a, b in zip(dims[:-1], dims[1:])])


def _run(layers, h):
    for i, lin in enumerate(layers):
        h = lin(h)
        if i < len(layers) - 1:
            h = nnx.gelu(h)
    return h


class GridPropagationHead(nnx.Module):
    asym = True  # d(a → b) ≠ d(b → a) in general (the field is built from b)
    layout_cond = False
    sequential = False

    def __init__(self, n_patches: int, latent_dim: int, feat: int = 16, hidden: int = 96, iters: int = 40,
                 big: float = 200.0, *, rngs: nnx.Rngs):
        g = int(round(n_patches ** 0.5))
        if g * g != n_patches:
            raise ValueError(f"n_patches={n_patches} is not a square grid")
        self.P, self.D, self.F, self.g, self.iters, self.big = n_patches, latent_dim, feat, g, iters, big
        self.out_dim = n_patches * (feat + 1)
        self.enc = _mlp((latent_dim, hidden, hidden, feat + 1), rngs)  # per patch: [locator logit, f]
        self.cost = _mlp((2 * feat + 4, hidden, 1), rngs)
        self.cost_bias = nnx.Param(jnp.asarray(0.54))  # softplus(0.54) ≈ 1 per hop at init: feasible; pairs push it up
        self.off = _mlp((2 * feat, hidden, 1), rngs)

    def __call__(self, z: jax.Array) -> jax.Array:  # (..., P·D) -> (..., P·(F+1))
        lead = z.shape[:-1]
        return _run(self.enc, z.reshape(*lead, self.P, self.D)).reshape(*lead, self.out_dim)

    def _split(self, e: jax.Array):
        h = e.reshape(*e.shape[:-1], self.P, self.F + 1)
        return h[..., 0], h[..., 1:]  # (..., P) logits, (..., P, F)

    def step_costs(self, eb: jax.Array) -> jax.Array:  # (..., P·(F+1)) -> (..., 4, g, g) c(p → p + dir)
        _, f = self._split(eb)
        G = self.g
        fg = f.reshape(*f.shape[:-2], G, G, self.F)  # (..., g, g, F)
        cs = []
        for k, (dr, dc) in enumerate(DIRS):
            fq = shift(fg, dr, dc, 0.0, -3)
            oh = jnp.broadcast_to(jax.nn.one_hot(k, 4), (*fg.shape[:-1], 4))
            cs.append(jax.nn.softplus(_run(self.cost, jnp.concatenate([fg, fq, oh], -1))[..., 0] + self.cost_bias[...]))
        return jnp.stack(cs, -3)

    def field(self, eb: jax.Array) -> jax.Array:  # (..., P·(F+1)) -> (..., P) steps from each patch to b's agent
        lb, _ = self._split(eb)
        G, lead = self.g, eb.shape[:-1]
        c = self.step_costs(eb)  # (..., 4, g, g)
        u0 = jnp.minimum(lb.max(-1, keepdims=True) - lb, self.big).reshape(*lead, G, G)  # (..., g, g) logit gap
        off_grid = 3.0 * self.big

        def body(_, u):
            cand = [u] + [shift(u, dr, dc, off_grid, -2) + c[..., k, :, :] for k, (dr, dc) in enumerate(DIRS)]
            return jnp.min(jnp.stack(cand), 0)

        return jax.lax.fori_loop(0, self.iters, body, u0).reshape(*lead, self.P)

    def distance(self, ea: jax.Array, eb: jax.Array) -> jax.Array:  # (La..., E), (Lb..., E) -> broadcast(La, Lb)
        u = self.field(eb)  # (Lb..., P)
        la, fa = self._split(ea)
        lb, fb = self._split(eb)
        att, gb = jax.nn.softmax(la, -1), jax.nn.softmax(lb, -1)
        fa_bar = jnp.einsum("...p,...pf->...f", att, fa)
        fb_bar = jnp.einsum("...p,...pf->...f", gb, fb)
        fa_bar, fb_bar = jnp.broadcast_arrays(fa_bar, fb_bar)
        off = 1.5 * jnp.tanh(_run(self.off, jnp.concatenate([fa_bar, fb_bar], -1))[..., 0])
        return jnp.sum(att * u, -1) + off
