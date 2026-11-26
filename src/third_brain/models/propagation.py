"""Propagation distance head (theory-notes §16): a learned shortest-path metric on the patch grid.

Why: an MLP / transformer head maps each frame to a vector and measures ℓ2 between vectors. Its depth
is fixed, but the route length through a maze is an iterated quantity (Bellman: the distance of a cell
is the step cost to its best neighbour plus that neighbour's distance). The trained heads saturate at
about 20–28 steps (experiments/2026-11-26-grid-planning-3). This head runs the iteration explicitly.

  per patch p (from the patch latent z_p, shared MLP):  locator logit l_p, features f_p ∈ R^F
  step costs (maze):  c(p→q) = softplus(MLP[f_p, f_q, dir]) for the 4 neighbours
  metric:             M = all-pairs shortest paths of c (Floyd–Warshall, P rounds), a P×P quasimetric
  distance:           d(a → b) = Σ_p Σ_q π_a(p) M(p, q) π_b(q),   π = softmax(l)  (where is the agent)

Why this exact form (v1 was exploited, §16): the "≤ 1 per observed step, push pairs apart" objective
bounds long distances only if d obeys the triangle inequality: then a walk of n steps forces
d ≤ n. v1 built a goal-dependent field with soft start values; it was not a quasimetric, and training
made every edge −1.5 and every pair ≈ 160. Here, for a FIXED M, d is a quasimetric by construction:
M(p, r) ≤ M(p, q) + M(q, r) for every q; average over p ~ π_a, q ~ π_b, r ~ π_c (independently) to get
d(a, c) ≤ d(a, b) + d(b, c). M must therefore be the maze's, not the frame's: in training, the costs of
all real frames of a maze are averaged into one M per maze, and a consistency loss pulls each frame's
costs to that mean (walls don't move within an episode — self-supervised, no ground truth). In planning
M comes from the goal frame's costs, computed once per goal.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))  # neighbour q = p + (dr, dc): up, down, left, right


def neighbour_index(g: int):
    """Flat (src, dst, k·P + src) for every in-grid neighbour pair (row-major patches)."""
    src, dst, ci = [], [], []
    for k, (dr, dc) in enumerate(DIRS):
        for r in range(g):
            for c in range(g):
                if 0 <= r + dr < g and 0 <= c + dc < g:
                    src.append(r * g + c), dst.append((r + dr) * g + c + dc), ci.append(k * g * g + r * g + c)
    return np.array(src), np.array(dst), np.array(ci)


def floyd_warshall(c: jax.Array, g: int, big: float = 1e4) -> jax.Array:
    """(..., 4, g, g) neighbour step costs -> (..., P, P) all-pairs shortest-path lengths."""
    P = g * g
    src, dst, ci = neighbour_index(g)
    lead = c.shape[:-3]
    m = jnp.full((*lead, P, P), big, c.dtype)
    m = m.at[..., src, dst].set(c.reshape(*lead, 4 * P)[..., ci])
    m = jnp.where(jnp.eye(P, dtype=bool), 0.0, m)

    def body(k, m):
        col = jax.lax.dynamic_index_in_dim(m, k, axis=-1, keepdims=True)  # (..., P, 1)  M(·, k)
        row = jax.lax.dynamic_index_in_dim(m, k, axis=-2, keepdims=True)  # (..., 1, P)  M(k, ·)
        return jnp.minimum(m, col + row)

    return jax.lax.fori_loop(0, P, body, m)


def _mlp(dims, rngs):
    return nnx.List([nnx.Linear(a, b, rngs=rngs) for a, b in zip(dims[:-1], dims[1:])])


def _run(layers, h):
    for i, lin in enumerate(layers):
        h = lin(h)
        if i < len(layers) - 1:
            h = nnx.gelu(h)
    return h


class GridPropagationHead(nnx.Module):
    asym = True  # M is directed (c(p→q) ≠ c(q→p) allowed)
    layout_cond = False
    sequential = False
    maze_metric = True  # train_head: one M per maze (see module docstring)

    def __init__(self, n_patches: int, latent_dim: int, feat: int = 16, hidden: int = 96, *, rngs: nnx.Rngs):
        g = int(round(n_patches ** 0.5))
        if g * g != n_patches:
            raise ValueError(f"n_patches={n_patches} is not a square grid")
        self.P, self.D, self.F, self.g = n_patches, latent_dim, feat, g
        self.out_dim = n_patches * (feat + 1)
        self.enc = _mlp((latent_dim, hidden, hidden, feat + 1), rngs)  # per patch: [locator logit, f]
        self.cost = _mlp((2 * feat + 4, hidden, 1), rngs)
        # softplus(−1.5) ≈ 0.2 per hop at init: with a uniform locator the mean M is ≈ 1, so training starts
        # near the "≤ 1 per step" constraint and the pairs push the costs up.
        self.cost_bias = nnx.Param(jnp.asarray(-1.5))

    def __call__(self, z: jax.Array) -> jax.Array:  # (..., P·D) -> (..., P·(F+1))
        lead = z.shape[:-1]
        return _run(self.enc, z.reshape(*lead, self.P, self.D)).reshape(*lead, self.out_dim)

    def _split(self, e: jax.Array):
        h = e.reshape(*e.shape[:-1], self.P, self.F + 1)
        return h[..., 0], h[..., 1:]  # (..., P) logits, (..., P, F)

    def locate(self, e: jax.Array) -> jax.Array:  # (..., E) -> (..., P) π
        return jax.nn.softmax(self._split(e)[0], -1)

    def step_costs(self, e: jax.Array) -> jax.Array:  # (..., E) -> (..., 4, g, g) c(p → p + dir)
        _, f = self._split(e)
        G = self.g
        fg = f.reshape(*f.shape[:-2], G, G, self.F)  # (..., g, g, F)
        cs = []
        for k, (dr, dc) in enumerate(DIRS):
            fq = shift_grid(fg, dr, dc, 0.0, -3)
            oh = jnp.broadcast_to(jax.nn.one_hot(k, 4), (*fg.shape[:-1], 4))
            cs.append(jax.nn.softplus(_run(self.cost, jnp.concatenate([fg, fq, oh], -1))[..., 0] + self.cost_bias[...]))
        return jnp.stack(cs, -3)

    def metric(self, c: jax.Array) -> jax.Array:  # (..., 4, g, g) -> (..., P, P)
        return floyd_warshall(c, self.g)

    def distance_from_metric(self, m: jax.Array, ea: jax.Array, eb: jax.Array) -> jax.Array:
        v = jnp.einsum("...pq,...q->...p", m, self.locate(eb))  # (Lb..., P) expected M(p, goal)
        return jnp.sum(self.locate(ea) * v, -1)

    def distance(self, ea: jax.Array, eb: jax.Array) -> jax.Array:  # (La..., E), (Lb..., E) -> broadcast
        return self.distance_from_metric(self.metric(self.step_costs(eb)), ea, eb)


def shift_grid(x: jax.Array, dr: int, dc: int, fill: float, ax: int) -> jax.Array:
    """y[..., r, c, ...] = x[..., r + dr, c + dc, ...], `fill` off the grid. ax = the row axis (col = ax + 1)."""
    ax %= x.ndim
    pad = [(0, 0)] * x.ndim
    pad[ax], pad[ax + 1] = (max(-dr, 0), max(dr, 0)), (max(-dc, 0), max(dc, 0))
    xp = jnp.pad(x, pad, constant_values=fill)
    xp = jax.lax.slice_in_dim(xp, max(dr, 0), max(dr, 0) + x.shape[ax], axis=ax)
    return jax.lax.slice_in_dim(xp, max(dc, 0), max(dc, 0) + x.shape[ax + 1], axis=ax + 1)
