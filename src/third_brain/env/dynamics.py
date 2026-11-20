"""Agent dynamics: velocity control with axis-by-axis collision resolution.

    v = v_max · clip(a, −1, 1)
    move along x; if that puts the disc inside a wall or outside the arena, undo the x move
    move along y; same for y

Resolving one axis at a time is what lets the agent slide along a wall instead
of sticking to it (environment-spec.md). Arena bounds are handled by clipping
the centre to [r, 1 − r]², so the agent ends exactly at the boundary.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from third_brain.env.state import EnvParams


def overlaps_wall(p: jax.Array, walls: jax.Array, r: float) -> jax.Array:
    """Does a disc of radius r at p (2,) overlap any wall (W, 4)? Exact disc–rectangle test:
    the closest point of the rectangle to p is p clamped into it."""
    if walls.shape[0] == 0:  # static shape: no walls in this stage
        return jnp.array(False)
    closest = jnp.clip(p, walls[:, :2], walls[:, 2:])  # (W, 2)
    return jnp.any(jnp.sum((p - closest) ** 2, axis=-1) < r**2)


def move(pos: jax.Array, action: jax.Array, params: EnvParams) -> tuple[jax.Array, jax.Array]:
    """One step of motion. Returns (new_pos (2,), actual velocity (2,))."""
    r = params.r_agent
    walls = params.walls_array
    delta = params.v_max * params.dt * jnp.clip(action, -1.0, 1.0)  # (2,)
    p = pos
    for axis in range(2):  # Python loop over 2 axes: unrolled at trace time
        q = p.at[axis].add(delta[axis])
        q = q.at[axis].set(jnp.clip(q[axis], r, 1.0 - r))
        p = jnp.where(overlaps_wall(q, walls, r), p, q)
    return p, (p - pos) / params.dt
