"""Agent dynamics: velocity control with axis-by-axis collision resolution.

    v = v_max · clip(a, −1, 1)
    move along x; if that puts the disc inside a wall, stop at contact (bisection); clip to the arena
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


def move(pos: jax.Array, action: jax.Array, params: EnvParams,
         has_key: jax.Array | bool = False, walls: jax.Array | None = None) -> tuple[jax.Array, jax.Array]:
    """One step of motion. Returns (new_pos (2,), actual velocity (2,)).

    With a gate / door (layout "gate_key"): the door is solid until has_key; the gate is a
    turnstile: any x-move into or within it must be rightward (y-moves inside are free), so it
    is one-way, left → right, and an agent can't back out of it to the left."""
    r = params.r_agent
    walls = params.walls_array if walls is None else walls  # procedural mazes pass the episode's walls
    delta = params.v_max * params.dt * jnp.clip(action, -1.0, 1.0)  # (2,)
    p = pos
    special = bool(params.gate or params.door)  # static
    for axis in range(2):  # Python loop over 2 axes: unrolled at trace time
        q = p.at[axis].add(delta[axis])
        q = q.at[axis].set(jnp.clip(q[axis], r, 1.0 - r))
        if special:
            blocked = _blocked_fn(p, axis, delta[axis], params, has_key)
            p = _to_contact_fn(p, q, blocked)
        elif walls.shape[0]:  # static: stages with walls
            p = _to_contact(p, q, walls, r)
        else:
            p = q
    return p, (p - pos) / params.dt


def _rects(rects) -> jax.Array:
    return jnp.asarray(rects, jnp.float32).reshape(-1, 4)


def _blocked_fn(p, axis: int, d, params: EnvParams, has_key):
    """point -> blocked? for one axis move starting at p (gate / door layouts)."""
    r = params.r_agent
    walls, gate, door = params.walls_array, _rects(params.gate), _rects(params.door)
    in_gate = overlaps_wall(p, gate, r) if params.gate else jnp.array(False)
    # A turnstile: x-moves into or within the gate must go right; y-moves are free once inside.
    may_enter_gate = ((axis == 0) & (d > 0)) | ((axis == 1) & in_gate)

    def blocked(x):
        b = overlaps_wall(x, walls, r)
        if params.door:
            b = b | (overlaps_wall(x, door, r) & ~jnp.asarray(has_key))
        if params.gate:
            b = b | (overlaps_wall(x, gate, r) & ~may_enter_gate)
        return b

    return blocked


def _to_contact_fn(p, q, blocked, iters: int = 10):
    def body(_, lohi):
        lo, hi = lohi
        mid = (lo + hi) / 2
        b = blocked(p + mid * (q - p))
        return jnp.where(b, lo, mid), jnp.where(b, mid, hi)

    lo, _ = jax.lax.fori_loop(0, iters, body, (jnp.array(0.0), jnp.array(1.0)))
    return jnp.where(blocked(q), p + lo * (q - p), q)


def picks_up_key(pos: jax.Array, params: EnvParams) -> jax.Array:
    """() bool: the agent touches the key."""
    if not params.key_pos:
        return jnp.array(False)
    return jnp.linalg.norm(pos - jnp.asarray(params.key_pos, jnp.float32)) < params.r_agent + params.key_radius


def _to_contact(p: jax.Array, q: jax.Array, walls: jax.Array, r: float, iters: int = 10) -> jax.Array:
    """Move from free p towards q; if q overlaps a wall, stop at the last free point (bisection on
    the fraction of the move, to 2⁻¹⁰ of a step ≈ 5e-5). One step (≤ 0.05) is shorter than any
    wall plus the agent's diameter (≥ 0.14), so the agent can't tunnel through a wall."""
    def body(_, lohi):
        lo, hi = lohi
        mid = (lo + hi) / 2
        blocked = overlaps_wall(p + mid * (q - p), walls, r)
        return jnp.where(blocked, lo, mid), jnp.where(blocked, mid, hi)

    lo, _ = jax.lax.fori_loop(0, iters, body, (jnp.array(0.0), jnp.array(1.0)))
    return jnp.where(overlaps_wall(q, walls, r), p + lo * (q - p), q)


def wall_contact_normals(p: jax.Array, walls: jax.Array, r: float, tol: float = 1e-3) -> jax.Array:
    """(W, 2): for each wall the agent touches (gap ≤ tol), the vector from the wall's closest
    point to p (points away from the wall); zeros for walls it doesn't touch."""
    if walls.shape[0] == 0:
        return jnp.zeros((0, 2))
    closest = jnp.clip(p, walls[:, :2], walls[:, 2:])  # (W, 2)
    n = p - closest
    touching = jnp.linalg.norm(n, axis=-1, keepdims=True) <= r + tol
    return jnp.where(touching, n, 0.0)


def move_dots(key: jax.Array, pos: jax.Array, vel: jax.Array, params: EnvParams) -> tuple[jax.Array, jax.Array]:
    """Free dots: AR(1) velocity, straight motion, elastic reflection at the arena edges.
    Independent of the agent and of the actions. pos, vel (n, 2)."""
    rho, sig = params.dot_rho, params.dot_sigma
    vel = rho * vel + sig * jnp.sqrt(1 - rho**2) * jax.random.normal(key, vel.shape)
    p = pos + vel * params.dt
    lo, hi = params.dot_radius, 1.0 - params.dot_radius
    below, above = p < lo, p > hi
    p = jnp.where(below, 2 * lo - p, jnp.where(above, 2 * hi - p, p))  # mirror back inside
    vel = jnp.where(below | above, -vel, vel)
    return jnp.clip(p, lo, hi), vel


def reflect_walls(p: jax.Array, v: jax.Array, r: float) -> tuple[jax.Array, jax.Array]:
    """Mirror positions that left [r, 1 − r] back inside and flip that velocity component."""
    lo, hi = r, 1.0 - r
    below, above = p < lo, p > hi
    p = jnp.where(below, 2 * lo - p, jnp.where(above, 2 * hi - p, p))
    v = jnp.where(below | above, -v, v)
    return jnp.clip(p, lo, hi), v


def billiard_step(pos: jax.Array, vel: jax.Array, params: EnvParams) -> tuple[jax.Array, jax.Array]:
    """Billiard dots: straight motion, elastic reflection at the edges, elastic collisions between
    equal-mass discs. Deterministic; independent of the agent and the actions. pos, vel (n, 2).

    Pairs are resolved one at a time (i < j, a fixed order). A pair that overlaps and is approaching
    exchanges the velocity components along the line joining the centres,
        v_i' = v_i − ((v_i − v_j)·n̂) n̂,   v_j' = v_j + ((v_i − v_j)·n̂) n̂,   n̂ = (p_i − p_j)/‖p_i − p_j‖,
    which conserves momentum and kinetic energy exactly; then the overlap is removed by pushing the
    two apart symmetrically. Sequential resolution keeps energy exact even when several dots touch
    at once (summing the exchanges simultaneously does not: measured drift up to 62%).
    """
    r = params.dot_radius
    p = pos + vel * params.dt
    p, vel = reflect_walls(p, vel, r)
    n = p.shape[0] if params.dot_collide else 0  # static: no collisions -> skip the pair loop
    for i in range(n):  # static: n(n−1)/2 pairs, unrolled
        for j in range(i + 1, n):
            d = p[i] - p[j]
            dist = jnp.linalg.norm(d)
            nhat = d / jnp.maximum(dist, 1e-8)
            approach = jnp.dot(vel[i] - vel[j], nhat)
            touching = dist < 2 * r
            impulse = jnp.where(touching & (approach < 0), approach, 0.0) * nhat
            vel = vel.at[i].add(-impulse).at[j].add(impulse)
            push = jnp.where(touching, 0.5 * (2 * r - dist), 0.0) * nhat
            p = p.at[i].add(push).at[j].add(-push)
    return jnp.clip(p, r, 1.0 - r), vel


def place_apart(key: jax.Array, n: int, r: float, n_tries: int = 64) -> jax.Array:
    """n positions in [r, 1 − r]², at least 2r apart where possible: each dot takes the first of
    n_tries uniform candidates that doesn't overlap the dots already placed. (n, 2)."""
    cand = jax.random.uniform(key, (n, n_tries, 2), minval=r, maxval=1 - r)  # (n, tries, 2)

    def body(i, placed):
        c = cand[i]  # (tries, 2)
        dmin = jnp.min(jnp.where(jnp.arange(n)[None, :] < i,
                                 jnp.linalg.norm(c[:, None, :] - placed[None, :, :], axis=-1), jnp.inf), axis=1)
        return placed.at[i].set(c[jnp.argmax(dmin > 2 * r)])

    return jax.lax.fori_loop(0, n, body, jnp.zeros((n, 2)))
