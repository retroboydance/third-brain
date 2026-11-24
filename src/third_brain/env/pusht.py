"""Push-T in pure JAX: jit- and vmap-able, for fast training data. A re-implementation of the
official environment's physics (gym-pusht, pymunk; `env/pusht_official.py`) as read from its
source; agreement is measured, not assumed (`scripts/pusht_compare.py`, docs/environment-spec.md).

Official units throughout (the arena is [0, 512]², image rows = y, no flip), so poses and actions
are interchangeable with the official environment.

Physics (per control step: `substeps` × dt = 10 × 0.01 s, i.e. 10 Hz):
- agent: kinematic disk, radius 15, PD-driven to a target: v += (k_p (target − p) − k_v v) dt; p += v dt.
  Kinematic, as in pymunk: collisions don't push it back, and it isn't stopped by the walls (targets
  are clipped to the arena).
- block: the T = two boxes (120 × 30 bar, 30 × 90 stem) in body coordinates, mass 1, centre of gravity
  (0, 45), moment of inertia 3000 (read from the official body: pymunk's moment_for_poly is taken about the
  body origin, 1500 for the bar, and the official code adds the bar's moment twice; kept). No gravity,
  frictionless (the official shapes keep pymunk's default friction 0), inelastic contacts.
  **Damping:** pymunk's Space.damping is the fraction of velocity a body *keeps* per second (v ← v·damping^dt);
  gym-pusht sets 0.0, so the block loses all its velocity every substep: Push-T is quasi-static, the T
  moves only while it is being pushed (measured on the official env: it stops the step the agent stops).
- contacts as Chipmunk resolves them (below): agent disk vs each box of the T; the T's 8 corners vs the
  4 walls (segments at 5 and 506, radius 2).
- success: the block covers > 95% of the goal T at (256, 256, π/4); coverage is estimated on a fixed
  grid of points inside the goal T (`coverage_points`), so it is exact to about 1%.

Not modelled: warm starting (re-applying last step's impulses), Chipmunk's exact contact points for
circle-vs-polygon and polygon-vs-segment, and contact persistence. The official simulator is not
chaotic for fixed actions (a 0.001 px change of the start moves the block ≈ 0.001 px after 50 steps),
so any divergence is modelling error. Measured (scripts/pusht_compare.py, 24 contact-heavy episodes,
the agent driven at the block for 50 steps): agent 1e-4 px; block median 0.5 px / 0.24° after 10
steps, 2.6 px / 1.2° after 25; diverges after the T is pinned against a wall by the (kinematic,
unstoppable) agent, where the official T can be forced 10–30 px into the wall: every episode that
diverged had a wall contact first, none in open space.
"""

from __future__ import annotations

import dataclasses
import functools

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct

ARENA = 512.0
GOAL_POSE = (256.0, 256.0, float(np.pi / 4))
COG = jnp.array([0.0, 45.0])  # centre of gravity in body coordinates
# Boxes of the T in body coordinates: (x0, y0, x1, y1)
BOXES = jnp.array([[-60.0, 0.0, 60.0, 30.0], [-15.0, 30.0, 15.0, 120.0]])
CORNERS = jnp.array([[-60.0, 0.0], [60.0, 0.0], [60.0, 30.0], [15.0, 30.0], [15.0, 120.0], [-15.0, 120.0],
                     [-15.0, 30.0], [-60.0, 30.0]])  # outline of the T, body coordinates (8,)
MASS, INERTIA = 1.0, 3000.0  # read from the official env: pymunk's moment_for_poly is about the body origin (bar: 1500), counted twice
WALL_LO, WALL_HI = 5.0 + 2.0, 506.0 - 2.0  # inner faces of the wall segments

COLOURS = {"bg": (255, 255, 255), "goal": (144, 238, 144), "block": (119, 136, 153), "agent": (65, 105, 225),
           "wall": (211, 211, 211)}


@dataclasses.dataclass(frozen=True)
class PushTParams:
    image_size: int = 64
    dt: float = 0.01
    substeps: int = 10
    k_p: float = 100.0
    k_v: float = 20.0
    agent_radius: float = 15.0
    action_mode: str = "relative"  # as env/pusht_official.py
    max_delta: float = 64.0
    iters: int = 10  # Chipmunk's default iterations
    thin_walls: bool = False  # True: walls as 2-px segments (the T can be forced through); measured worse (3.9 vs 2.6 px at 25 steps)
    damping: float = 0.0  # fraction of the block's velocity kept per second (pymunk convention); official: 0.0
    coverage_grid: int = 48  # points per side of the grid laid over the goal T's bounding box
    episode_len: int = 300


@struct.dataclass
class PushTState:
    agent_pos: jax.Array  # (2,)
    agent_vel: jax.Array  # (2,)
    block_cog: jax.Array  # (2,) world position of the T's centre of gravity
    block_angle: jax.Array  # ()
    block_vel: jax.Array  # (2,) velocity of the centre of gravity
    block_omega: jax.Array  # ()
    t: jax.Array  # () int32


def rot(theta):
    c, s = jnp.cos(theta), jnp.sin(theta)
    return jnp.array([[c, -s], [s, c]])


def block_origin(state: PushTState) -> jax.Array:
    """Body origin in world coordinates (what the official env reports as the block position)."""
    return state.block_cog - rot(state.block_angle) @ COG


def block_pose(state: PushTState) -> jax.Array:
    """(x, y, angle) in the official convention: body origin and angle."""
    return jnp.concatenate([block_origin(state), state.block_angle[None]])


def from_pose(agent_pos, block_xy, angle, official: bool = True) -> PushTState:
    """A state from an official-style state vector. official=True reproduces gym-pusht's reset_to_state,
    which sets the position at angle 0 and then rotates about the centre of gravity, so the centre of
    gravity lands at block_xy + (0, 45); official=False places the body origin exactly at block_xy."""
    block_xy, angle = jnp.asarray(block_xy, jnp.float32), jnp.asarray(angle, jnp.float32)
    cog = block_xy + COG if official else block_xy + rot(angle) @ COG
    z2 = jnp.zeros(2)
    return PushTState(agent_pos=jnp.asarray(agent_pos, jnp.float32), agent_vel=z2, block_cog=cog, block_angle=angle,
                      block_vel=z2, block_omega=jnp.array(0.0), t=jnp.array(0, jnp.int32))


def reset(key: jax.Array, params: PushTParams) -> tuple[PushTState, jax.Array]:
    """As the official reset: agent uniform in [50, 450)², block in [100, 400)², angle U(−π, π)
    (integer positions, like the official env's RNG), official placement convention."""
    k1, k2, k3 = jax.random.split(key, 3)
    agent = jax.random.randint(k1, (2,), 50, 450).astype(jnp.float32)
    block = jax.random.randint(k2, (2,), 100, 400).astype(jnp.float32)
    angle = jax.random.uniform(k3, (), minval=-jnp.pi, maxval=jnp.pi)
    state = from_pose(agent, block, angle)
    return state, render(state, params)


def to_target(agent_pos, action, params: PushTParams):
    a = jnp.clip(action, -1.0, 1.0)
    if params.action_mode == "absolute":  # static
        t = ARENA / 2 + ARENA / 2 * a
    else:
        t = agent_pos + params.max_delta * a
    return jnp.clip(t, 0.0, ARENA)


# ---------------------------------------------------------------- contacts (Chipmunk's scheme)
#
# pymunk is Chipmunk 7. Per space.step: (1) positions advance with v + v_bias, v_bias is reset;
# (2) collisions are found; (3) velocities are damped (here: to zero); (4) sequential impulses,
# `iterations` = 10 passes: for each contact, a normal impulse that stops approach (accumulated,
# clamped ≥ 0) and a separate *bias* impulse on v_bias that removes penetration softly,
# bias = coef · max(pen − slop, 0) / dt with coef = 1 − collision_bias^dt, collision_bias = 0.9^60,
# slop = 0.1 (Chipmunk's defaults). No friction (shapes keep friction 0), no restitution.
# The agent is kinematic: it takes no impulse and has no bias velocity.

SLOP = 0.1
BIAS_RATE = 0.9 ** 60  # Chipmunk's collisionBias: fraction of penetration left after one second


def _contacts(state: PushTState, params: PushTParams):
    """All potential contacts at the current positions: offsets r from the centre of gravity (C, 2),
    normals n (C, 2) pointing into the block's side (the direction the block is pushed), penetration
    depths (C,) (> 0 = overlapping), and whether the contact is with the agent (C,) (bool).
    C = 2 (agent vs the two boxes) + 4 × 8 (walls vs the T's corners)."""
    R = rot(state.block_angle)
    org = block_origin(state)
    local = R.T @ (state.agent_pos - org)  # agent centre, body coordinates
    rs, ns, pens = [], [], []
    for b in range(BOXES.shape[0]):  # static
        x0, y0, x1, y1 = BOXES[b]
        q = jnp.array([jnp.clip(local[0], x0, x1), jnp.clip(local[1], y0, y1)])
        d = local - q
        dist = jnp.linalg.norm(d)
        inside = dist < 1e-6
        faces = jnp.array([local[0] - x0, x1 - local[0], local[1] - y0, y1 - local[1]])
        f = jnp.argmin(faces)
        out_local = jnp.where(inside, jnp.array([[-1.0, 0.0], [1.0, 0.0], [0.0, -1.0], [0.0, 1.0]])[f],
                              d / jnp.maximum(dist, 1e-6))  # from the box towards the agent
        pens.append(jnp.where(inside, params.agent_radius + faces[f], params.agent_radius - dist))
        ns.append(-(R @ out_local))  # the agent pushes the block away from itself
        rs.append(R @ q + org - state.block_cog)
    pts = (R @ CORNERS.T).T + org  # (8, 2) world corners
    for axis in range(2):  # static
        for centre in (WALL_LO - 2.0, WALL_HI + 2.0):  # segment centre lines at 5 and 506, radius 2
            if params.thin_walls:  # official: a 2-px capsule; a corner is pushed to whichever side it is on
                sd = pts[:, axis] - centre  # (8,) signed distance from the centre line
                side = jnp.where(sd >= 0, 1.0, -1.0)
                pens.append(2.0 - jnp.abs(sd))
                ns.append(jnp.stack([side, jnp.zeros(8)], -1)[:, ::(1 if axis == 0 else -1)])
            else:  # a solid half-plane: always pushed back into the arena
                nrm = 1.0 if centre < ARENA / 2 else -1.0
                pens.append(nrm * (centre + nrm * 2.0 - pts[:, axis]))
                ns.append(jnp.broadcast_to(jnp.zeros(2).at[axis].set(nrm), (8, 2)))
            rs.append(pts - state.block_cog)
    r = jnp.concatenate([x.reshape(-1, 2) for x in rs])
    n = jnp.concatenate([x.reshape(-1, 2) for x in ns])
    pen = jnp.concatenate([x.reshape(-1) for x in pens])
    is_agent = jnp.arange(pen.shape[0]) < 2
    return r, n, pen, is_agent


def _cross(r, n):
    return r[..., 0] * n[..., 1] - r[..., 1] * n[..., 0]


def solve_contacts(state: PushTState, params: PushTParams):
    """Sequential impulses on the block's velocity and bias velocity; returns (v, ω, v_bias, ω_bias)."""
    r, n, pen, is_agent = _contacts(state, params)
    active = pen > -SLOP  # Chipmunk keeps contacts within the slop
    rn = _cross(r, n)
    k = 1.0 / MASS + rn ** 2 / INERTIA  # (C,)
    v_agent_n = jnp.where(is_agent, n @ state.agent_vel, 0.0)  # the agent's speed along each normal
    coef = 1.0 - BIAS_RATE ** params.dt
    target_bias = jnp.where(active, coef * jnp.maximum(pen - SLOP, 0.0) / params.dt, 0.0)

    def point_n(v, w, i):  # normal velocity of the block at contact i
        return jnp.dot(v + w * jnp.array([-r[i, 1], r[i, 0]]), n[i])

    def one_pass(_, carry):
        v, w, vb, wb, jn, jb = carry

        def per_contact(i, c):
            v, w, vb, wb, jn, jb = c
            dj = (v_agent_n[i] - point_n(v, w, i)) / k[i]  # stop approach: block point at least as fast as the pusher
            new = jnp.where(active[i], jnp.maximum(jn[i] + dj, 0.0), 0.0)
            d = new - jn[i]
            v, w, jn = v + d * n[i] / MASS, w + d * rn[i] / INERTIA, jn.at[i].set(new)
            djb = (target_bias[i] - point_n(vb, wb, i)) / k[i]
            newb = jnp.where(active[i], jnp.maximum(jb[i] + djb, 0.0), 0.0)
            db = newb - jb[i]
            return v, w, vb + db * n[i] / MASS, wb + db * rn[i] / INERTIA, jn, jb.at[i].set(newb)

        return jax.lax.fori_loop(0, pen.shape[0], per_contact, (v, w, vb, wb, jn, jb))

    C = pen.shape[0]
    z2, z = jnp.zeros(2), jnp.array(0.0)
    v, w, vb, wb, _, _ = jax.lax.fori_loop(0, params.iters, one_pass, (state.block_vel, state.block_omega, z2, z,
                                                                        jnp.zeros(C), jnp.zeros(C)))
    return v, w, vb, wb


def substep(state: PushTState, target: jax.Array, params: PushTParams, bias) -> tuple[PushTState, tuple]:
    """One pymunk space.step after gym-pusht has set the agent's velocity. `bias` = (v_bias, ω_bias)
    from the previous substep (Chipmunk advances positions with v + v_bias, then resets v_bias)."""
    acc = params.k_p * (target - state.agent_pos) - params.k_v * state.agent_vel
    v_a = state.agent_vel + acc * params.dt
    vb, wb = bias
    state = state.replace(agent_vel=v_a, agent_pos=state.agent_pos + v_a * params.dt,  # (1) positions
                          block_cog=state.block_cog + (state.block_vel + vb) * params.dt,
                          block_angle=state.block_angle + (state.block_omega + wb) * params.dt)
    keep = params.damping ** params.dt  # (3) damping: 0 ** 0.01 = 0, the block starts the solve at rest
    state = state.replace(block_vel=state.block_vel * keep, block_omega=state.block_omega * keep)
    v, w, vb, wb = solve_contacts(state, params)  # (2) + (4)
    return state.replace(block_vel=v, block_omega=w), (vb, wb)


def step(state: PushTState, action: jax.Array, params: PushTParams):
    """One control step (10 substeps). Returns (state, frame uint8, info with ground truth)."""
    target = to_target(state.agent_pos, action, params)

    def body(_, c):
        return substep(c[0], target, params, c[1])

    state, _ = jax.lax.fori_loop(0, params.substeps, body, (state, (jnp.zeros(2), jnp.array(0.0))))
    state = state.replace(t=state.t + 1)
    cov = coverage(state, params)
    info = {"coverage": cov, "success": cov > 0.95, "agent_pos": state.agent_pos, "block_pose": block_pose(state)}
    return state, render(state, params), info


# ---------------------------------------------------------------- coverage and rendering

def _inside_T(local: jax.Array) -> jax.Array:
    """local (..., 2) body coordinates -> inside the T (bool)."""
    x, y = local[..., 0], local[..., 1]
    in1 = (x >= -60) & (x <= 60) & (y >= 0) & (y <= 30)
    in2 = (x >= -15) & (x <= 15) & (y >= 30) & (y <= 120)
    return in1 | in2


@functools.lru_cache(maxsize=8)
def _coverage_points_np(g: int) -> np.ndarray:
    xs = -60 + (np.arange(g) + 0.5) * 120 / g  # cell centres: no point sits on an edge of the T
    ys = (np.arange(g) + 0.5) * 120 / g
    pts = np.stack(np.meshgrid(xs, ys), -1).reshape(-1, 2)
    x, y = pts[:, 0], pts[:, 1]
    inside = ((np.abs(x) <= 60) & (y >= 0) & (y <= 30)) | ((np.abs(x) <= 15) & (y >= 30) & (y <= 120))
    return pts[inside].astype(np.float32)


def coverage_points(params: PushTParams) -> jax.Array:
    """Grid points inside the T, in body coordinates (M, 2); a constant (numpy), so it's safe under jit."""
    return jnp.asarray(_coverage_points_np(params.coverage_grid))


def coverage(state: PushTState, params: PushTParams) -> jax.Array:
    """Fraction of the goal T covered by the block (≈ area of intersection / area of the T)."""
    pts = coverage_points(params)  # (M, 2) goal-body coordinates
    gx, gy, ga = GOAL_POSE
    world = (rot(ga) @ pts.T).T + jnp.array([gx, gy])
    local = (rot(state.block_angle).T @ (world - block_origin(state)).T).T
    return jnp.mean(_inside_T(local).astype(jnp.float32))


def _box_sdf(local, box):
    c = jnp.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])
    h = jnp.array([(box[2] - box[0]) / 2, (box[3] - box[1]) / 2])
    q = jnp.abs(local - c) - h
    return jnp.linalg.norm(jnp.maximum(q, 0.0), axis=-1) + jnp.minimum(jnp.max(q, axis=-1), 0.0)


def _T_sdf(world, origin, angle):
    local = (world - origin) @ rot(angle)  # rows: R^T (w − o)
    return jnp.minimum(_box_sdf(local, BOXES[0]), _box_sdf(local, BOXES[1]))


def render(state: PushTState, params: PushTParams) -> jax.Array:
    """(S, S, 3) uint8: white arena, light-green goal T, slate-grey block, blue agent, grey walls;
    anti-aliased by a 1-pixel-wide sigmoid on signed distances (official units)."""
    S = params.image_size
    px = ARENA / S
    c = (jnp.arange(S) + 0.5) * px
    xy = jnp.stack(jnp.meshgrid(c, c), -1)  # (S, S, 2): [x, y], row = y

    def alpha(sd):
        return jax.nn.sigmoid(-sd / (0.5 * px))

    img = jnp.broadcast_to(jnp.asarray(COLOURS["bg"], jnp.float32), (S, S, 3))

    def over(img, colour, a):
        return img * (1 - a[..., None]) + jnp.asarray(colour, jnp.float32) * a[..., None]

    gx, gy, ga = GOAL_POSE
    img = over(img, COLOURS["goal"], alpha(_T_sdf(xy, jnp.array([gx, gy]), ga)))
    edge = jnp.minimum(jnp.minimum(xy[..., 0] - 5.0, 506.0 - xy[..., 0]), jnp.minimum(xy[..., 1] - 5.0, 506.0 - xy[..., 1]))
    img = over(img, COLOURS["wall"], alpha(jnp.abs(edge) - 2.0))
    img = over(img, COLOURS["block"], alpha(_T_sdf(xy, block_origin(state), state.block_angle)))
    img = over(img, COLOURS["agent"], alpha(jnp.linalg.norm(xy - state.agent_pos, axis=-1) - params.agent_radius))
    return jnp.round(img).astype(jnp.uint8)


def rollout(key: jax.Array, actions: jax.Array, params: PushTParams, state: PushTState | None = None):
    """Run a fixed action sequence (T, 2). Returns frames (T+1, S, S, 3) and ground truth (T+1, ...)."""
    if state is None:
        state, obs0 = reset(key, params)
    else:
        obs0 = render(state, params)

    def body(s, a):
        s, obs, info = step(s, a, params)
        return s, (obs, info["agent_pos"], info["block_pose"], info["coverage"])

    _, (obs, ap, bp, cov) = jax.lax.scan(body, state, actions)
    gt0 = (state.agent_pos, block_pose(state), coverage(state, params))
    return (jnp.concatenate([obs0[None], obs]), jnp.concatenate([gt0[0][None], ap]),
            jnp.concatenate([gt0[1][None], bp]), jnp.concatenate([gt0[2][None], cov]))
