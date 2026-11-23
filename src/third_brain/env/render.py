"""Analytic rendering to (S, S, 3) uint8.

Every pixel centre is tested against every shape (signed distance), and the
layers are composited in a fixed order: background → walls → free dots → agent. Later
stages add their layers in the spec's order (doors, key, ball, distractor,
occluder).

Coordinates: arena (x, y) ∈ [0, 1]², y pointing UP. Image row 0 is the top,
so pixel (row i, col j) has centre x = (j + ½)/S, y = 1 − (i + ½)/S. That way
`plt.imshow(frame, extent=(0, 1, 0, 1))` lines up with plotted positions.

Soft edges: coverage = sigmoid(−signed_distance / edge), edge = edge_px / S.
That anti-aliases the disc, so a sub-pixel move changes the image smoothly,
which gives the encoder something to learn from below pixel resolution.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from third_brain.env.state import EnvParams, EnvState


def pixel_centres(size: int) -> jax.Array:
    """(S, S, 2) arena coordinates (x, y) of each pixel centre."""
    c = (jnp.arange(size) + 0.5) / size  # (S,)
    x, y = jnp.meshgrid(c, 1.0 - c)  # row i ↦ y = 1 − c_i
    return jnp.stack([x, y], axis=-1)


def coverage(signed_dist: jax.Array, params: EnvParams) -> jax.Array:
    """Fraction of each pixel inside a shape, from its signed distance (negative = inside)."""
    if params.edge_px == 0:
        return (signed_dist < 0).astype(jnp.float32)
    return jax.nn.sigmoid(-signed_dist * params.image_size / params.edge_px)


def disc_sd(xy: jax.Array, centre: jax.Array, r: float) -> jax.Array:
    return jnp.linalg.norm(xy - centre, axis=-1) - r  # (S, S)


def rect_sd(xy: jax.Array, rect: jax.Array) -> jax.Array:
    """Signed distance to an axis-aligned rectangle (x0, y0, x1, y1)."""
    centre = (rect[:2] + rect[2:]) / 2
    half = (rect[2:] - rect[:2]) / 2
    q = jnp.abs(xy - centre) - half  # (S, S, 2)
    outside = jnp.linalg.norm(jnp.maximum(q, 0.0), axis=-1)
    inside = jnp.minimum(jnp.max(q, axis=-1), 0.0)
    return outside + inside


def over(img: jax.Array, colour, alpha: jax.Array) -> jax.Array:
    """Composite a flat colour with per-pixel alpha (S, S) over img (S, S, 3)."""
    return img * (1 - alpha[..., None]) + jnp.asarray(colour, jnp.float32) * alpha[..., None]


def render_float(state: EnvState, params: EnvParams) -> jax.Array:
    """(S, S, 3) float32 in [0, 1]."""
    s = params.image_size
    xy = pixel_centres(s)  # (S, S, 2)
    img = jnp.broadcast_to(jnp.asarray(params.background, jnp.float32), (s, s, 3))
    for rect in params.walls:  # static tuple: unrolled
        img = over(img, params.wall_colour, coverage(rect_sd(xy, jnp.asarray(rect)), params))
    for i in range(state.walls.shape[0]):  # procedural maze: this episode's walls (inactive ones are off-arena)
        img = over(img, params.wall_colour, coverage(rect_sd(xy, state.walls[i]), params))
    for rect in params.gate:  # one-way gate (always drawn)
        img = over(img, params.gate_colour, coverage(rect_sd(xy, jnp.asarray(rect)), params))
    for rect in params.door:  # locked door: drawn while closed
        img = over(img, params.door_colour, coverage(rect_sd(xy, jnp.asarray(rect)), params) * (~state.has_key))
    if params.key_pos:  # key: a square, drawn until taken
        k = jnp.asarray(params.key_pos, jnp.float32)
        sq = jnp.stack([k - params.key_radius, k + params.key_radius]).reshape(4)
        img = over(img, params.key_colour, coverage(rect_sd(xy, sq), params) * (~state.has_key))
    for i in range(params.n_dots):  # static count: unrolled; drawn under the agent
        colour = params.dot_colours[i % len(params.dot_colours)]
        if params.dot_cue:  # dim tail behind the dot: one frame then shows its direction of motion
            v = state.dots_vel[i]
            back = -v / (jnp.linalg.norm(v) + 1e-8)
            tail = state.dots_pos[i] + 1.5 * params.dot_radius * back  # sticks out ≈ 3 px behind the dot
            dim = tuple(0.45 * c for c in colour)
            img = over(img, dim, coverage(disc_sd(xy, tail, 0.65 * params.dot_radius), params))
        img = over(img, colour, coverage(disc_sd(xy, state.dots_pos[i], params.dot_radius), params))
    img = over(img, params.agent_colour, coverage(disc_sd(xy, state.agent_pos, params.r_agent), params))
    return img


def render(state: EnvState, params: EnvParams) -> jax.Array:
    """(S, S, 3) uint8."""
    return jnp.round(render_float(state, params) * 255).astype(jnp.uint8)


def to_model_input(obs: jax.Array) -> jax.Array:
    """uint8 → float32 in [0, 1], at the model boundary (environment-spec.md)."""
    return obs.astype(jnp.float32) / 255.0
