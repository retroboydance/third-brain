"""The environment API from environment-spec.md:

    reset(key, params)                -> (state, obs)
    step(key, state, action, params)  -> (state, obs, info)
    render(state, params)             -> (64, 64, 3) uint8

`info` = {"gt": GroundTruth, "success": bool}. Both are for evaluation only.
All functions are pure and jit-able with `params` static.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp

from third_brain.env.dynamics import billiard_step, move, move_dots, overlaps_wall, picks_up_key, place_apart
from third_brain.env.render import render
from third_brain.env.state import EnvParams, EnvState, ground_truth

Info = dict[str, Any]


def sample_free_position(key: jax.Array, params: EnvParams, n_tries: int = 32, walls: jax.Array | None = None) -> jax.Array:
    """Uniform position where the agent disc fits (inside the arena, off the walls).

    Rejection sampling with a fixed number of tries (static shapes): draw
    n_tries candidates and keep the first free one. With no walls the first
    is always free.
    """
    r = params.r_agent
    cand = jax.random.uniform(key, (n_tries, 2), minval=r, maxval=1.0 - r)  # (n_tries, 2)
    solid = _solid(params) if walls is None else walls
    free = ~jax.vmap(lambda p: overlaps_wall(p, solid, r))(cand)  # (n_tries,)
    return cand[jnp.argmax(free)]


def episode_walls(key: jax.Array, params: EnvParams) -> jax.Array:
    """Procedural mazes: draw one layout of the bank. (S, 4) rects, inactive segments off the arena."""
    from third_brain.env.stages import OFF_ARENA

    seg = jnp.asarray(params.maze_segments, jnp.float32)  # (S, 4)
    S = seg.shape[0]
    masks = jnp.asarray([[(m >> k) & 1 for k in range(S)] for m in params.maze_masks], bool)  # (L, S)
    on = masks[jax.random.randint(key, (), 0, masks.shape[0])]
    return jnp.where(on[:, None], seg, jnp.asarray(OFF_ARENA, jnp.float32))


def _solid(params: EnvParams) -> jax.Array:
    """Walls plus gate and door rectangles: never start or put a goal inside any of them."""
    rects = params.walls + params.gate + params.door
    return jnp.asarray(rects, jnp.float32).reshape(-1, 4)


def sample_side(key: jax.Array, params: EnvParams, right: bool, n_tries: int = 64) -> jax.Array:
    """Free position with x > 0.5 (right) or x < 0.5 (left), off every solid rectangle and the key."""
    r = params.r_agent
    cand = jax.random.uniform(key, (n_tries, 2), minval=r, maxval=1.0 - r)
    ok = ~jax.vmap(lambda p: overlaps_wall(p, _solid(params), r))(cand) & ((cand[:, 0] > 0.5) == right)
    if params.key_pos:
        ok = ok & ~jax.vmap(lambda p: picks_up_key(p, params))(cand)
    return cand[jnp.argmax(ok)]


def sample_goal(key: jax.Array, params: EnvParams, agent_pos: jax.Array, n_tries: int = 64) -> jax.Array:
    """goal_mode "any": sample_free_position (unchanged, so stage 1 episodes are the same).
    "other_room": a free position on the other side of x = 0.5 from the agent, so reaching it
    means going through the doorway (stage 2)."""
    if params.key_pos and params.goal_mode in ("any", "other_room"):
        # Key layouts: never put the goal on the key (touching it takes it, so a goal image with the key
        # still there and the agent on it is an impossible state).
        if params.goal_mode == "other_room":
            return jnp.where(agent_pos[0] > 0.5, sample_side(key, params, right=False),
                             sample_side(key, params, right=True))
        return jnp.where(jax.random.bernoulli(jax.random.fold_in(key, 3)), sample_side(key, params, right=False),
                         sample_side(key, params, right=True))
    if params.goal_mode == "any":
        return sample_free_position(key, params)
    if params.goal_mode == "gate_test":  # the agent starts on the right (reset): goal on the left
        return sample_side(key, params, right=False)
    if params.goal_mode != "other_room":
        raise ValueError(f"unknown goal_mode {params.goal_mode!r}")
    r = params.r_agent
    cand = jax.random.uniform(key, (n_tries, 2), minval=r, maxval=1.0 - r)  # (n_tries, 2)
    free = ~jax.vmap(lambda p: overlaps_wall(p, params.walls_array, r))(cand)
    other = (cand[:, 0] > 0.5) != (agent_pos[0] > 0.5)
    return cand[jnp.argmax(free & other)]


def reset(key: jax.Array, params: EnvParams) -> tuple[EnvState, jax.Array]:
    k_agent, k_goal = jax.random.split(key)  # unchanged from before dots existed: same seeds, same episodes
    if params.maze_masks:  # procedural maze: this episode's layout, then start and goal off its walls
        walls = episode_walls(jax.random.fold_in(key, 4), params)
        agent_pos = sample_free_position(k_agent, params, walls=walls)
        state = EnvState(agent_pos=agent_pos, agent_vel=jnp.zeros(2, jnp.float32),
                         goal_pos=sample_free_position(k_goal, params, walls=walls), t=jnp.array(0, jnp.int32),
                         walls=walls)
        return state, render(state, params)
    if params.goal_mode == "gate_test":  # §12 test: start in the right room without the key, goal on the left
        agent_pos = sample_side(k_agent, params, right=True)
    else:
        agent_pos = sample_free_position(k_agent, params)
    state = EnvState(
        agent_pos=agent_pos,
        agent_vel=jnp.zeros(2, jnp.float32),
        goal_pos=sample_goal(k_goal, params, agent_pos),
        t=jnp.array(0, jnp.int32),
    )
    if params.key_pos:  # static: key layouts. Separate stream (fold_in), so other layouts are unchanged
        if params.goal_mode == "gate_test":
            has_key = jnp.array(False)
        else:
            has_key = (jax.random.uniform(jax.random.fold_in(key, 2)) < params.p_start_key) | \
                picks_up_key(state.agent_pos, params)
        # The goal image shows the key state the shortest route ends in: right → left needs the key.
        need = (state.agent_pos[0] > 0.5) & (state.goal_pos[0] < 0.5)
        state = state.replace(has_key=has_key, goal_has_key=has_key | need)
    if params.n_dots:  # static
        k_pos, k_vel = jax.random.split(jax.random.fold_in(key, 1))
        r = params.dot_radius
        if params.dot_motion == "billiard":  # non-overlapping, random directions, fixed speed
            angle = jax.random.uniform(k_vel, (params.n_dots,), maxval=2 * jnp.pi)
            state = state.replace(dots_pos=place_apart(k_pos, params.n_dots, r),
                                  dots_vel=params.dot_speed * jnp.stack([jnp.cos(angle), jnp.sin(angle)], -1))
        elif params.dot_motion == "random":
            start = place_apart(k_pos, params.n_dots, r) if params.dot_apart else \
                jax.random.uniform(k_pos, (params.n_dots, 2), minval=r, maxval=1 - r)
            state = state.replace(
                dots_pos=start,
                dots_vel=params.dot_sigma * jax.random.normal(k_vel, (params.n_dots, 2)),
            )
        else:
            raise ValueError(f"unknown dot_motion {params.dot_motion!r}")
    return state, render(state, params)


def step(key: jax.Array, state: EnvState, action: jax.Array, params: EnvParams) -> tuple[EnvState, jax.Array, Info]:
    """`key` drives the free dots (if any) and, in later stages, the distractor and flicker.
    The agent's own dynamics are deterministic."""
    pos, vel = move(state.agent_pos, action, params, state.has_key, state.walls if params.maze_masks else None)
    state = state.replace(agent_pos=pos, agent_vel=vel, t=state.t + 1)
    if params.key_pos:  # static
        state = state.replace(has_key=state.has_key | picks_up_key(pos, params))
    if params.n_dots:  # static
        if params.dot_motion == "billiard":  # static
            dp, dv = billiard_step(state.dots_pos, state.dots_vel, params)
        else:
            dp, dv = move_dots(key, state.dots_pos, state.dots_vel, params)
        state = state.replace(dots_pos=dp, dots_vel=dv)
    info = {
        "gt": ground_truth(state),
        "success": jnp.linalg.norm(state.agent_pos - state.goal_pos) < params.goal_radius,
    }
    return state, render(state, params), info


def goal_observation(state: EnvState, params: EnvParams) -> jax.Array:
    """The goal image for planning: the scene with the agent drawn at goal_pos."""
    return render(state.replace(agent_pos=state.goal_pos, has_key=state.goal_has_key), params)
