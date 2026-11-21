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

from third_brain.env.dynamics import billiard_step, move, move_dots, overlaps_wall, place_apart
from third_brain.env.render import render
from third_brain.env.state import EnvParams, EnvState, ground_truth

Info = dict[str, Any]


def sample_free_position(key: jax.Array, params: EnvParams, n_tries: int = 32) -> jax.Array:
    """Uniform position where the agent disc fits (inside the arena, off the walls).

    Rejection sampling with a fixed number of tries (static shapes): draw
    n_tries candidates and keep the first free one. With no walls the first
    is always free.
    """
    r = params.r_agent
    cand = jax.random.uniform(key, (n_tries, 2), minval=r, maxval=1.0 - r)  # (n_tries, 2)
    free = ~jax.vmap(lambda p: overlaps_wall(p, params.walls_array, r))(cand)  # (n_tries,)
    return cand[jnp.argmax(free)]


def sample_goal(key: jax.Array, params: EnvParams, agent_pos: jax.Array, n_tries: int = 64) -> jax.Array:
    """goal_mode "any": sample_free_position (unchanged, so stage 1 episodes are the same).
    "other_room": a free position on the other side of x = 0.5 from the agent, so reaching it
    means going through the doorway (stage 2)."""
    if params.goal_mode == "any":
        return sample_free_position(key, params)
    if params.goal_mode != "other_room":
        raise ValueError(f"unknown goal_mode {params.goal_mode!r}")
    r = params.r_agent
    cand = jax.random.uniform(key, (n_tries, 2), minval=r, maxval=1.0 - r)  # (n_tries, 2)
    free = ~jax.vmap(lambda p: overlaps_wall(p, params.walls_array, r))(cand)
    other = (cand[:, 0] > 0.5) != (agent_pos[0] > 0.5)
    return cand[jnp.argmax(free & other)]


def reset(key: jax.Array, params: EnvParams) -> tuple[EnvState, jax.Array]:
    k_agent, k_goal = jax.random.split(key)  # unchanged from before dots existed: same seeds, same episodes
    agent_pos = sample_free_position(k_agent, params)
    state = EnvState(
        agent_pos=agent_pos,
        agent_vel=jnp.zeros(2, jnp.float32),
        goal_pos=sample_goal(k_goal, params, agent_pos),
        t=jnp.array(0, jnp.int32),
    )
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
    pos, vel = move(state.agent_pos, action, params)
    state = state.replace(agent_pos=pos, agent_vel=vel, t=state.t + 1)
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
    return render(state.replace(agent_pos=state.goal_pos), params)
