"""Environment parameters (static) and state / ground truth (pytrees).

`EnvParams` is a frozen, hashable dataclass: pass it as a static argument to
`jax.jit` (or close over it). Every distinct EnvParams compiles once.

`EnvState` and `GroundTruth` are `flax.struct` pytrees, so they go through
jit / vmap / scan. GroundTruth has every field the spec lists for every
stage; fields for objects a stage doesn't have are zeros / False / −1, so all
stages share one shape and the probe code is stage-agnostic.
"""

from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
from flax import struct

Rect = tuple[float, float, float, float]  # (x0, y0, x1, y1) in arena units


@dataclasses.dataclass(frozen=True)
class EnvParams:
    stage: int = 1
    # world
    image_size: int = 64
    r_agent: float = 0.05  # ≈ 3.2 px radius at 64 px
    v_max: float = 1.0  # arena widths per unit time
    dt: float = 0.05  # so max displacement per step = v_max·dt = 0.05
    episode_len: int = 100  # T
    walls: tuple[Rect, ...] = ()  # stage 1: none
    goal_radius: float = 0.08  # success if ‖agent − goal‖ < goal_radius (evaluation only)
    # rendering
    edge_px: float = 0.5  # soft-edge width in pixels (anti-aliasing); 0 → hard edges
    background: tuple[float, float, float] = (0.10, 0.10, 0.12)
    wall_colour: tuple[float, float, float] = (0.55, 0.55, 0.58)
    agent_colour: tuple[float, float, float] = (0.98, 0.76, 0.20)

    @property
    def walls_array(self) -> jax.Array:
        return jnp.asarray(self.walls, jnp.float32).reshape(-1, 4)  # (W, 4)


@struct.dataclass
class EnvState:
    agent_pos: jax.Array  # (2,) in [0, 1]²
    agent_vel: jax.Array  # (2,) actual velocity over the last step (after collisions)
    goal_pos: jax.Array  # (2,) not rendered; for evaluation (success) and goal images
    t: jax.Array  # () int32


@struct.dataclass
class GroundTruth:
    """Logged every step. For evaluation and probes only, never a training loss."""

    agent_pos: jax.Array  # (2,)
    agent_vel: jax.Array  # (2,)
    ball_pos: jax.Array  # (2,)  stage ≥ 4
    ball_vel: jax.Array  # (2,)  stage ≥ 4
    ball_visible: jax.Array  # ()   stage ≥ 4
    distractor_pos: jax.Array  # (2,) stage ≥ 3
    key_colour: jax.Array  # ()   stage 5, −1 if none
    key_visible: jax.Array  # ()   stage 5
    doors_visible: jax.Array  # ()   stage 5
    t: jax.Array  # ()


def ground_truth(state: EnvState) -> GroundTruth:
    zeros2 = jnp.zeros(2, jnp.float32)
    false = jnp.array(False)
    return GroundTruth(
        agent_pos=state.agent_pos,
        agent_vel=state.agent_vel,
        ball_pos=zeros2,
        ball_vel=zeros2,
        ball_visible=false,
        distractor_pos=zeros2,
        key_colour=jnp.array(-1, jnp.int32),
        key_visible=false,
        doors_visible=false,
        t=state.t,
    )
