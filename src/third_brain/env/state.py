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
    # one-way gate, locked door and key (stage 2 layout "gate_key"; theory-notes §12)
    gate: tuple[Rect, ...] = ()  # passable only moving right (+x); solid otherwise
    door: tuple[Rect, ...] = ()  # solid until the agent has the key
    key_pos: tuple[float, ...] = ()  # (x, y) of the key; touching it picks it up for good
    key_radius: float = 0.04
    p_start_key: float = 0.5  # chance an episode starts with the key already taken (data coverage)
    # procedurally generated mazes (stage 2 layout "procedural"): candidate wall segments on a cell
    # grid, one bitmask per layout in the bank; each episode draws a layout (state.walls)
    maze_segments: tuple[Rect, ...] = ()
    maze_masks: tuple[int, ...] = ()
    goal_mode: str = "any"  # "any": uniform free position; "other_room": opposite side of x = 0.5 from the agent (stage 2)
    # free dots (H5 test): independent moving discs, unaffected by actions; 0 = none
    n_dots: int = 0
    dot_radius: float = 0.04
    dot_rho: float = 0.9  # AR(1) correlation of dot velocity per step
    dot_sigma: float = 0.6  # stationary std of each dot velocity component (agent: v_max = 1)
    dot_motion: str = "random"  # "random" (AR(1) velocity) or "billiard" (constant speed, elastic collisions)
    dot_speed: float = 0.6  # billiard: initial speed of every dot (0.03 per step); collisions conserve total energy
    dot_cue: bool = False  # draw a dim tail behind each dot, so one frame shows its direction of motion
    dot_collide: bool = True  # billiard: dots bounce off each other (False: they pass through; ablation)
    dot_apart: bool = False  # random motion: start dots non-overlapping, as billiards always do (ablation)
    # rendering
    edge_px: float = 0.5  # soft-edge width in pixels (anti-aliasing); 0 → hard edges
    background: tuple[float, float, float] = (0.10, 0.10, 0.12)
    wall_colour: tuple[float, float, float] = (0.55, 0.55, 0.58)
    agent_colour: tuple[float, float, float] = (0.98, 0.76, 0.20)
    gate_colour: tuple[float, float, float] = (0.30, 0.75, 0.40)
    door_colour: tuple[float, float, float] = (0.70, 0.42, 0.20)
    key_colour: tuple[float, float, float] = (0.35, 0.85, 1.00)
    dot_colours: tuple[tuple[float, float, float], ...] = (
        (0.20, 0.80, 0.90), (0.90, 0.30, 0.80), (0.30, 0.85, 0.30),
        (0.90, 0.25, 0.20), (0.35, 0.45, 0.95), (0.90, 0.90, 0.90),
    )  # dot i uses colour i mod 6; all distinct from the agent's yellow

    @property
    def walls_array(self) -> jax.Array:
        return jnp.asarray(self.walls, jnp.float32).reshape(-1, 4)  # (W, 4)


@struct.dataclass
class EnvState:
    agent_pos: jax.Array  # (2,) in [0, 1]²
    agent_vel: jax.Array  # (2,) actual velocity over the last step (after collisions)
    goal_pos: jax.Array  # (2,) not rendered; for evaluation (success) and goal images
    t: jax.Array  # () int32
    dots_pos: jax.Array = dataclasses.field(default_factory=lambda: jnp.zeros((0, 2)))  # (n_dots, 2)
    dots_vel: jax.Array = dataclasses.field(default_factory=lambda: jnp.zeros((0, 2)))  # (n_dots, 2)
    has_key: jax.Array = dataclasses.field(default_factory=lambda: jnp.array(False))  # () key taken, door open
    goal_has_key: jax.Array = dataclasses.field(default_factory=lambda: jnp.array(False))  # () key state of the goal image
    walls: jax.Array = dataclasses.field(default_factory=lambda: jnp.zeros((0, 4)))  # (S, 4) procedural mazes: this episode's walls (inactive segments parked off the arena)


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
    dots_pos: jax.Array  # (n_dots, 2) free dots (H5 test); (0, 2) if none
    dots_vel: jax.Array  # (n_dots, 2)
    has_key: jax.Array  # () stage 2 "gate_key": key taken (False otherwise)
    walls: jax.Array  # (S, 4) stage 2 "procedural": this episode's walls ((0, 4) otherwise)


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
        dots_pos=state.dots_pos,
        dots_vel=state.dots_vel,
        has_key=state.has_key,
        walls=state.walls,
    )
