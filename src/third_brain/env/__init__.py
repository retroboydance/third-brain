"""Key-and-door environment (pure JAX). See docs/environment-spec.md."""

from third_brain.env.core import goal_observation, reset, sample_free_position, step
from third_brain.env.render import render, render_float, to_model_input
from third_brain.env.stages import maze_bank, maze_segments, make_params, serpentine_walls, stage1, stage2, two_rooms_walls
from third_brain.env.state import EnvParams, EnvState, GroundTruth, ground_truth

__all__ = [
    "EnvParams",
    "EnvState",
    "GroundTruth",
    "goal_observation",
    "ground_truth",
    "make_params",
    "render",
    "render_float",
    "reset",
    "sample_free_position",
    "stage1",
    "serpentine_walls",
    "stage2",
    "two_rooms_walls",
    "step",
    "to_model_input",
]
