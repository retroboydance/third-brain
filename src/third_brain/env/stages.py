"""Stage presets. Each stage adds one thing (environment-spec.md, Stages).

Stages 1–2 exist; later stages add fields to EnvParams/EnvState and a preset here.
"""

from __future__ import annotations

import dataclasses

from third_brain.env.state import EnvParams


def stage1(**overrides) -> EnvParams:
    """Agent only, empty room."""
    return dataclasses.replace(EnvParams(stage=1), **overrides)


def two_rooms_walls(door_center: float = 0.5, door_width: float = 0.25, wall_x: float = 0.5,
                    thickness: float = 0.04) -> tuple[tuple[float, float, float, float], ...]:
    """A vertical wall at x = wall_x splitting the arena, with one doorway of width door_width
    (centre door_center). The agent's diameter is 0.1, so the default doorway leaves 0.15 of play."""
    x0, x1 = wall_x - thickness / 2, wall_x + thickness / 2
    y0, y1 = door_center - door_width / 2, door_center + door_width / 2
    if not (0.0 < y0 < y1 < 1.0):
        raise ValueError(f"doorway [{y0}, {y1}] must lie inside (0, 1)")
    return ((x0, 0.0, x1, y0), (x0, y1, x1, 1.0))


def stage2(door_center: float = 0.5, door_width: float = 0.25, **overrides) -> EnvParams:
    """Two rooms with a doorway (environment-spec.md, Stages). Layouts: move or resize the doorway."""
    return dataclasses.replace(EnvParams(stage=2, walls=two_rooms_walls(door_center, door_width)), **overrides)


STAGES = {1: stage1, 2: stage2}


def make_params(stage: int = 1, **overrides) -> EnvParams:
    if stage not in STAGES:
        raise NotImplementedError(f"stage {stage} not implemented yet (have {sorted(STAGES)})")
    return STAGES[stage](**overrides)
