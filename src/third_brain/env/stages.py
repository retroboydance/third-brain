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


def serpentine_walls(n_walls: int = 3, gap: float = 0.2, thickness: float = 0.04) -> tuple[tuple[float, float, float, float], ...]:
    """n_walls vertical walls at x = k/(n_walls + 1), openings of width gap alternating top, bottom, top, …
    Going from the left corridor to the right one means sweeping up and down every corridor: a long
    detour (≈ 3× the straight line for 3 walls). Corridors are 1/(n_walls + 1) − thickness wide (0.21 for 3)."""
    walls = []
    for k in range(1, n_walls + 1):
        x = k / (n_walls + 1)
        x0, x1 = x - thickness / 2, x + thickness / 2
        walls.append((x0, 0.0, x1, 1.0 - gap) if k % 2 else (x0, gap, x1, 1.0))
    return tuple(walls)


def gate_key_layout(thickness: float = 0.04) -> dict:
    """Two rooms; the dividing wall has a one-way gate high up (passable left → right only) and a
    locked door low down (opens for good once the key, in the right room's top corner, is taken).
    From the right room, the way back is: fetch the key, then the door (theory-notes §12)."""
    x0, x1 = 0.5 - thickness / 2, 0.5 + thickness / 2
    return {"walls": ((x0, 0.0, x1, 0.1), (x0, 0.35, x1, 0.65), (x0, 0.9, x1, 1.0)),
            "gate": ((x0, 0.65, x1, 0.9),), "door": ((x0, 0.1, x1, 0.35),), "key_pos": (0.88, 0.88)}


LAYOUTS = ("two_rooms", "serpentine", "gate_key")


def stage2(door_center: float = 0.5, door_width: float = 0.25, layout: str = "two_rooms", **overrides) -> EnvParams:
    """Walls (environment-spec.md, Stages). layout "two_rooms": one wall with a doorway (move or resize
    it with door_center / door_width); "serpentine": three walls with alternating openings (a maze with
    one long route; door_width sets the opening)."""
    if layout == "two_rooms":
        walls = two_rooms_walls(door_center, door_width)
    elif layout == "serpentine":
        walls = serpentine_walls(gap=door_width if door_width != 0.25 else 0.2)
    elif layout == "gate_key":
        return dataclasses.replace(EnvParams(stage=2, **gate_key_layout()), **overrides)
    else:
        raise ValueError(f"unknown layout {layout!r}; have {LAYOUTS}")
    return dataclasses.replace(EnvParams(stage=2, walls=walls), **overrides)


STAGES = {1: stage1, 2: stage2}


def make_params(stage: int = 1, **overrides) -> EnvParams:
    if stage not in STAGES:
        raise NotImplementedError(f"stage {stage} not implemented yet (have {sorted(STAGES)})")
    return STAGES[stage](**overrides)
