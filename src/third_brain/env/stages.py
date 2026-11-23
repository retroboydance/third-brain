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


OFF_ARENA = (-10.0, -10.0, -9.9, -9.9)  # where inactive maze segments are parked (never touched, never drawn)


def maze_segments(cells: int = 4, thickness: float = 0.04) -> list[tuple[float, float, float, float]]:
    """Candidate wall segments between neighbouring cells of a cells × cells grid: vertical ones
    first (between columns i and i+1, row j), then horizontal (between rows j and j+1, column i).
    Each is extended by half the thickness at both ends so corners close."""
    h, s = thickness / 2, 1.0 / cells
    segs = []
    for i in range(cells - 1):
        for j in range(cells):
            x = (i + 1) * s
            segs.append((x - h, max(j * s - h, 0.0), x + h, min((j + 1) * s + h, 1.0)))
    for j in range(cells - 1):
        for i in range(cells):
            y = (j + 1) * s
            segs.append((max(i * s - h, 0.0), y - h, min((i + 1) * s + h, 1.0), y + h))
    return segs


def maze_bank(cells: int = 4, n: int = 512, seed: int = 0, extra: int = 2, exclude: frozenset = frozenset()) -> tuple[int, ...]:
    """n distinct maze layouts as bitmasks over maze_segments(cells) (bit k = segment k present).
    Each is a random spanning-tree maze (randomised Kruskal: every cell reachable, one route) with
    `extra` further segments removed, so some layouts have loops. Layouts in `exclude` are skipped
    (held-out test banks exclude the training bank)."""
    import numpy as np

    rng = np.random.default_rng(seed)
    nv = (cells - 1) * cells
    pairs = [(i * cells + j, (i + 1) * cells + j) for i in range(cells - 1) for j in range(cells)] + \
            [(i * cells + j, i * cells + j + 1) for j in range(cells - 1) for i in range(cells)]
    assert len(pairs) == 2 * nv
    out, seen = [], set(exclude)
    while len(out) < n:
        parent = list(range(cells * cells))

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        present = np.ones(len(pairs), bool)
        for k in rng.permutation(len(pairs)):
            a, b = find(pairs[k][0]), find(pairs[k][1])
            if a != b:
                parent[a] = b
                present[k] = False  # remove the wall: joins two regions
        on = np.where(present)[0]
        present[rng.choice(on, min(extra, len(on)), replace=False)] = False
        mask = int(sum(1 << int(k) for k in np.where(present)[0]))
        if mask not in seen:
            seen.add(mask)
            out.append(mask)
    return tuple(out)


def procedural(cells: int = 4, n_layouts: int = 512, maze_seed: int = 0, extra: int = 2, **overrides) -> EnvParams:
    """Stage 2 layout "procedural": every episode draws one of n_layouts random mazes. maze_seed ≠ 0
    gives a held-out bank (layouts of seed 0 excluded), for testing on mazes never trained on."""
    exclude = frozenset(maze_bank(cells, n_layouts, 0, extra)) if maze_seed != 0 else frozenset()
    return dataclasses.replace(EnvParams(stage=2, maze_segments=tuple(maze_segments(cells)),
                                         maze_masks=maze_bank(cells, n_layouts, maze_seed, extra, exclude)), **overrides)


LAYOUTS = ("two_rooms", "serpentine", "gate_key", "procedural")


def stage2(door_center: float = 0.5, door_width: float = 0.25, layout: str = "two_rooms", maze_cells: int = 5,
           maze_layouts: int = 512, maze_seed: int = 0, maze_extra: int = 1, **overrides) -> EnvParams:
    """Walls (environment-spec.md, Stages). layout "two_rooms": one wall with a doorway (move or resize
    it with door_center / door_width); "serpentine": three walls with alternating openings (a maze with
    one long route; door_width sets the opening)."""
    if layout == "two_rooms":
        walls = two_rooms_walls(door_center, door_width)
    elif layout == "serpentine":
        walls = serpentine_walls(gap=door_width if door_width != 0.25 else 0.2)
    elif layout == "procedural":
        return procedural(maze_cells, maze_layouts, maze_seed, maze_extra, **overrides)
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
