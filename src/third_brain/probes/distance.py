"""Ground-truth step distances in the continuous arena, for evaluating learned costs
(theory-notes §11). Evaluation only: never a training signal.

The agent moves at most v_max·dt = 0.05 per axis per step. On a lattice of cell
size c = 0.05 / m, one step reaches any cell offset (dx, dy) with |dx|, |dy| ≤ m
whose straight segment keeps the disc off the walls. Breadth-first search on that
lattice gives the minimum number of steps between cells (exact up to the lattice:
one step at most).
"""

from __future__ import annotations

import numpy as np

from third_brain.env import EnvParams


def _overlaps(points: np.ndarray, walls: np.ndarray, r: float) -> np.ndarray:
    """points (..., 2) -> (...) bool: disc of radius r overlaps any wall (W, 4)."""
    if len(walls) == 0:
        return np.zeros(points.shape[:-1], bool)
    closest = np.clip(points[..., None, :], walls[:, :2], walls[:, 2:])  # (..., W, 2)
    return (((points[..., None, :] - closest) ** 2).sum(-1) < r**2).any(-1)


def step_lattice(params: EnvParams, m: int = 2):
    """Free lattice cells and, per one-step offset, which cells can make that move.
    Returns xs (G,), free (G, G) [x, y], offsets list, can_move (O, G, G)."""
    step = params.v_max * params.dt
    c = step / m
    r = params.r_agent
    xs = np.arange(r, 1 - r + 1e-9, c)
    G = len(xs)
    P = np.stack(np.meshgrid(xs, xs, indexing="ij"), -1)  # (G, G, 2), [x, y]
    walls = np.asarray(params.walls, float).reshape(-1, 4)
    free = ~_overlaps(P, walls, r)
    offsets = [(dx, dy) for dx in range(-m, m + 1) for dy in range(-m, m + 1) if (dx, dy) != (0, 0)]
    can = np.zeros((len(offsets), G, G), bool)
    for o, (dx, dy) in enumerate(offsets):
        ok = np.zeros((G, G), bool)
        xa, xb = max(0, -dx), G - max(0, dx)
        ya, yb = max(0, -dy), G - max(0, dy)
        ok[xa:xb, ya:yb] = free[xa:xb, ya:yb] & free[xa + dx:xb + dx, ya + dy:yb + dy]
        for t in np.linspace(0, 1, 5)[1:-1]:  # segment check: the disc stays off the walls in between
            mid = P + t * c * np.array([dx, dy])
            ok &= ~_overlaps(mid, walls, r)
        can[o] = ok
    return xs, free, offsets, can


def bfs_steps(free: np.ndarray, offsets, can: np.ndarray, source: tuple[int, int]) -> np.ndarray:
    """Minimum steps from source cell to every cell (G, G); inf where unreachable. Vectorised
    frontier expansion: one iteration per step."""
    G = free.shape[0]
    dist = np.full((G, G), np.inf)
    dist[source] = 0
    frontier = np.zeros((G, G), bool)
    frontier[source] = True
    k = 0
    while frontier.any():
        k += 1
        new = np.zeros((G, G), bool)
        for o, (dx, dy) in enumerate(offsets):
            src = frontier & can[o]  # cells in the frontier that can make this move
            xa, xb = max(0, -dx), G - max(0, dx)
            ya, yb = max(0, -dy), G - max(0, dy)
            new[xa + dx:xb + dx, ya + dy:yb + dy] |= src[xa:xb, ya:yb]
        new &= np.isinf(dist)
        dist[new] = k
        frontier = new
    return dist


def nearest_cell(xs: np.ndarray, p: np.ndarray) -> tuple[int, int]:
    return int(np.abs(xs - p[0]).argmin()), int(np.abs(xs - p[1]).argmin())


def greedy_descent(cost: np.ndarray, free: np.ndarray, offsets, can: np.ndarray, start, goal, max_steps: int) -> bool:
    """Follow the lattice move that most decreases cost (G, G) (strictly); success = reaching goal."""
    u = start
    for _ in range(max_steps):
        if u == goal:
            return True
        best, best_c = None, cost[u]
        for o, (dx, dy) in enumerate(offsets):
            if can[o][u]:
                v = (u[0] + dx, u[1] + dy)
                if cost[v] < best_c:
                    best, best_c = v, cost[v]
        if best is None:
            return False
        u = best
    return u == goal
