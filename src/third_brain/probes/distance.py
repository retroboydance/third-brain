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


# --- directed lattice for layouts with a one-way gate, a door and a key (theory-notes §12) ---------------

def transition_lattice(params: EnvParams, m: int = 2):
    """Directed step graph built from the environment's own `move`: states (layer, ix, iy) with
    layer = has_key (0 only, without a key), one edge per one-step lattice offset, landing on the
    nearest lattice cell. Returns dict(xs, states (N, 3), pos (N, 2), succ (N, O) int, −1 = no move)."""
    import jax
    import jax.numpy as jnp

    from third_brain.env.dynamics import move, overlaps_wall, picks_up_key

    step = params.v_max * params.dt
    c = step / m
    r = params.r_agent
    xs = np.arange(r, 1 - r + 1e-9, c)
    G = len(xs)
    walls = np.asarray(params.walls, float).reshape(-1, 4)
    door = np.asarray(params.door, float).reshape(-1, 4)
    layers = (0, 1) if params.key_pos else (0,)
    P = np.stack(np.meshgrid(xs, xs, indexing="ij"), -1)  # (G, G, 2)
    states = []
    for k in layers:
        ok = ~_overlaps(P, walls, r)
        if k == 0 and len(door):
            ok &= ~_overlaps(P, door, r)
        states += [(k, i, j) for i, j in np.argwhere(ok)]
    states = np.array(states)  # (N, 3)
    index = -np.ones((len(layers), G, G), int)
    index[states[:, 0], states[:, 1], states[:, 2]] = np.arange(len(states))
    pos = np.stack([xs[states[:, 1]], xs[states[:, 2]]], -1).astype(np.float32)
    offsets = np.array([(dx, dy) for dx in range(-m, m + 1) for dy in range(-m, m + 1) if (dx, dy) != (0, 0)])
    acts = (offsets * c / step).astype(np.float32)  # |a| ≤ 1 per axis

    def one(p, k, a):
        q, _ = move(p, a, params, k == 1)
        return q, (k == 1) | picks_up_key(q, params)

    f = jax.jit(jax.vmap(jax.vmap(one, in_axes=(None, None, 0)), in_axes=(0, 0, None)))
    q, k2 = f(jnp.asarray(pos), jnp.asarray(states[:, 0]), jnp.asarray(acts))
    q, k2 = np.asarray(q), np.asarray(k2).astype(int)  # (N, O, 2), (N, O)
    ii = np.clip(np.rint((q[..., 0] - xs[0]) / c).astype(int), 0, G - 1)
    jj = np.clip(np.rint((q[..., 1] - xs[0]) / c).astype(int), 0, G - 1)
    dest = index[k2 if len(layers) > 1 else np.zeros_like(k2), ii, jj]  # (N, O)
    dest = np.where(dest == np.arange(len(states))[:, None], -1, dest)
    return {"xs": xs, "states": states, "pos": pos, "succ": dest, "layers": layers}


def steps_to(lat: dict, goal: int) -> np.ndarray:
    """Minimum steps from every state to `goal` (directed; inf if unreachable): reverse BFS."""
    import collections

    N = len(lat["states"])
    if "_pred" not in lat:
        pred = [[] for _ in range(N)]
        for u, row in enumerate(lat["succ"]):
            for v in row:
                if v >= 0:
                    pred[v].append(u)
        lat["_pred"] = pred
    dist = np.full(N, np.inf)
    dist[goal] = 0
    q = collections.deque([goal])
    while q:
        v = q.popleft()
        for u in lat["_pred"][v]:
            if dist[u] == np.inf:
                dist[u] = dist[v] + 1
                q.append(u)
    return dist


def nearest_state(lat: dict, p: np.ndarray, has_key: bool = False) -> int:
    xs = lat["xs"]
    k = int(has_key) if len(lat["layers"]) > 1 else 0
    cand = np.where(lat["states"][:, 0] == k)[0]
    return int(cand[np.argmin(np.abs(lat["pos"][cand] - p).sum(-1))])


def greedy_directed(cost: np.ndarray, lat: dict, start: int, goal: int, max_steps: int) -> bool:
    u = start
    for _ in range(max_steps):
        if u == goal:
            return True
        nxt = [v for v in lat["succ"][u] if v >= 0]
        if not nxt:
            return False
        best = min(nxt, key=lambda v: cost[v])
        if cost[best] >= cost[u]:
            return False
        u = best
    return u == goal
