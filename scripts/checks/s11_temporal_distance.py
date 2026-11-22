"""§11 A planning cost that counts steps: shortest-path distance as the largest
metric that is ≤ 1 on every transition.

    uv run python scripts/checks/s11_temporal_distance.py

A small two-room grid (stage 2 in miniature): cells on an n × n lattice, a wall
column with a doorway, king moves (the 8 neighbours, no corner cutting), so one
step covers one cell along x, y or a diagonal: the grid analogue of the agent's
action box, |Δx|, |Δy| ≤ v_max·dt.

Checks:
  1. Theorem (§11): the shortest-path distance d_G satisfies d ≤ 1 on edges and the
     triangle inequality, and a learned feasible metric never exceeds it.
  2. Candidate planning costs, compared with d_G on pairs in different rooms:
       straight line    Chebyshev distance ignoring the wall (what the probe/oracle cost is)
       hitting time     random-walk expected steps to the goal (what random-data time gaps measure)
       learned ℓ∞, ℓ2   d(u, v) = ‖φ(u) − φ(v)‖ with φ a free table, trained only from
                        transitions (≤ 1) and random pairs (maximise): the §11 objective
     Each is scored by greedy descent (move to the neighbour with the lowest cost to
     the goal; success if it arrives), by Spearman ρ with d_G, and by mean relative error.
"""

from __future__ import annotations

import collections

import matplotlib

matplotlib.use("Agg")
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import optax  # noqa: E402

try:
    from _common import Result, main  # noqa: E402
except ImportError:
    from ._common import Result, main  # noqa: E402

TITLE = "§11 Shortest-path distance = the largest metric with d ≤ 1 per step"
MOVES = [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if (dx, dy) != (0, 0)]


def two_rooms(n: int) -> np.ndarray:
    """Free-cell mask (n, n), indexed [x, y]: a wall column in the middle with a doorway of n // 5 cells."""
    free = np.ones((n, n), bool)
    c, w = n // 2, max(n // 5, 1)
    lo = (n - w) // 2
    free[c, :lo] = False
    free[c, lo + w:] = False
    return free


def graph(free: np.ndarray):
    """Nodes (N, 2) and adjacency lists; a diagonal move needs both orthogonal cells free."""
    n = free.shape[0]
    cells = np.argwhere(free)
    index = -np.ones_like(free, int)
    index[tuple(cells.T)] = np.arange(len(cells))
    nbrs = []
    for x, y in cells:
        out = []
        for dx, dy in MOVES:
            u, v = x + dx, y + dy
            if 0 <= u < n and 0 <= v < n and free[u, v] and free[u, y] and free[x, v]:
                out.append(index[u, v])
        nbrs.append(out)
    return cells, nbrs


def bfs_all(nbrs) -> np.ndarray:
    N = len(nbrs)
    dist = np.full((N, N), np.inf)
    for s in range(N):
        dist[s, s] = 0
        q = collections.deque([s])
        while q:
            u = q.popleft()
            for v in nbrs[u]:
                if dist[s, v] == np.inf:
                    dist[s, v] = dist[s, u] + 1
                    q.append(v)
    return dist


def hitting_times(nbrs, goals) -> np.ndarray:
    """h[g, u] = expected steps for the simple random walk from u to first reach g:
    h(g) = 0, h(u) = 1 + mean_{v ~ u} h(v). One linear solve per goal."""
    N = len(nbrs)
    P = np.zeros((N, N))
    for u, out in enumerate(nbrs):
        P[u, out] = 1 / len(out)
    H = np.zeros((len(goals), N))
    for i, g in enumerate(goals):
        keep = np.arange(N) != g
        A = np.eye(N - 1) - P[np.ix_(keep, keep)]
        H[i, keep] = np.linalg.solve(A, np.ones(N - 1))
    return H


def learn_metric(cells, nbrs, norm: str, dim: int, steps: int, seed: int) -> np.ndarray:
    """§11 objective with a free embedding table φ (N, dim):
        maximise  E_{random pairs} d(u, v)    subject to   d(u, v) ≤ 1 on every edge,
    with d = ‖φ(u) − φ(v)‖ (so symmetry and the triangle inequality hold by construction)
    and the constraint as a squared penalty with a dual-ascent multiplier."""
    N = len(cells)
    edges = np.array([(u, v) for u, out in enumerate(nbrs) for v in out])  # (E, 2)
    key = jax.random.key(seed)
    phi = 0.1 * jax.random.normal(key, (N, dim))

    def dist(a, b):
        diff = a - b
        if norm == "linf":
            return jnp.max(jnp.abs(diff), -1)
        return jnp.sqrt(jnp.sum(diff**2, -1) + 1e-12)

    def loss(phi, mu, pairs):
        d_pairs = dist(phi[pairs[:, 0]], phi[pairs[:, 1]])
        viol = jax.nn.relu(dist(phi[edges[:, 0]], phi[edges[:, 1]]) - 1.0)
        pen = jnp.mean(viol**2)
        return -jnp.mean(d_pairs) + mu * pen, pen

    opt = optax.adam(optax.cosine_decay_schedule(3e-2, steps, alpha=0.01))  # settle at the end
    state = opt.init(phi)

    @jax.jit
    def step(phi, state, mu, key):
        pairs = jax.random.randint(key, (1024, 2), 0, N)
        (val, pen), g = jax.value_and_grad(loss, has_aux=True)(phi, mu, pairs)
        upd, state = opt.update(g, state)
        return optax.apply_updates(phi, upd), state, mu + 2000.0 * pen  # dual ascent on the multiplier

    mu = jnp.array(10.0)
    for i in range(steps):
        phi, state, mu = step(phi, state, mu, jax.random.fold_in(key, i))
    phi = np.asarray(phi)
    diff = phi[:, None] - phi[None]
    return np.abs(diff).max(-1) if norm == "linf" else np.sqrt((diff**2).sum(-1))


def greedy_success(cost_to_goal: np.ndarray, nbrs, starts, goal: int, max_steps: int) -> np.ndarray:
    """cost_to_goal (N,): from each start, move to the neighbour with the lowest cost (strictly lower than
    the current node's, else stuck). Success = reaching the goal within max_steps."""
    ok = []
    for s in starts:
        u = s
        for _ in range(max_steps):
            if u == goal:
                break
            best = min(nbrs[u], key=lambda v: cost_to_goal[v])
            if cost_to_goal[best] >= cost_to_goal[u]:
                break
            u = best
        ok.append(u == goal)
    return np.array(ok)


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def run(small: bool = False, seed: int = 0):
    n = 13 if small else 21
    steps = 1500 if small else 4000
    free = two_rooms(n)
    cells, nbrs = graph(free)
    N = len(cells)
    dG = bfs_all(nbrs)
    rng = np.random.default_rng(seed)
    left = np.where(cells[:, 0] < n // 2)[0]
    right = np.where(cells[:, 0] > n // 2)[0]
    goals = rng.choice(right, 6 if small else 12, replace=False)

    # 1. the theorem's two conditions for d_G, and "every feasible metric is below d_G"
    edge_d = np.array([dG[u, v] for u, out in enumerate(nbrs) for v in out])
    tri = rng.integers(0, N, (20000, 3))
    tri_viol = np.maximum(dG[tri[:, 0], tri[:, 2]] - dG[tri[:, 0], tri[:, 1]] - dG[tri[:, 1], tri[:, 2]], 0).max()

    costs = {"straight line": np.abs(cells[:, None] - cells[None]).max(-1).astype(float)}
    H = hitting_times(nbrs, goals)
    learned = {f"learned {nm}": learn_metric(cells, nbrs, nm, 32 if small else 64, steps, seed) for nm in ("linf", "l2")}
    costs.update(learned)

    rows = {}
    for name in ["shortest path", "straight line", "hitting time", "learned linf", "learned l2"]:
        succ, rho, rel = [], [], []
        for i, g in enumerate(goals):
            c = dG[:, g] if name == "shortest path" else (H[i] if name == "hitting time" else costs[name][:, g])
            succ.append(greedy_success(c, nbrs, left, g, max_steps=4 * n))
            rho.append(spearman(c[left], dG[left, g]))
            if name != "hitting time":  # hitting time is in different units: no relative error
                rel.append(np.mean(np.abs(c[left] - dG[left, g]) / dG[left, g]))
        rows[name] = {"success": float(np.mean(succ)), "rho": float(np.mean(rho)),
                      "rel": float(np.mean(rel)) if rel else np.nan}

    edge_max = {nm: float(max(d[u, v] for u, out in enumerate(nbrs) for v in out)) for nm, d in learned.items()}
    # Theorem with slack: if d ≤ 1 + ε on every edge (ε = edge_max − 1), then d ≤ (1 + ε) d_G everywhere.
    excess = {nm: float(np.max(d - max(edge_max[nm], 1.0) * dG)) for nm, d in learned.items()}

    results = [
        Result("d_G on every edge (= 1)", float(edge_d.max()), 1.0, 0.0, absolute=True),
        Result("d_G triangle-inequality violation", float(tri_viol), 0.0, 0.0, absolute=True),
        Result("greedy on d_G: success, cross-room", rows["shortest path"]["success"], 1.0, 0.0, absolute=True),
        Result("greedy on hitting time: success", rows["hitting time"]["success"], 1.0, 0.0, absolute=True),
    ]
    for nm in ("learned linf", "learned l2"):
        results += [
            Result(f"{nm}: max (d − (1 + ε) d_G), theorem: ≤ 0", excess[nm], 0.0, 1e-4, absolute=True),
            Result(f"{nm}: edge slack ε (penalty method)", edge_max[nm] - 1, 0.0, 0.1, absolute=True),
            Result(f"{nm}: mean relative error vs d_G", rows[nm]["rel"], 0.0, 0.1, absolute=True),
            Result(f"{nm}: greedy success, cross-room", rows[nm]["success"], 1.0, 0.1, absolute=True),
        ]
    results += [
        Result("straight line: greedy success, cross-room (info)", rows["straight line"]["success"], 0.0, 1.0,
               absolute=True, assert_it=False),
        Result("straight line: mean relative error (info)", rows["straight line"]["rel"], 0.0, 1.0,
               absolute=True, assert_it=False),
        Result("hitting time: Spearman ρ with d_G (info)", rows["hitting time"]["rho"], 1.0, 1.0, absolute=True,
               assert_it=False),
    ]
    data = {"free": free, "cells": cells, "dG": dG, "goal": int(goals[0]), "H": H[0], "costs": costs, "rows": rows,
            "n": n}
    return results, data


def plot(data, path):
    cells, n, g = data["cells"], data["n"], data["goal"]
    maps = {"shortest path d_G": data["dG"][:, g], "straight line": data["costs"]["straight line"][:, g],
            "random-walk hitting time": data["H"], "learned ℓ∞": data["costs"]["learned linf"][:, g],
            "learned ℓ2": data["costs"]["learned l2"][:, g]}
    fig, axes = plt.subplots(1, len(maps) + 1, figsize=(4 * (len(maps) + 1), 4))
    for ax, (name, c) in zip(axes, maps.items()):
        img = np.full((n, n), np.nan)
        img[tuple(cells.T)] = c
        ax.imshow(img.T, origin="lower", cmap="viridis")
        ax.plot(*cells[g], "r*", ms=14)
        ax.set_title(f"cost to ★: {name}", fontsize=9)
        ax.set_xticks([]), ax.set_yticks([])
    ax = axes[-1]
    rows = data["rows"]
    names = list(rows)
    ax.barh(names, [rows[k]["success"] for k in names], color="#1f5fa8")
    for i, k in enumerate(names):
        ax.text(0.02, i, f"ρ = {rows[k]['rho']:.2f}", va="center", color="white", fontsize=8)
    ax.set_xlim(0, 1.02)
    ax.invert_yaxis()
    ax.set_title("greedy descent: success from the other room", fontsize=9)
    fig.suptitle(TITLE, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    import sys

    main(sys.modules[__name__])
