"""Propagation head (§16): shapes, determinism, broadcasting, Floyd–Warshall = BFS, triangle inequality."""

import collections

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from third_brain.models.propagation import DIRS, GridPropagationHead, floyd_warshall, shift_grid

P, D, F = 64, 32, 8


def make(seed=0):
    return GridPropagationHead(P, D, feat=F, hidden=32, rngs=nnx.Rngs(seed))


def test_shapes_and_determinism():
    z = jax.random.normal(jax.random.key(0), (5, 3, P * D))
    h1, h2 = make(), make()
    e = h1(z)
    assert e.shape == (5, 3, P * (F + 1))
    np.testing.assert_array_equal(np.asarray(e), np.asarray(h2(z)))
    d = h1.distance(e, e)
    assert d.shape == (5, 3) and bool(jnp.all(jnp.isfinite(d))) and bool(jnp.all(d >= 0))


def test_one_goal_broadcasts_over_candidates():
    h = make()
    e = h(jax.random.normal(jax.random.key(1), (16, P * D)))  # (H, E) candidates
    goal = e[3]
    d_once = h.distance(e, goal)  # metric computed once
    d_each = h.distance(e, jnp.broadcast_to(goal, e.shape))
    assert d_once.shape == (16,)
    np.testing.assert_allclose(np.asarray(d_once), np.asarray(d_each), rtol=1e-5, atol=1e-4)
    np.testing.assert_allclose(np.asarray(h.distance(e, goal[None])), np.asarray(d_once), rtol=1e-5, atol=1e-4)


def test_shift_grid():
    x = jnp.arange(9.0).reshape(3, 3)
    np.testing.assert_array_equal(np.asarray(shift_grid(x, 1, 0, -1.0, -2)), [[3, 4, 5], [6, 7, 8], [-1, -1, -1]])
    np.testing.assert_array_equal(np.asarray(shift_grid(x, 0, -1, -1.0, -2)), [[-1, 0, 1], [-1, 3, 4], [-1, 6, 7]])


def bfs(g, goal, walls):
    dist, q = {goal: 0}, collections.deque([goal])
    while q:
        r, c = q.popleft()
        for dr, dc in DIRS:
            n = (r + dr, c + dc)
            if 0 <= n[0] < g and 0 <= n[1] < g and n not in dist and frozenset({(r, c), n}) not in walls:
                dist[n] = dist[(r, c)] + 1
                q.append(n)
    return dist


def test_floyd_warshall_is_bfs_through_a_wall():
    g = 8
    walls = frozenset(frozenset({(r, 3), (r, 4)}) for r in range(7))  # wall between columns 3 | 4, gap at row 7
    c = np.ones((4, g, g), np.float32)
    for r in range(g):
        for cc in range(g):
            for k, (dr, dc) in enumerate(DIRS):
                if frozenset({(r, cc), (r + dr, cc + dc)}) in walls:
                    c[k, r, cc] = 1e3
    m = np.asarray(floyd_warshall(jnp.asarray(c), g))  # (P, P)
    for goal in [(0, 6), (3, 0), (7, 7)]:
        ref = bfs(g, goal, walls)
        want = np.array([ref[(r, cc)] for r in range(g) for cc in range(g)], np.float32)
        np.testing.assert_allclose(m[:, goal[0] * g + goal[1]], want, atol=1e-3)
    assert m[0, 6] == 7 + 4 + 7 + 2  # down 7, across 4, back up 7, across 2: the detour round the wall


def test_triangle_inequality_with_a_shared_metric():
    """d(a, c) ≤ d(a, b) + d(b, c) for soft locators and ONE metric (the property v1 lacked)."""
    h = make(1)
    e = h(jax.random.normal(jax.random.key(3), (3, 200, P * D)))  # (3, N, E) frames a, b, c
    m = h.metric(h.step_costs(e[2, 0]))  # one maze metric
    dab, dbc, dac = (h.distance_from_metric(m, e[i], e[j]) for i, j in [(0, 1), (1, 2), (0, 2)])
    assert bool(jnp.all(dac <= dab + dbc + 1e-4))


def test_gradients_finite():
    h = make()
    z = jax.random.normal(jax.random.key(2), (4, P * D))

    def loss(mod):
        e = mod(z)
        return mod.distance(e[:2], e[2:]).sum()

    leaves = jax.tree_util.tree_leaves(nnx.state(nnx.grad(loss)(h)))
    assert all(bool(jnp.all(jnp.isfinite(x))) for x in leaves)
    assert any(float(jnp.abs(x).sum()) > 0 for x in leaves)
