"""Propagation head: shapes, determinism, broadcasting, and the propagation is an exact BFS."""

import collections

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from third_brain.models.propagation import DIRS, GridPropagationHead, shift

P, D, F = 64, 32, 8


def make(seed=0, iters=40):
    return GridPropagationHead(P, D, feat=F, hidden=32, iters=iters, rngs=nnx.Rngs(seed))


def test_shapes_and_determinism():
    z = jax.random.normal(jax.random.key(0), (5, 3, P * D))
    h1, h2 = make(), make()
    e = h1(z)
    assert e.shape == (5, 3, P * (F + 1))
    np.testing.assert_array_equal(np.asarray(e), np.asarray(h2(z)))
    d = h1.distance(e, e)
    assert d.shape == (5, 3) and bool(jnp.all(jnp.isfinite(d)))


def test_one_goal_broadcasts_over_candidates():
    h = make()
    e = h(jax.random.normal(jax.random.key(1), (16, P * D)))  # (H, E) candidates
    goal = e[3]
    d_once = h.distance(e, goal)  # field computed once
    d_each = h.distance(e, jnp.broadcast_to(goal, e.shape))
    assert d_once.shape == (16,)
    np.testing.assert_allclose(np.asarray(d_once), np.asarray(d_each), rtol=1e-5, atol=1e-4)
    d_lead = h.distance(e, goal[None])  # check_head's eg[None] pattern
    np.testing.assert_allclose(np.asarray(d_lead), np.asarray(d_once), rtol=1e-5, atol=1e-4)


def test_shift():
    x = jnp.arange(9.0).reshape(3, 3)
    np.testing.assert_array_equal(np.asarray(shift(x, 1, 0, -1.0, -2)), [[3, 4, 5], [6, 7, 8], [-1, -1, -1]])
    np.testing.assert_array_equal(np.asarray(shift(x, 0, -1, -1.0, -2)), [[-1, 0, 1], [-1, 3, 4], [-1, 6, 7]])


class FixedCosts(GridPropagationHead):
    """Unit step costs, a wall = cost 1e3. Lets the test compare the field with a BFS."""

    walls: frozenset = frozenset()

    def step_costs(self, eb):
        g = self.g
        c = np.ones((4, g, g), np.float32)
        for (r, cc) in [(r, cc) for r in range(g) for cc in range(g)]:
            for k, (dr, dc) in enumerate(DIRS):
                if frozenset({(r, cc), (r + dr, cc + dc)}) in self.walls:
                    c[k, r, cc] = 1e3
        return jnp.broadcast_to(jnp.asarray(c), (*eb.shape[:-1], 4, g, g))


def bfs(g, goal, walls):
    dist = {goal: 0}
    q = collections.deque([goal])
    while q:
        r, c = q.popleft()
        for dr, dc in DIRS:
            n = (r + dr, c + dc)
            if 0 <= n[0] < g and 0 <= n[1] < g and n not in dist and frozenset({(r, c), n}) not in walls:
                dist[n] = dist[(r, c)] + 1
                q.append(n)
    return dist


def test_field_is_bfs_through_a_wall():
    h = FixedCosts(P, D, feat=F, hidden=32, iters=64, rngs=nnx.Rngs(0))
    # a vertical wall between columns 3 and 4, open only at row 7: routes from the left must go round
    h.walls = frozenset(frozenset({(r, 3), (r, 4)}) for r in range(7))
    goal = (0, 6)
    e = np.zeros((P, F + 1), np.float32)
    e[goal[0] * 8 + goal[1], 0] = 60.0  # locator: sharply "the agent is here"
    u = np.asarray(h.field(jnp.asarray(e.reshape(-1)))).reshape(8, 8)
    ref = bfs(8, goal, h.walls)
    want = np.array([[ref[(r, c)] for c in range(8)] for r in range(8)], np.float32)
    np.testing.assert_allclose(u, want, atol=1e-3)
    assert want[0, 0] == 6 + 7 + 7  # down 7, across 6, back up 7: the detour round the wall


def test_gradients_finite():
    h = make(iters=12)
    z = jax.random.normal(jax.random.key(2), (4, P * D))

    def loss(m):
        e = m(z)
        return m.distance(e[:2], e[2:]).sum()

    g = nnx.grad(loss)(h)
    leaves = jax.tree_util.tree_leaves(nnx.state(g))
    assert all(bool(jnp.all(jnp.isfinite(x))) for x in leaves)
    assert any(float(jnp.abs(x).sum()) > 0 for x in leaves)
