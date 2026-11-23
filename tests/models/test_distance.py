"""Learned step-counting distance (theory-notes §11): head, loss, ground-truth lattice."""

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from third_brain.env import make_params
from third_brain.losses import distance_loss
from third_brain.models import DistanceHead, pair_distance
from third_brain.probes.distance import bfs_steps, greedy_descent, nearest_cell, step_lattice


def test_head_shapes_and_metric_axioms():
    head = DistanceHead(8, 4, 16, rngs=nnx.Rngs(0))
    z = jax.random.normal(jax.random.key(0), (3, 8))
    phi = head(z)
    assert phi.shape == (3, 4)
    d = lambda i, j: float(pair_distance(phi[i], phi[j]))  # noqa: E731
    assert abs(d(0, 1) - d(1, 0)) < 1e-6 and d(0, 0) < 1e-3
    assert d(0, 2) <= d(0, 1) + d(1, 2) + 1e-5  # triangle inequality by construction


def test_loss_pushes_pairs_apart_and_penalises_long_edges():
    """On a 1-D chain z_k = k·e (one step = one unit apart in z), the constrained maximum is d = |i − j|."""
    head = DistanceHead(1, 2, 32, rngs=nnx.Rngs(1))
    chain = jnp.arange(20.0)[:, None] / 20  # (20, 1)
    opt = nnx.Optimizer(head, __import__("optax").adam(3e-3), wrt=nnx.Param)
    mu = 10.0
    key = jax.random.key(0)

    @nnx.jit
    def step(head, opt, mu, key):
        idx = jax.random.randint(key, (256, 2), 0, 20)
        (loss, aux), g = nnx.value_and_grad(lambda h: distance_loss(h, chain[:-1], chain[1:], chain[idx[:, 0]],
                                                                    chain[idx[:, 1]], mu), has_aux=True)(head)
        opt.update(head, g)
        return aux

    for i in range(1500):
        aux = step(head, opt, mu, jax.random.fold_in(key, i))
        mu = max(mu + 100.0 * (float(aux["penalty"]) - 1e-4), 0.0)
    phi = head(chain)
    end_to_end = float(pair_distance(phi[0], phi[-1]))
    assert float(aux["edge_max"]) < 1.15
    assert 15.0 < end_to_end < 19.0 * 1.15  # close to the 19 steps of the chain, and never far above


def test_lattice_steps_stage1_are_chebyshev():
    p = make_params(1)
    xs, free, off, can = step_lattice(p)
    src = nearest_cell(xs, np.array([0.1, 0.2]))
    d = bfs_steps(free, off, can, src)
    for q in ([0.9, 0.2], [0.5, 0.9], [0.3, 0.3]):
        c = nearest_cell(xs, np.array(q))
        cheb = np.abs(xs[list(c)] - xs[list(src)]).max() / (p.v_max * p.dt)
        assert d[c] == np.ceil(cheb - 1e-9)


def test_lattice_steps_stage2_detour_and_greedy():
    p = make_params(2)
    xs, free, off, can = step_lattice(p)
    a, b = nearest_cell(xs, np.array([0.42, 0.1])), nearest_cell(xs, np.array([0.58, 0.1]))
    d = bfs_steps(free, off, can, a)
    assert d[b] >= 12  # straight line is ≈ 3 steps; the doorway detour is long
    assert greedy_descent(d, free, off, can, b, a, max_steps=200)  # true steps: descent always arrives
    straight = np.abs(np.stack(np.meshgrid(xs, xs, indexing="ij"), -1) - xs[list(a)]).max(-1)
    assert not greedy_descent(straight, free, off, can, b, a, max_steps=200)  # stuck at the wall


def test_max_head():
    from third_brain.models import MaxHead

    a = DistanceHead(8, 4, 16, rngs=nnx.Rngs(0))
    b = DistanceHead(8, 3, 16, asym=True, rngs=nnx.Rngs(1))
    m = MaxHead(a, b)
    z = jax.random.normal(jax.random.key(0), (5, 8))
    e = m(z)
    assert e.shape == (5, 4 + 6)
    d = m.distance(e[0], e[1])
    np.testing.assert_allclose(d, max(float(a.distance(a(z[0]), a(z[1]))), float(b.distance(b(z[0]), b(z[1])))), rtol=1e-6)
    tri = [float(m.distance(e[i], e[k])) <= float(m.distance(e[i], e[j]) + m.distance(e[j], e[k])) + 1e-5
           for i in range(5) for j in range(5) for k in range(5)]
    assert all(tri)  # the max of two quasimetrics is a quasimetric


def test_layout_head():
    from third_brain.models import LayoutDistanceHead

    h = LayoutDistanceHead(8, 4, 16, layout_dim=6, channels=(4, 4, 4, 4), rngs=nnx.Rngs(0))
    frame = jnp.zeros((64, 64, 3), jnp.uint8)
    e = h.layout(frame)
    assert e.shape == (6,)
    z = jax.random.normal(jax.random.key(0), (5, 8))
    emb = h(z, e)  # layout broadcast over states
    assert emb.shape == (5, 4)
    assert float(h.distance(emb[0], emb[0])) < 1e-3
