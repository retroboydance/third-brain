"""jnp maze lattice (planning.latent, used inside jit by the procedural diagnostics) vs the numpy
reference used for evaluation (probes.distance.step_lattice / bfs_steps)."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np

from third_brain.env import reset, stage2
from third_brain.planning.latent import (bilinear, fill_from_nearest, lattice_offsets, lattice_points, maze_bfs,
                                         maze_free, maze_moves)
from third_brain.probes.distance import bfs_steps, step_lattice


def _maze(seed):
    params = stage2(layout="procedural")
    st, _ = reset(jax.random.key(seed), params)
    act = tuple(tuple(map(float, r)) for r in np.asarray(st.walls) if r[0] > -5)
    return params, st, dataclasses.replace(params, walls=act, maze_segments=(), maze_masks=())


def test_maze_lattice_and_bfs_match_numpy():
    for seed in (0, 3):
        params, st, lp = _maze(seed)
        xs, free, offsets, can = step_lattice(lp)
        c = params.v_max * params.dt / 2
        xs_j, P = lattice_points(params.r_agent, c)
        assert np.allclose(xs, xs_j) and lattice_offsets(2) == offsets
        P = jnp.asarray(P)
        np.testing.assert_array_equal(np.asarray(maze_free(P, st.walls, params.r_agent)), free)
        can_j = np.asarray(maze_moves(P, st.walls, params.r_agent, c, offsets))
        assert (can_j != can).mean() < 1e-3  # float32 vs float64 at exact contact
        src = tuple(int(v) for v in np.argwhere(free)[len(np.argwhere(free)) // 2])
        d_np = bfs_steps(free, offsets, can, src)
        d_j = np.asarray(maze_bfs(jnp.asarray(can_j), offsets, jnp.asarray(src)))
        assert d_j.shape == d_np.shape == (len(xs), len(xs))
        ok = np.isfinite(d_np)
        assert (np.isfinite(d_j) == ok).mean() > 0.999
        both = ok & np.isfinite(d_j)
        assert np.abs(d_j[both] - d_np[both]).max() <= 1 and (d_j[both] == d_np[both]).mean() > 0.99


def test_fill_and_bilinear():
    xs, P = lattice_points(0.05, 0.05)
    G = len(xs)
    vals = jnp.asarray(np.arange(G * G, dtype=np.float32).reshape(G, G))
    valid = jnp.asarray(np.arange(G * G).reshape(G, G) % 3 != 0)
    filled, gap = fill_from_nearest(vals, valid, jnp.asarray(P))
    assert filled.shape == (G, G) and gap.shape == (G, G)
    np.testing.assert_array_equal(np.asarray(filled)[np.asarray(valid)], np.asarray(vals)[np.asarray(valid)])
    assert float(gap[np.asarray(valid)].max()) == 0 and float(gap[~np.asarray(valid)].min()) > 0
    # bilinear reproduces lattice values at lattice points, and is linear in between
    grid = jnp.asarray(P[..., 0] * 3 + P[..., 1])  # a linear function: bilinear must be exact
    p = jnp.asarray([[0.2, 0.33], [0.05, 0.05], [0.71, 0.4]])
    np.testing.assert_allclose(np.asarray(bilinear(grid, float(xs[0]), 0.05, p)), np.asarray(p[:, 0] * 3 + p[:, 1]),
                               atol=1e-5)
    vec = jnp.stack([grid, -grid], -1)  # (G, G, 2): vector-valued lookups
    assert bilinear(vec, float(xs[0]), 0.05, p).shape == (3, 2)
