"""Stage 2 layout "procedural": a bank of random mazes, one drawn per episode."""

import jax
import jax.numpy as jnp
import numpy as np

from third_brain.data import default_policy, rollout_batch
from third_brain.env import make_params, maze_bank, maze_segments, reset
from third_brain.env.dynamics import overlaps_wall
from third_brain.probes.distance import bfs_steps, nearest_cell, step_lattice

P = make_params(2, layout="procedural", maze_layouts=64)


def active(walls):
    return tuple(tuple(map(float, w)) for w in np.asarray(walls) if w[0] > -5)


def test_bank_is_connected_distinct_and_held_out():
    bank = maze_bank(4, 64, 0, 2)
    assert len(set(bank)) == 64 and len(maze_segments(4)) == 24
    assert len(maze_segments(5)) == 40 and P.maze_masks == maze_bank(5, 64, 0, 1)
    test = make_params(2, layout="procedural", maze_layouts=64, maze_seed=1).maze_masks
    assert not set(test) & set(P.maze_masks)  # held-out bank: no training layout
    st, _ = reset(jax.random.key(0), P)
    xs, free, off, can = step_lattice(P.__class__(**{**P.__dict__, "walls": active(st.walls)}))
    d = bfs_steps(free, off, can, nearest_cell(xs, np.array([0.1, 0.1])))
    assert np.isfinite(d[free]).all()  # every free position reachable in a generated maze


def test_episodes_draw_different_layouts_and_respect_walls():
    _, _, gt = rollout_batch(jax.random.key(1), P, default_policy(P), 50, 16)
    walls = np.asarray(gt.walls)[:, 0]  # (E, S, 4): each episode's layout, logged in the ground truth
    assert (np.asarray(gt.walls) == walls[:, None]).all()  # fixed within an episode
    assert len({active(w) for w in walls}) > 8
    # agent never inside the episode's walls
    pos = np.asarray(gt.agent_pos)
    for e in range(16):
        w = jnp.asarray(walls[e])
        assert not np.asarray(jax.vmap(lambda p: overlaps_wall(p, w, P.r_agent))(jnp.asarray(pos[e]))).any()


def test_other_layouts_unchanged():
    p = make_params(2)
    st, _ = reset(jax.random.key(2), p)
    assert st.walls.shape == (0, 4)
