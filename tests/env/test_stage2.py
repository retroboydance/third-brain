"""Stage 2: two rooms with a doorway (environment-spec.md, Stages; B4)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from third_brain.data import OUPolicy, default_policy, rollout, rollout_batch
from third_brain.env import make_params, reset, step, two_rooms_walls
from third_brain.env.dynamics import overlaps_wall

P2 = make_params(2)
WALLS = P2.walls_array


def inside_any(pos, params=P2):
    return jax.vmap(lambda p: overlaps_wall(p, params.walls_array, params.r_agent))(pos.reshape(-1, 2))


def test_layout():
    (a, b) = two_rooms_walls()
    assert a == pytest.approx((0.48, 0.0, 0.52, 0.375)) and b == pytest.approx((0.48, 0.625, 0.52, 1.0))
    assert make_params(2, door_center=0.3, door_width=0.2).walls[0][3] == pytest.approx(0.2)
    with pytest.raises(ValueError):
        make_params(2, door_center=0.95, door_width=0.2)


def test_stops_at_contact_and_never_inside():
    """Pushing right into the wall from the left room ends touching it (gap ≲ 1e-4), not a step short."""
    state, _ = reset(jax.random.key(0), P2)
    state = state.replace(agent_pos=jnp.array([0.3, 0.2]))
    for _ in range(10):
        state, _, _ = step(jax.random.key(1), state, jnp.array([1.0, 0.0]), P2)
    gap = WALLS[0, 0] - (state.agent_pos[0] + P2.r_agent)
    assert 0 <= float(gap) < 1e-4
    assert not bool(overlaps_wall(state.agent_pos, WALLS, P2.r_agent))


def test_doorway_is_passable():
    state, _ = reset(jax.random.key(0), P2)
    state = state.replace(agent_pos=jnp.array([0.3, 0.5]))
    for _ in range(10):
        state, _, _ = step(jax.random.key(1), state, jnp.array([1.0, 0.0]), P2)
    assert float(state.agent_pos[0]) > 0.75


def test_random_policy_never_inside_walls_and_crosses_rooms():
    """Data policy: reflecting OU, walls included. It must cross the doorway in a good share of
    episodes, or the model never sees both rooms connected."""
    _, actions, gt = rollout_batch(jax.random.key(2), P2, default_policy(P2), None, 128)
    pos = np.asarray(gt.agent_pos)  # (B, T, 2)
    assert not bool(np.asarray(inside_any(jnp.asarray(pos))).any())
    side = pos[..., 0] > 0.5
    crosses = (np.diff(side.astype(int), axis=1) != 0).any(1)
    assert crosses.mean() > 0.25, crosses.mean()


def test_reflection_reduces_wall_pinning():
    """Without reflecting off interior walls, the OU pushes pin the agent against the wall."""
    def pinned(policy):
        _, _, gt = rollout_batch(jax.random.key(3), P2, policy, None, 128)
        p = np.asarray(gt.agent_pos).reshape(-1, 2)
        near = (np.abs(p[:, 0] - 0.5) < 0.02 + P2.r_agent + 1e-3) & ((p[:, 1] < 0.375) | (p[:, 1] > 0.625))
        return near.mean()

    with_reflect = pinned(default_policy(P2))
    arena_only = pinned(OUPolicy(r_agent=P2.r_agent))  # reflects at the arena edge only
    assert with_reflect < 0.5 * arena_only, (with_reflect, arena_only)


def test_goal_other_room():
    p = make_params(2, goal_mode="other_room")
    states = jax.vmap(lambda k: reset(k, p)[0])(jax.random.split(jax.random.key(4), 256))
    a, g = np.asarray(states.agent_pos), np.asarray(states.goal_pos)
    assert ((a[:, 0] > 0.5) != (g[:, 0] > 0.5)).all()
    assert not bool(np.asarray(inside_any(jnp.asarray(g), p)).any())


def test_stage1_unchanged_by_stage2_code():
    """Same seeds give the same stage 1 episodes as before (no walls → old code paths)."""
    p1 = make_params(1)
    obs, actions, gt = rollout(jax.random.key(5), p1, default_policy(p1))
    obs2, actions2, gt2 = rollout(jax.random.key(5), p1, OUPolicy())
    np.testing.assert_array_equal(obs, obs2)
    np.testing.assert_array_equal(gt.agent_pos, gt2.agent_pos)


def test_deterministic():
    a = rollout(jax.random.key(6), P2, default_policy(P2))
    b = rollout(jax.random.key(6), P2, default_policy(P2))
    np.testing.assert_array_equal(a[0], b[0])


def test_serpentine_maze():
    """Layout "serpentine": three walls, openings alternating top/bottom/top; a long single route."""
    from third_brain.probes.distance import bfs_steps, nearest_cell, step_lattice

    p = make_params(2, layout="serpentine")
    assert len(p.walls) == 3 and p.walls[0][3] == pytest.approx(0.8) and p.walls[1][1] == pytest.approx(0.2)
    xs, free, off, can = step_lattice(p)
    d = bfs_steps(free, off, can, nearest_cell(xs, np.array([0.1, 0.1])))
    assert np.isfinite(d[free]).all()  # every free cell reachable
    assert d[nearest_cell(xs, np.array([0.9, 0.1]))] >= 3 * 16  # ≥ 3× the straight-line 16 steps
    _, _, gt = rollout_batch(jax.random.key(7), p, default_policy(p), None, 64)
    pos = np.asarray(gt.agent_pos)
    assert not bool(np.asarray(inside_any(jnp.asarray(pos), p)).any())
    corridor = np.digitize(pos[..., 0], [0.25, 0.5, 0.75])
    assert (np.diff(corridor, axis=1) != 0).any(1).mean() > 0.4  # the data policy passes the openings
    with pytest.raises(ValueError):
        make_params(2, layout="spiral")


def test_reflect_prob():
    """reflect_prob = 1 is bit-identical to the default policy; < 1 keeps pushes into walls (agent pinned)."""
    import dataclasses as dc

    p = make_params(2, layout="serpentine")
    pol = default_policy(p)
    a = rollout_batch(jax.random.key(8), p, pol, None, 8)
    b = rollout_batch(jax.random.key(8), p, dc.replace(pol, reflect_prob=1.0), None, 8)
    np.testing.assert_array_equal(np.asarray(a[1]), np.asarray(b[1]))

    def pinned(policy):
        _, _, gt = rollout_batch(jax.random.key(9), p, policy, None, 128)
        return (np.linalg.norm(np.diff(np.asarray(gt.agent_pos), axis=1), axis=-1) < 1e-3).mean()

    assert pinned(dc.replace(pol, reflect_prob=0.0)) > pinned(dc.replace(pol, reflect_prob=0.5)) > 2 * pinned(pol)
