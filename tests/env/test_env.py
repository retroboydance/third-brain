"""Environment tests (environment-spec.md, Required tests; stage 1 plus wall handling)."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from third_brain.data import OUPolicy, rollout
from third_brain.env import (
    EnvState,
    goal_observation,
    make_params,
    render,
    render_float,
    reset,
    step,
    to_model_input,
)
from third_brain.env.dynamics import overlaps_wall

P = make_params(1)
WALLED = make_params(1, walls=((0.45, 0.0, 0.55, 0.7),))  # stage-2-like wall, to test collisions now


def state_at(x, y, params=P):
    return EnvState(agent_pos=jnp.array([x, y], jnp.float32), agent_vel=jnp.zeros(2), goal_pos=jnp.zeros(2),
                    t=jnp.array(0, jnp.int32))


# --- shapes, dtypes, determinism ---------------------------------------------


def test_reset_step_render_shapes_and_dtypes():
    state, obs = reset(jax.random.key(0), P)
    assert obs.shape == (64, 64, 3) and obs.dtype == jnp.uint8
    assert state.agent_pos.shape == (2,) and state.t.dtype == jnp.int32
    state2, obs2, info = jax.jit(step, static_argnames="params")(jax.random.key(1), state, jnp.array([1.0, 0.0]), params=P)
    assert obs2.shape == (64, 64, 3) and obs2.dtype == jnp.uint8
    assert int(state2.t) == 1
    assert info["gt"].agent_pos.shape == (2,) and info["success"].shape == ()
    x = to_model_input(obs2)
    assert x.dtype == jnp.float32 and 0.0 <= float(x.min()) and float(x.max()) <= 1.0


def test_rollout_deterministic_given_key():
    o1, a1, g1 = rollout(jax.random.key(3), P, OUPolicy())
    o2, a2, g2 = rollout(jax.random.key(3), P, OUPolicy())
    o3, _, _ = rollout(jax.random.key(4), P, OUPolicy())
    np.testing.assert_array_equal(o1, o2)
    np.testing.assert_array_equal(a1, a2)
    np.testing.assert_array_equal(g1.agent_pos, g2.agent_pos)
    assert not np.array_equal(o1, o3)


def test_rollout_alignment():
    """gt[t] describes obs[t]; actions[t] moves obs[t] → obs[t+1]."""
    obs, actions, gt = rollout(jax.random.key(5), P, OUPolicy())
    assert obs.shape == (P.episode_len + 1, 64, 64, 3) and actions.shape == (P.episode_len, 2)
    np.testing.assert_array_equal(gt.t, np.arange(P.episode_len + 1))
    for t in (0, 37, 100):
        np.testing.assert_array_equal(obs[t], render(state_at(*gt.agent_pos[t]), P))


# --- dynamics -----------------------------------------------------------------


def test_free_motion_displacement():
    s, _, info = step(jax.random.key(0), state_at(0.5, 0.5), jnp.array([1.0, -0.5]), P)
    np.testing.assert_allclose(s.agent_pos, [0.55, 0.475], atol=1e-6)
    np.testing.assert_allclose(info["gt"].agent_vel, [1.0, -0.5], atol=1e-5)


def test_actions_are_clipped():
    s, _, _ = step(jax.random.key(0), state_at(0.5, 0.5), jnp.array([7.0, 0.0]), P)
    np.testing.assert_allclose(s.agent_pos, [0.55, 0.5], atol=1e-6)


def test_stays_in_arena_and_slides_along_boundary():
    s = state_at(1 - P.r_agent - 0.01, 0.5)
    for _ in range(5):
        s, _, _ = step(jax.random.key(0), s, jnp.array([1.0, 1.0]), P)
    assert float(s.agent_pos[0]) == pytest.approx(1 - P.r_agent)  # pinned at the right edge
    assert float(s.agent_pos[1]) == pytest.approx(0.5 + 5 * 0.05)  # still sliding up


def test_random_rollouts_stay_in_arena():
    obs, actions, gt = jax.vmap(lambda k: rollout(k, P, OUPolicy()))(jax.random.split(jax.random.key(6), 64))
    pos = np.asarray(gt.agent_pos)
    assert pos.min() >= P.r_agent - 1e-6 and pos.max() <= 1 - P.r_agent + 1e-6


def test_never_inside_a_wall_and_slides_along_it():
    pol = OUPolicy(sigma=1.0)
    _, _, gt = jax.vmap(lambda k: rollout(k, WALLED, pol))(jax.random.split(jax.random.key(7), 64))
    walls = WALLED.walls_array
    inside = jax.vmap(jax.vmap(lambda p: overlaps_wall(p, walls, WALLED.r_agent)))(gt.agent_pos)
    assert not bool(inside.any())
    # Push diagonally into the wall's left face: x is blocked, y keeps moving.
    s = state_at(0.45 - WALLED.r_agent - 0.01, 0.3, WALLED)
    for _ in range(4):
        s, _, _ = step(jax.random.key(0), s, jnp.array([1.0, 1.0]), WALLED)
    assert float(s.agent_pos[0]) < 0.45 - WALLED.r_agent + 1e-6
    assert float(s.agent_pos[1]) == pytest.approx(0.3 + 4 * 0.05)


def test_reset_positions_free_of_walls():
    states, _ = jax.vmap(lambda k: reset(k, WALLED))(jax.random.split(jax.random.key(8), 512))
    for pos in (states.agent_pos, states.goal_pos):
        assert not bool(jax.vmap(lambda p: overlaps_wall(p, WALLED.walls_array, WALLED.r_agent))(pos).any())


# --- rendering ----------------------------------------------------------------


def test_agent_drawn_where_ground_truth_says():
    """Coverage-weighted centroid of the agent's pixels is within 0.1 px of its position."""
    params = dataclasses.replace(P, background=(0.0, 0.0, 0.0), agent_colour=(1.0, 1.0, 1.0))
    for x, y in [(0.3, 0.7), (0.501, 0.123), (0.9, 0.9)]:
        img = np.asarray(render_float(state_at(x, y), params))[..., 0]  # (64, 64) coverage
        c = (np.arange(64) + 0.5) / 64
        cx = (img.sum(0) * c).sum() / img.sum()
        cy = (img.sum(1) * (1 - c)).sum() / img.sum()
        assert abs(cx - x) * 64 < 0.1 and abs(cy - y) * 64 < 0.1


def test_soft_edges_respond_to_subpixel_moves():
    a = render(state_at(0.5, 0.5), P)
    b = render(state_at(0.5 + 0.25 / 64, 0.5), P)  # quarter-pixel move
    assert not np.array_equal(a, b)
    hard = dataclasses.replace(P, edge_px=0.0)
    img = np.asarray(render(state_at(0.5, 0.5), hard))
    assert len(np.unique(img.reshape(-1, 3), axis=0)) == 2  # background and agent only


@pytest.mark.parametrize("edge_px", [0.0, 0.5, 1.0])
def test_agent_area_matches_disc(edge_px):
    """A sigmoid edge of width s (pixels) adds area: ∫₀^∞ 2πρ σ((r − ρ)/s) dρ = πr² + π³s²/3
    (Sommerfeld expansion; the s⁴ and higher terms vanish for the logistic). Hard edges: πr²."""
    params = dataclasses.replace(P, background=(0.0, 0.0, 0.0), agent_colour=(1.0, 1.0, 1.0), edge_px=edge_px)
    img = np.asarray(render_float(state_at(0.5, 0.5), params))[..., 0]
    r = P.r_agent * 64
    assert img.sum() == pytest.approx(np.pi * r**2 + np.pi**3 * edge_px**2 / 3, rel=0.02)


def test_goal_observation_shows_agent_at_goal():
    state, _ = reset(jax.random.key(9), P)
    np.testing.assert_array_equal(goal_observation(state, P), render(state_at(*state.goal_pos), P))


def test_success_flag():
    s = EnvState(agent_pos=jnp.array([0.5, 0.5]), agent_vel=jnp.zeros(2), goal_pos=jnp.array([0.55, 0.5]),
                 t=jnp.array(0, jnp.int32))
    _, _, info = step(jax.random.key(0), s, jnp.zeros(2), P)
    assert bool(info["success"])
    _, _, info = step(jax.random.key(0), s, jnp.array([-1.0, 0.0]), P)
    assert not bool(info["success"])
