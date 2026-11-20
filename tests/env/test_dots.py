"""Free moving dots (H5 test): shapes, determinism, bounds, independence from actions, rendering."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np

from third_brain.data import OUPolicy, load_or_make_eval_set, rollout
from third_brain.env import EnvState, make_params, render, render_float, reset, step

P4 = make_params(1, n_dots=4)
P0 = make_params(1)


def test_shapes_and_ground_truth():
    obs, actions, gt = rollout(jax.random.key(0), P4, OUPolicy())
    assert obs.shape == (101, 64, 64, 3)
    assert gt.dots_pos.shape == (101, 4, 2)
    _, _, gt0 = rollout(jax.random.key(0), P0, OUPolicy())
    assert gt0.dots_pos.shape == (101, 0, 2)


def test_deterministic_and_in_bounds():
    _, _, g1 = rollout(jax.random.key(1), P4, OUPolicy())
    _, _, g2 = rollout(jax.random.key(1), P4, OUPolicy())
    np.testing.assert_array_equal(g1.dots_pos, g2.dots_pos)
    d = np.asarray(g1.dots_pos)
    assert d.min() >= P4.dot_radius - 1e-6 and d.max() <= 1 - P4.dot_radius + 1e-6


def test_dots_ignore_actions_and_agent():
    """Same key, different actions: the dots move identically; the agent doesn't."""
    s, _ = reset(jax.random.key(2), P4)
    a, b = s, s
    for t in range(20):
        k = jax.random.key(100 + t)
        a, _, _ = step(k, a, jnp.array([1.0, 0.0]), P4)
        b, _, _ = step(k, b, jnp.array([-1.0, 1.0]), P4)
    np.testing.assert_array_equal(a.dots_pos, b.dots_pos)
    assert not np.array_equal(a.agent_pos, b.agent_pos)


def test_agent_episode_unchanged_by_dots():
    """Adding dots doesn't change the agent's start, goal or trajectory for the same seed."""
    _, a0, g0 = rollout(jax.random.key(3), P0, OUPolicy())
    _, a4, g4 = rollout(jax.random.key(3), P4, OUPolicy())
    np.testing.assert_array_equal(g0.agent_pos, g4.agent_pos)
    np.testing.assert_array_equal(a0, a4)


def test_dots_are_drawn_in_their_colours_and_under_the_agent():
    params = dataclasses.replace(P4, edge_px=0.0)
    dots = jnp.array([[0.2, 0.2], [0.8, 0.2], [0.2, 0.8], [0.5, 0.5]])
    st = EnvState(agent_pos=jnp.array([0.5, 0.5]), agent_vel=jnp.zeros(2), goal_pos=jnp.zeros(2),
                  t=jnp.array(0), dots_pos=dots, dots_vel=jnp.zeros((4, 2)))
    img = np.asarray(render_float(st, params))
    px = lambda x, y: img[int((1 - y) * 64), int(x * 64)]  # noqa: E731
    for i in range(3):
        np.testing.assert_allclose(px(*dots[i]), params.dot_colours[i], atol=1e-6)
    np.testing.assert_allclose(px(0.5, 0.5), params.agent_colour, atol=1e-6)  # agent on top of dot 3


def test_velocity_is_stationary_ar1():
    s, _ = reset(jax.random.key(4), make_params(1, n_dots=6, dot_rho=0.9, dot_sigma=0.6))
    p = make_params(1, n_dots=6, dot_rho=0.9, dot_sigma=0.6)
    vs = []
    for t in range(400):
        s, _, _ = step(jax.random.key(1000 + t), s, jnp.zeros(2), p)
        vs.append(np.asarray(s.dots_vel))
    v = np.abs(np.array(vs))  # reflections flip signs, so check the speed scale via |v|
    expected = 0.6 * np.sqrt(2 / np.pi)  # E|N(0, σ²)|
    assert abs(v.mean() - expected) / expected < 0.1


def test_eval_set_name_and_guard(tmp_path):
    load_or_make_eval_set(P4, OUPolicy(), seed=5, n=2, T=5, root=tmp_path)
    load_or_make_eval_set(P0, OUPolicy(), seed=5, n=2, T=5, root=tmp_path)
    names = sorted(p.name for p in tmp_path.glob("*.npz"))
    assert names == ["stage1-dots4-seed5-n2-T5.npz", "stage1-seed5-n2-T5.npz"]
    _, _, gt = load_or_make_eval_set(P4, OUPolicy(), seed=5, n=2, T=5, root=tmp_path)
    assert gt.dots_pos.shape == (2, 6, 4, 2)


def test_render_without_dots_unchanged():
    st, obs = reset(jax.random.key(6), P0)
    np.testing.assert_array_equal(obs, render(st, P0))
