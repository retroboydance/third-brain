"""Pure-JAX Push-T: shapes, jit/vmap, determinism, physics sanity. (Agreement with the official env:
scripts/pusht_compare.py, needs the optional group.)"""

import jax
import jax.numpy as jnp
import numpy as np

from third_brain.env import pusht as jp


def test_reset_render_shapes_and_determinism():
    p = jp.PushTParams(image_size=64)
    s1, f1 = jp.reset(jax.random.key(0), p)
    s2, f2 = jp.reset(jax.random.key(0), p)
    assert f1.shape == (64, 64, 3) and f1.dtype == jnp.uint8
    np.testing.assert_array_equal(f1, f2)
    st, f, info = jax.jit(lambda s, a: jp.step(s, a, p))(s1, jnp.array([0.3, -0.2]))
    assert f.shape == (64, 64, 3) and info["block_pose"].shape == (3,)


def test_vmap_rollout():
    p = jp.PushTParams(image_size=32)
    keys = jax.random.split(jax.random.key(1), 4)
    acts = jax.random.uniform(jax.random.key(2), (4, 6, 2), minval=-1, maxval=1)
    obs, ap, bp, cov = jax.jit(jax.vmap(lambda k, a: jp.rollout(k, a, p)))(keys, acts)
    assert obs.shape == (4, 7, 32, 32, 3) and bp.shape == (4, 7, 3) and cov.shape == (4, 7)


def test_coverage_at_goal_and_away():
    p = jp.PushTParams()
    gx, gy, ga = jp.GOAL_POSE
    at_goal = jp.from_pose([50, 50], [gx, gy], ga, official=False)
    assert float(jp.coverage(at_goal, p)) > 0.99
    away = jp.from_pose([50, 50], [400, 120], 0.0, official=False)
    assert float(jp.coverage(away, p)) < 0.05


def test_official_placement_convention():
    s = jp.from_pose([50, 50], [256, 256], np.pi / 4, official=True)  # gym-pusht's reset_to_state
    np.testing.assert_allclose(np.asarray(jp.block_pose(s)[:2]), [287.8, 269.2], atol=0.1)  # measured on the official env


def test_block_stays_put_without_contact_and_is_quasi_static():
    p = jp.PushTParams()
    s = jp.from_pose([60, 60], [300, 260], 0.0, official=False)
    for _ in range(3):
        s, _, info = jp.step(s, jnp.zeros(2), p)
    np.testing.assert_allclose(np.asarray(info["block_pose"]), [300, 260, 0], atol=1e-5)
    # push right into the bar for 8 steps, then stop: the block moves right, then stops (damping 0)
    s = jp.from_pose([150, 300], [300, 260], 0.0, official=False)
    for t in range(12):
        s, _, info = jp.step(s, jnp.array([1.0, 0.0]) if t < 8 else jnp.zeros(2), p)
        if t == 9:
            before = np.asarray(info["block_pose"])
    after = np.asarray(info["block_pose"])
    assert after[0] > 360  # official: 393.8 after 10 steps of this push (scripts/pusht_compare.py setup)
    np.testing.assert_allclose(after, before, atol=1e-3)


def test_block_stays_in_the_arena_when_pushed_at_a_wall():
    p = jp.PushTParams()
    s = jp.from_pose([300, 260], [400, 230], 0.0, official=False)  # bar near the right wall, agent to its left
    for _ in range(15):
        s, _, info = jp.step(s, jnp.array([1.0, 0.0]), p)
    R = np.asarray(jp.rot(s.block_angle))
    pts = (R @ np.asarray(jp.CORNERS).T).T + np.asarray(jp.block_origin(s))
    assert pts[:, 0].max() < jp.WALL_HI + 12  # held by the wall (soft correction allows some overlap)
