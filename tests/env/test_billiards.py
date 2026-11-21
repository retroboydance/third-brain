"""Billiard dots: elastic physics, collisions, direction cue, and compatibility with earlier runs."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from third_brain.data import OUPolicy, load_or_make_eval_set, rollout, rollout_batch
from third_brain.env import EnvState, make_params, render_float
from third_brain.env.dynamics import billiard_step

PB = make_params(1, n_dots=6, dot_motion="billiard")


def test_head_on_collision_swaps_velocities():
    p = make_params(1, n_dots=2, dot_motion="billiard")
    pos, vel = jnp.array([[0.45, 0.5], [0.55, 0.5]]), jnp.array([[0.6, 0.0], [-0.6, 0.0]])
    pos, vel = billiard_step(pos, vel, p)
    np.testing.assert_allclose(vel, [[-0.6, 0.0], [0.6, 0.0]], atol=1e-6)


def test_glancing_collision_conserves_momentum_and_energy():
    p = make_params(1, n_dots=2, dot_motion="billiard")
    pos, vel = jnp.array([[0.46, 0.5], [0.53, 0.53]]), jnp.array([[0.6, 0.1], [0.0, -0.3]])
    pos2, vel2 = billiard_step(pos, vel, p)
    assert not np.allclose(vel2, vel)  # they did collide
    np.testing.assert_allclose(vel2.sum(0), vel.sum(0), atol=1e-6)
    np.testing.assert_allclose((vel2**2).sum(), (vel**2).sum(), rtol=1e-6)


@pytest.mark.parametrize("n", [2, 6])
def test_energy_conserved_over_episodes(n):
    """Pairs are resolved sequentially, so energy is exact even when several dots touch at once
    (resolving them simultaneously drifted by up to 62%)."""
    p = dataclasses.replace(PB, n_dots=n)
    _, _, gt = rollout_batch(jax.random.key(0), p, OUPolicy(), None, 64)
    E = (np.asarray(gt.dots_vel) ** 2).sum(axis=(-1, -2))  # (episodes, T+1)
    assert np.abs(E / E[:, :1] - 1).max() < 1e-5


def test_collisions_happen_and_dots_stay_apart():
    _, _, gt = rollout_batch(jax.random.key(1), PB, OUPolicy(), None, 64)
    pos, vel = np.asarray(gt.dots_pos), np.asarray(gt.dots_vel)
    d = np.linalg.norm(pos[:, :, :, None] - pos[:, :, None, :], axis=-1) + 9 * np.eye(6)
    assert (d < 0.95 * 2 * PB.dot_radius).mean() < 1e-3  # essentially never overlapping by > 5%
    speed_changes = np.abs(np.diff(np.linalg.norm(vel, axis=-1), axis=1)) > 1e-4  # walls keep speed; collisions don't
    assert speed_changes.sum() > 100  # there really are collisions
    assert pos.min() >= PB.dot_radius - 1e-6 and pos.max() <= 1 - PB.dot_radius + 1e-6


def test_billiards_deterministic_and_independent_of_actions():
    _, _, g1 = rollout(jax.random.key(2), PB, OUPolicy())
    _, _, g2 = rollout(jax.random.key(2), PB, OUPolicy(sigma=1.0))  # different agent behaviour
    np.testing.assert_array_equal(g1.dots_pos, g2.dots_pos)
    assert not np.array_equal(g1.agent_pos, g2.agent_pos)


def test_reset_places_dots_apart():
    _, _, gt = rollout_batch(jax.random.key(3), PB, OUPolicy(), 1, 256)
    pos = np.asarray(gt.dots_pos)[:, 0]
    d = np.linalg.norm(pos[:, :, None] - pos[:, None], axis=-1) + 9 * np.eye(6)
    assert d.min() >= 2 * PB.dot_radius - 1e-6


def test_cue_drawn_behind_the_dot():
    params = make_params(1, n_dots=1, dot_motion="billiard", dot_cue=True, edge_px=0.0)
    st = EnvState(agent_pos=jnp.array([0.9, 0.9]), agent_vel=jnp.zeros(2), goal_pos=jnp.zeros(2), t=jnp.array(0),
                  dots_pos=jnp.array([[0.5, 0.5]]), dots_vel=jnp.array([[0.6, 0.0]]))  # moving right
    img = np.asarray(render_float(st, params))
    row = int((1 - 0.5) * 64)
    behind, ahead = img[row, int((0.5 - 1.6 * params.dot_radius) * 64)], img[row, int((0.5 + 1.6 * params.dot_radius) * 64)]
    dim = 0.45 * np.array(params.dot_colours[0])
    np.testing.assert_allclose(behind, dim, atol=1e-6)  # tail on the left
    np.testing.assert_allclose(ahead, params.background, atol=1e-6)  # nothing on the right
    no_cue = np.asarray(render_float(st, dataclasses.replace(params, dot_cue=False)))
    np.testing.assert_allclose(no_cue[row, int((0.5 - 1.6 * params.dot_radius) * 64)], params.background, atol=1e-6)


def test_random_dots_unchanged_and_eval_names(tmp_path):
    """Defaults (random motion, no cue) give the same episodes and the same eval-set name as before."""
    p_old = make_params(1, n_dots=2)
    _, _, g = rollout(jax.random.key(4), p_old, OUPolicy())
    _, _, g2 = rollout(jax.random.key(4), make_params(1, n_dots=2, dot_motion="random", dot_cue=False), OUPolicy())
    np.testing.assert_array_equal(g.dots_pos, g2.dots_pos)
    for p in (p_old, PB, dataclasses.replace(PB, dot_cue=True)):
        load_or_make_eval_set(p, OUPolicy(), seed=5, n=2, T=4, root=tmp_path)
    names = sorted(x.name for x in tmp_path.glob("*.npz"))
    assert names == ["stage1-dots2-seed5-n2-T4.npz", "stage1-dots6-billiard-cue-seed5-n2-T4.npz",
                     "stage1-dots6-billiard-seed5-n2-T4.npz"]
    meta = (tmp_path / "stage1-dots2-seed5-n2-T4.json").read_text()
    assert "dot_motion" not in meta and "dot_cue" not in meta  # matches sets cached before billiards


def test_ablation_toggles():
    """dot_collide=False: dots pass through each other (speeds never change); dot_apart for random dots."""
    p = make_params(1, n_dots=6, dot_motion="billiard", dot_collide=False)
    _, _, gt = rollout_batch(jax.random.key(7), p, OUPolicy(), None, 16)
    speed = np.linalg.norm(np.asarray(gt.dots_vel), axis=-1)
    np.testing.assert_allclose(speed, p.dot_speed, rtol=1e-5)  # walls flip components, never change speed
    pr = make_params(1, n_dots=6, dot_apart=True)
    _, _, g = rollout_batch(jax.random.key(8), pr, OUPolicy(), 1, 128)
    start = np.asarray(g.dots_pos)[:, 0]
    d = np.linalg.norm(start[:, :, None] - start[:, None], axis=-1) + 9 * np.eye(6)
    assert d.min() >= 2 * pr.dot_radius - 1e-6
    slow = make_params(1, n_dots=2, dot_motion="billiard", dot_speed=0.35)
    _, _, gs = rollout(jax.random.key(9), slow, OUPolicy())
    assert abs(np.linalg.norm(np.asarray(gs.dots_vel)[0], axis=-1).mean() - 0.35) < 1e-5


def test_ablation_eval_set_names(tmp_path):
    for p in (make_params(1, n_dots=2, dot_motion="billiard", dot_collide=False),
              make_params(1, n_dots=2, dot_motion="billiard", dot_speed=0.35),
              make_params(1, n_dots=2, dot_apart=True)):
        load_or_make_eval_set(p, OUPolicy(), seed=5, n=2, T=4, root=tmp_path)
    assert sorted(x.name for x in tmp_path.glob("*.npz")) == [
        "stage1-dots2-apart-seed5-n2-T4.npz", "stage1-dots2-billiard-nocollide-seed5-n2-T4.npz",
        "stage1-dots2-billiard-speed0.35-seed5-n2-T4.npz"]
