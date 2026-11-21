"""Data-generation tests: policy statistics, batching, chunking, eval-set caching."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from third_brain.data import IIDPolicy, OUPolicy, generate, load_or_make_eval_set, rollout_batch
from third_brain.env import make_params

P = make_params(1, episode_len=20)


def ou_samples(policy, n=4000, T=200):
    """Raw OU state u_t (before clipping) for n chains."""
    def chain(k):
        k0, k1 = jax.random.split(k)
        def body(u, kk):
            _, u2 = policy.act(kk, u, None, None)
            return u2, u
        _, us = jax.lax.scan(body, policy.init(k0), jax.random.split(k1, T))
        return us
    return np.asarray(jax.vmap(chain)(jax.random.split(jax.random.key(0), n)))  # (n, T, A)


def test_ou_policy_is_stationary_ar1():
    pol = OUPolicy(rho=0.9, sigma=0.6, reflect=False)  # the raw AR(1), no environment
    u = ou_samples(pol)
    np.testing.assert_allclose(u.std(axis=(0, 2)), 0.6, rtol=0.05)  # every t, including t = 0
    lag1 = (u[:, 1:] * u[:, :-1]).mean() / u.var()
    assert lag1 == pytest.approx(0.9, abs=0.01)


def test_ou_policy_actions_in_bounds_and_mixed():
    pol = OUPolicy(p_iid=0.5, sigma=3.0)
    obs, actions, _ = rollout_batch(jax.random.key(1), P, pol, None, 64)
    a = np.asarray(actions)
    assert a.min() >= -1 and a.max() <= 1
    # σ = 3 saturates almost every OU action at ±1; the i.i.d. half are rarely exactly ±1
    frac_interior = np.mean(np.all(np.abs(a) < 0.999, axis=-1))
    assert 0.3 < frac_interior < 0.6


def test_batch_shapes():
    obs, actions, gt = rollout_batch(jax.random.key(2), P, IIDPolicy(), None, 8)
    assert obs.shape == (8, 21, 64, 64, 3) and obs.dtype == jnp.uint8
    assert actions.shape == (8, 20, 2)
    assert gt.agent_pos.shape == (8, 21, 2) and gt.key_colour.shape == (8, 21)


def test_generate_chunks_cover_n_and_are_reproducible():
    chunks = list(generate(jax.random.key(3), P, OUPolicy(), n=10, chunk=4))
    assert [c[0].shape[0] for c in chunks] == [4, 4, 2]
    again = list(generate(jax.random.key(3), P, OUPolicy(), n=10, chunk=4))
    np.testing.assert_array_equal(chunks[2][0], again[2][0])
    assert not np.array_equal(chunks[0][0], chunks[1][0])


def test_eval_set_cached_and_guarded(tmp_path):
    obs, actions, gt = load_or_make_eval_set(P, OUPolicy(), seed=7, n=4, root=tmp_path)
    assert len(list(tmp_path.glob("*.npz"))) == 1
    obs2, actions2, gt2 = load_or_make_eval_set(P, OUPolicy(), seed=7, n=4, root=tmp_path)  # from disk
    np.testing.assert_array_equal(obs, obs2)
    np.testing.assert_array_equal(gt.agent_pos, gt2.agent_pos)
    with pytest.raises(ValueError):
        load_or_make_eval_set(P, OUPolicy(rho=0.5), seed=7, n=4, root=tmp_path)  # same file name, other params
    other = dataclasses.replace(P, r_agent=0.06)
    with pytest.raises(ValueError):
        load_or_make_eval_set(other, OUPolicy(), seed=7, n=4, root=tmp_path)


def coverage_stats(policy, n=256):
    params = make_params(1)
    _, _, gt = rollout_batch(jax.random.key(10), params, policy, None, n)
    pos = np.asarray(gt.agent_pos)  # (n, T+1, 2)
    cells = np.clip(np.floor(pos * 10), 0, 9).astype(int)
    idx = cells[..., 0] * 10 + cells[..., 1]
    per_episode = np.mean([len(np.unique(r)) for r in idx]) / 100
    at_edge = np.mean((pos.min(-1) < params.r_agent + 0.01) | (pos.max(-1) > 1 - params.r_agent - 0.01))
    return per_episode, at_edge


def test_reflecting_ou_explores_more_without_pinning_to_edges():
    """Measured (docs/environment-spec.md): plain OU pins the agent to an edge ~47% of the time;
    reflecting OU covers ~2× more of the arena per episode than i.i.d. with edges ~8%."""
    iid_cov, iid_edge = coverage_stats(IIDPolicy())
    plain_cov, plain_edge = coverage_stats(OUPolicy(reflect=False))
    ou_cov, ou_edge = coverage_stats(OUPolicy())
    assert plain_edge > 0.35
    assert ou_edge < 0.15
    assert ou_cov > 1.6 * iid_cov


def test_eval_set_backfills_dot_velocities(tmp_path):
    """Caches written before dots_vel was logged get it filled in, frames untouched."""
    p = make_params(1, n_dots=2, episode_len=6)
    obs, actions, gt = load_or_make_eval_set(p, OUPolicy(), seed=3, n=2, root=tmp_path)
    path = next(tmp_path.glob("*.npz"))
    f = dict(np.load(path))
    del f["gt_dots_vel"]  # simulate an old cache
    np.savez_compressed(path, **f)
    obs2, _, gt2 = load_or_make_eval_set(p, OUPolicy(), seed=3, n=2, root=tmp_path)
    np.testing.assert_array_equal(obs2, obs)
    np.testing.assert_allclose(gt2.dots_vel, gt.dots_vel, atol=1e-6)
    assert "gt_dots_vel" in np.load(path).files
