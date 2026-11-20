"""SIGReg tests: matches a brute-force reference, the derived scales, and
separates Gaussian from non-Gaussian batches."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from third_brain.losses import (
    SIGRegConfig,
    epps_pulley,
    null_mean,
    sample_directions,
    sigreg,
    sigreg_per_slice,
)

N, D = 2048, 64
KEY = jax.random.key(0)


def brute_force_ep(s, t_max=3.0, n=17):
    """Full symmetric grid, complex arithmetic, numpy trapezoid: independent of our code."""
    t = np.linspace(-t_max, t_max, 2 * n - 1)
    ecf = np.exp(1j * np.outer(s, t)).mean(axis=0)
    phi = np.exp(-(t**2) / 2)
    return len(s) * np.trapezoid(np.abs(ecf - phi) ** 2 * phi, t)


def test_matches_brute_force():
    s = np.random.default_rng(0).standard_normal((500, 4)).astype(np.float32) * 1.3 + 0.2
    ours = np.asarray(epps_pulley(jnp.array(s)))
    ref = [brute_force_ep(s[:, k]) for k in range(4)]
    np.testing.assert_allclose(ours, ref, rtol=1e-4)


def test_null_mean_formula():
    # Continuous limit: √(2π) − √(2π/3). Our grid truncates at |t| = 3.
    assert null_mean(t_max=8.0, n_points=161) == pytest.approx(np.sqrt(2 * np.pi) - np.sqrt(2 * np.pi / 3), rel=1e-4)
    assert null_mean() == pytest.approx(1.0525, abs=1e-3)


@pytest.mark.parametrize("n", [64, 4096])
def test_gaussian_matches_null_mean_for_any_n(n):
    s = jax.random.normal(jax.random.key(1), (n, 2000))  # 2000 independent N(0,1) columns
    assert float(epps_pulley(s).mean()) == pytest.approx(null_mean(), rel=0.08)


def test_collapse_scales_with_n():
    z = jnp.zeros((1000, D))
    t = jnp.linspace(0, 3, 17)
    expected = 1000 * np.sqrt(2 * np.pi) - 2 * 1000 * np.sqrt(np.pi) + 1000 * np.sqrt(2 * np.pi / 3)
    assert float(sigreg(KEY, z)) == pytest.approx(expected, rel=0.03)  # grid truncation ≈ 2%
    del t


def bad_batches(key):
    k1, k2, k3 = jax.random.split(key, 3)
    g = jax.random.normal(k1, (N, D))
    w = jax.random.normal(k2, (8, D)) / jnp.sqrt(8.0)
    return {
        "rank 8": jax.random.normal(k3, (N, 8)) @ w,
        "scaled ×2": 2.0 * g,
        "shifted +0.5": g + 0.5,
        "collapsed": jnp.zeros((N, D)),
    }


def test_gaussian_small_others_large():
    gauss = float(sigreg(KEY, jax.random.normal(jax.random.key(2), (N, D))))
    assert gauss < 1.5 * null_mean()
    for name, z in bad_batches(jax.random.key(3)).items():
        assert float(sigreg(KEY, z)) > 3 * gauss, name


def uniform_cube(key, n, d):
    return jax.random.uniform(key, (n, d), minval=-jnp.sqrt(3.0), maxval=jnp.sqrt(3.0))  # unit variance


def test_uniform_detected_in_low_dimension():
    assert float(sigreg(KEY, uniform_cube(jax.random.key(8), N, 2))) > 5 * null_mean()


def test_uniform_cube_invisible_to_random_slices_in_high_dimension():
    """Known limitation (theory-notes §SIGReg): random projections of a product
    distribution are nearly Gaussian (CLT); excess kurtosis shrinks as 3κ/(D+2).
    At D = 64 SIGReg can't tell the cube from a Gaussian, but projecting on the
    coordinate axes can."""
    z = uniform_cube(jax.random.key(8), N, D)
    assert float(sigreg(KEY, z)) < 1.5 * null_mean()  # looks Gaussian along random directions
    assert float(epps_pulley(z).mean()) > 20 * null_mean()  # obviously not, along the axes


def test_directions_are_unit():
    u = sample_directions(KEY, D, 100)
    assert u.shape == (D, 100)
    np.testing.assert_allclose(jnp.linalg.norm(u, axis=0), 1.0, rtol=1e-5)


def test_shapes_determinism_and_key_dependence():
    z = jax.random.normal(jax.random.key(4), (256, D))
    cfg = SIGRegConfig(num_slices=32)
    assert sigreg_per_slice(KEY, z, cfg).shape == (32,)
    assert sigreg(KEY, z, cfg).shape == ()
    assert float(sigreg(KEY, z, cfg)) == float(sigreg(KEY, z, cfg))
    assert float(sigreg(KEY, z, cfg)) != float(sigreg(jax.random.key(5), z, cfg))


def test_jit_and_grad_pull_towards_gaussian():
    """A few gradient steps on a scaled batch should reduce SIGReg."""
    z = 3.0 * jax.random.normal(jax.random.key(6), (512, 16))
    loss = jax.jit(lambda k, z: sigreg(k, z, SIGRegConfig(num_slices=64)))
    grad = jax.jit(jax.grad(loss, argnums=1))
    keys = jax.random.split(jax.random.key(7), 50)
    before = float(loss(keys[0], z))
    for k in keys:
        g = grad(k, z)
        assert jnp.all(jnp.isfinite(g))
        z = z - 1.0 * g
    assert float(loss(keys[0], z)) < 0.5 * before
