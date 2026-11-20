"""Probe tests: ridge recovers a known linear map; R² ≈ 0 for unrelated targets."""

import numpy as np
import pytest

from third_brain.probes import fit_ridge, probe_r2, r2_score


def test_ridge_recovers_linear_map():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((4000, 10)) * rng.uniform(0.1, 10, 10)  # badly scaled features
    W = rng.standard_normal((10, 2))
    Y = X @ W + 3.0 + 0.01 * rng.standard_normal((4000, 2))
    r2 = probe_r2(X[:2000], Y[:2000], X[2000:], Y[2000:], alpha=1e-6)
    assert np.all(r2 > 0.999)


def test_r2_zero_for_noise_and_one_for_perfect():
    rng = np.random.default_rng(1)
    X, Y = rng.standard_normal((4000, 5)), rng.standard_normal((4000, 1))
    assert abs(probe_r2(X[:2000], Y[:2000], X[2000:], Y[2000:])[0]) < 0.02
    assert r2_score(Y, Y)[0] == pytest.approx(1.0)


def test_probe_predict_shape():
    X = np.random.default_rng(2).standard_normal((50, 3))
    p = fit_ridge(X, X[:, :2])
    assert p.predict(X).shape == (50, 2)
