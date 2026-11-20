"""Linear (ridge) probes on frozen latents: how much of a ground-truth variable is
linearly readable from z? Evaluation only; never feeds back into training.

Closed form, in float64 on the host. X is standardised first, so one ridge
strength α works across runs whose latents differ in scale:

    W = (X̃ᵀX̃ + α N I)⁻¹ X̃ᵀ (Y − Ȳ),     X̃ = (X − X̄) / s_X

R² per output column, on held-out data: 1 − Σ(y − ŷ)² / Σ(y − ȳ)².
"""

from __future__ import annotations

import dataclasses

import numpy as np


@dataclasses.dataclass
class RidgeProbe:
    x_mean: np.ndarray  # (F,)
    x_std: np.ndarray  # (F,)
    y_mean: np.ndarray  # (K,)
    W: np.ndarray  # (F, K)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return ((np.asarray(X, np.float64) - self.x_mean) / self.x_std) @ self.W + self.y_mean


def fit_ridge(X: np.ndarray, Y: np.ndarray, alpha: float = 1e-3) -> RidgeProbe:
    X = np.asarray(X, np.float64)
    Y = np.asarray(Y, np.float64).reshape(len(X), -1)
    xm, xs = X.mean(0), X.std(0) + 1e-8
    ym = Y.mean(0)
    Xs = (X - xm) / xs
    W = np.linalg.solve(Xs.T @ Xs + alpha * len(X) * np.eye(X.shape[1]), Xs.T @ (Y - ym))
    return RidgeProbe(xm, xs, ym, W)


def r2_score(Y: np.ndarray, Y_hat: np.ndarray) -> np.ndarray:
    Y = np.asarray(Y, np.float64).reshape(len(Y), -1)
    Y_hat = np.asarray(Y_hat, np.float64).reshape(len(Y), -1)
    return 1.0 - ((Y - Y_hat) ** 2).sum(0) / ((Y - Y.mean(0)) ** 2).sum(0)


def probe_r2(X_train, Y_train, X_test, Y_test, alpha: float = 1e-3) -> np.ndarray:
    """Fit on train, R² per output column on test."""
    probe = fit_ridge(X_train, Y_train, alpha)
    return r2_score(Y_test, probe.predict(X_test))
