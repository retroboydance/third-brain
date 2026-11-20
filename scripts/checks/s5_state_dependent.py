"""§5 When do state-dependent transitions preserve N(0, I)?

    uv run python scripts/checks/s5_state_dependent.py

  (a) R(a), a independent of b                        -> preserved
  (b) R(‖b‖), rotation angle depends only on the norm -> preserved
  (c) R(b) depending on direction (2D: φ ↦ φ + 0.5 sin φ) -> NOT preserved
  (d) P3 with correlated observations z (AR(1), corr ρ) instead of fresh noise:
      the stationary variance in a rotation plane with angle θ is
          s(θ) = 1 + 2aρ(cos θ − aρ) / (1 − 2aρ cos θ + a²ρ²),   a = √(1−β)
      (derivation in docs/theory-notes.md §5); s(0) = (1 + aρ)/(1 − aρ).
  (e) state-dependent β(b): one step gives Var' = 1 − Cov(β(b), ‖b‖²/D).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from third_brain.losses import epps_pulley, null_mean, sigreg  # noqa: E402

try:
    from _common import Result, cov_dev, main, noise_floor  # noqa: E402
except ImportError:
    from ._common import Result, cov_dev, main, noise_floor  # noqa: E402

TITLE = "§5 State-dependent transitions"
D = 64


def sig(x, k=0):
    return float(sigreg(jax.random.key(k), jnp.asarray(x, jnp.float32)))


def axis_ep(x):
    return float(epps_pulley(jnp.asarray(x, jnp.float32)).mean())


def eig_skew(A):
    """Eigendecomposition of a skew matrix A = V diag(w) V⁻¹ (w purely imaginary)."""
    w, V = np.linalg.eig(A)
    return w, V, np.linalg.inv(V)


def rotate(thetas, eig, b):
    """b_n ↦ expm(θ_n A) b_n for each sample n, in O(N D²): rotate in A's eigenbasis.
    thetas (N,), b (N, D) -> (N, D)."""
    w, V, Vinv = eig
    coef = b @ Vinv.T  # (N, D) complex: coordinates in the eigenbasis
    coef = coef * np.exp(thetas[:, None] * w[None, :])
    return np.real(coef @ V.T)


def s_theory(theta, a, rho):
    return 1 + 2 * a * rho * (np.cos(theta) - a * rho) / (1 - 2 * a * rho * np.cos(theta) + (a * rho) ** 2)


def plane_rotation(thetas):
    """Block-diagonal rotation with planes (2k, 2k+1) rotated by thetas[k]."""
    R = np.zeros((2 * len(thetas),) * 2)
    for k, th in enumerate(thetas):
        R[2 * k : 2 * k + 2, 2 * k : 2 * k + 2] = [[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]
    return R


def run(small: bool = False, seed: int = 0):
    rng = np.random.default_rng(seed)
    n = 2048 if small else 8192
    floor = noise_floor(n, D)
    null = null_mean()
    results, data = [], {}

    A0 = rng.standard_normal((D, D)) / np.sqrt(D)
    A0 = A0 - A0.T
    A1 = rng.standard_normal((D, D)) / np.sqrt(D)
    A1 = A1 - A1.T
    E0, E1 = eig_skew(A0), eig_skew(A1)

    # (a) R(a), a ~ U[-1, 1]² independent of b, 30 steps, no noise
    b = rng.standard_normal((n, D))
    for _ in range(30):
        act = rng.uniform(-1, 1, (n, 2))
        b = rotate(act[:, 0], E0, b)  # rotate by a₁ A0 ...
        b = rotate(act[:, 1], E1, b)  # ... then by a₂ A1 (still a rotation depending only on a)
    results += [
        Result("(a) R(a): ‖Ĉ−I‖_F after 30 steps (= floor)", cov_dev(b), floor, 0.15),
        Result("(a) R(a): SIGReg (= null)", sig(b), null, 0.25),
        Result("(a) R(a): axis EP (= null)", axis_ep(b), null, 0.25),
    ]

    # (b) R(‖b‖): angle 3‖b‖/√D, 30 steps
    b = rng.standard_normal((n, D))
    r0 = np.sort(np.linalg.norm(b, axis=1))
    for _ in range(30):
        b = rotate(3 * np.linalg.norm(b, axis=1) / np.sqrt(D), E0, b)
    results += [
        Result("(b) R(‖b‖): ‖Ĉ−I‖_F after 30 steps (= floor)", cov_dev(b), floor, 0.15),
        Result("(b) R(‖b‖): SIGReg (= null)", sig(b), null, 0.25),
        Result("(b) R(‖b‖): radii unchanged, max |Δ‖b‖|", np.abs(np.sort(np.linalg.norm(b, axis=1)) - r0).max(),
               0.0, 1e-6, absolute=True),
    ]

    # (c) 2D counterexample: rotate by 0.5 sin φ(b), a bijection of the circle that isn't measure preserving
    b2 = rng.standard_normal((20_000, 2))
    phi0 = np.arctan2(b2[:, 1], b2[:, 0])
    snaps = {0: b2.copy()}
    for t in range(1, 21):
        phi = np.arctan2(b2[:, 1], b2[:, 0]) + 0.5 * np.sin(np.arctan2(b2[:, 1], b2[:, 0]))
        b2 = np.linalg.norm(b2, axis=1, keepdims=True) * np.stack([np.cos(phi), np.sin(phi)], 1)
        if t in (1, 20):
            snaps[t] = b2.copy()
    data["c"] = {"snaps": snaps, "phi0": phi0}
    results += [
        Result("(c) R(b) by direction, 2D: SIGReg after 1 step, in units of null (> 5)", sig(snaps[1]) / null, 5.0,
               0.0, assert_it=False),
        Result("(c) ... after 20 steps (mass piles up at φ = π)", sig(snaps[20]) / null, 1.0, 0.0, assert_it=False),
    ]
    results.append(Result("(c) not preserved: SIGReg after 1 step > 5 × null", float(sig(snaps[1]) > 5 * null), 1.0,
                          0.0, absolute=True))

    # (d) P3 with correlated observations
    beta = 0.1
    a, c = np.sqrt(1 - beta), np.sqrt(beta)
    thetas = np.linspace(0, np.pi, D // 2)
    R = plane_rotation(thetas)
    steps = 150 if small else 300  # burn-in ≫ 1/(1 − aρ)
    nd = 1024 if small else 4096
    curves = {}
    for rho in (0.0, 0.5, 0.9):
        b = rng.standard_normal((nd, D))
        z = rng.standard_normal((nd, D))
        for _ in range(steps):
            b = a * b @ R.T + c * z
            z = rho * z + np.sqrt(1 - rho**2) * rng.standard_normal((nd, D))
        var_planes = (b**2).mean(0).reshape(-1, 2).mean(1)  # (D/2,)
        curves[rho] = var_planes
        th0 = s_theory(0.0, a, rho)
        results.append(Result(f"(d) ρ={rho}: variance in plane θ=0 (= (1+aρ)/(1−aρ))", var_planes[0], th0, 0.12))
        results.append(Result(f"(d) ρ={rho}: max rel. error of s(θ) over all planes",
                              np.abs(var_planes / s_theory(thetas, a, rho) - 1).max(), 0.0, 0.15, absolute=True))
    data["d"] = {"thetas": thetas, "curves": curves, "a": a}

    # (e) state-dependent β: β(b) = sigmoid(10 (‖b‖²/D − 1)) · 0.4
    b = rng.standard_normal((200_000 if not small else 50_000, D))
    r = np.sum(b**2, 1) / D
    bet = 0.4 / (1 + np.exp(-10 * (r - 1)))
    pred = 1 - np.cov(bet, r)[0, 1]
    b1 = np.sqrt(1 - bet)[:, None] * b + np.sqrt(bet)[:, None] * rng.standard_normal(b.shape)
    results.append(Result("(e) β(b): per-step variance (= 1 − Cov(β, ‖b‖²/D))", np.mean(b1**2), pred, 0.002))
    results.append(Result("(e) ... deviation from 1 (shrinks: big norms get more noise)", 1 - np.mean(b1**2), 0.0,
                          0.0, assert_it=False))
    return results, data


def plot(data, path):
    fig = plt.figure(figsize=(13, 4.3))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.4])
    ax = fig.add_subplot(gs[0])
    for t, x in data["c"]["snaps"].items():
        phi = np.arctan2(x[:, 1], x[:, 0])
        ax.hist(phi, bins=60, range=(-np.pi, np.pi), density=True, histtype="step", lw=2, label=f"step {t}")
    ax.axhline(1 / (2 * np.pi), color="k", ls=":", lw=1)
    ax.set_xlabel("angle φ")
    ax.set_title("(c) 2D, rotate by 0.5 sin φ:\nangles pile up, so not N(0, I)", fontsize=10)
    ax.legend(fontsize=8)
    ax2 = fig.add_subplot(gs[1])
    x = data["c"]["snaps"][20]
    ax2.scatter(x[:4000, 0], x[:4000, 1], s=1, alpha=0.4, color="#e8871e")
    ax2.set_aspect("equal")
    ax2.set_xlim(-4, 4)
    ax2.set_ylim(-4, 4)
    ax2.set_title("(c) after 20 steps", fontsize=10)
    ax3 = fig.add_subplot(gs[2])
    d = data["d"]
    tt = np.linspace(0, np.pi, 200)
    for rho, col in zip(d["curves"], ["#1f5fa8", "#e8871e", "#c8102e"]):
        ax3.plot(tt, s_theory(tt, d["a"], rho), color=col, lw=1.5, label=f"theory, ρ = {rho}")
        ax3.plot(d["thetas"], d["curves"][rho], "o", ms=3, color=col)
    ax3.axhline(1, color="k", ls=":", lw=1)
    ax3.set_yscale("log")
    ax3.set_xlabel("rotation angle θ of the plane")
    ax3.set_ylabel("stationary variance of b")
    ax3.set_title("(d) P3 fed correlated z (β = 0.1): variance inflates at\nsmall θ, deflates towards θ = π (dots = simulation)", fontsize=10)
    ax3.legend(fontsize=8)
    fig.suptitle("§5  State-dependent transitions", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    import sys

    main(sys.modules[__name__])
