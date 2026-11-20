"""§6 Forgetting rate: I(b₀; b_t) = −(D/2) log(1 − (1−β)^t) for the §4 update.

    uv run python scripts/checks/s6_forgetting.py

(b₀, b_t) is jointly Gaussian with Cov(b₀) = Cov(b_t) = I and cross-covariance
α Rᵗ, α = (1−β)^{t/2}. The mutual information of a jointly Gaussian pair is
−½ Σ_k log(1 − ρ_k²) over the *canonical* correlations ρ_k, the singular values
of the whitened cross-covariance, here α Rᵗ. Rᵗ is orthogonal, so all D
singular values equal α: the formula.

Estimates from samples, both in nats:
  joint-Gaussian   ½ (log det Ĉ₀₀ + log det Ĉ_tt − log det Ĉ_joint)  (uses canonical correlations)
  per-coordinate   −½ Σ_i log(1 − corr(b₀ᵢ, b_tᵢ)²)                  (what §6 originally described)
With R ≠ I the per-coordinate estimate is badly wrong, because the rotation
moves the information to other coordinates.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

try:
    from _common import Result, main, random_rotation  # noqa: E402
except ImportError:
    from ._common import Result, main, random_rotation  # noqa: E402

TITLE = "§6 Forgetting rate"
D, BETA = 64, 0.05
TIMES = (1, 2, 5, 10, 20, 50, 100)


def theory(t):
    return -(D / 2) * np.log(1 - (1 - BETA) ** np.asarray(t, float))


def mi_gaussian(x, y):
    xy = np.concatenate([x, y], axis=1)
    c = np.cov(xy, rowvar=False)
    d = x.shape[1]
    ld = lambda m: np.linalg.slogdet(m)[1]  # noqa: E731
    return 0.5 * (ld(c[:d, :d]) + ld(c[d:, d:]) - ld(c))


def mi_per_coordinate(x, y):
    r = np.array([np.corrcoef(x[:, i], y[:, i])[0, 1] for i in range(x.shape[1])])
    return -0.5 * np.sum(np.log(1 - r**2))


def run(small: bool = False, seed: int = 0):
    rng = np.random.default_rng(seed)
    n = 20_000 if small else 100_000
    R = random_rotation(rng, D)
    a, c = np.sqrt(1 - BETA), np.sqrt(BETA)
    b0 = rng.standard_normal((n, D))
    b = b0.copy()
    est, naive = {}, {}
    for t in range(1, max(TIMES) + 1):
        b = a * b @ R.T + c * rng.standard_normal((n, D))
        if t in TIMES:
            est[t] = mi_gaussian(b0, b)
            naive[t] = mi_per_coordinate(b0, b)
    # Plug-in bias: ≈ D²/(2N) nats for a 2D-dimensional Gaussian (positive). Use it as an absolute tolerance floor.
    bias = D * D / (2 * n)
    results = []
    for t in TIMES:
        results.append(Result(f"t={t:3d}: joint-Gaussian estimate (nats)", est[t], theory(t), max(0.03 * theory(t), 3 * bias),
                              absolute=True))
    for t in (1, 10):
        results.append(Result(f"t={t:3d}: per-coordinate estimate (wrong with R ≠ I)", naive[t], theory(t), 0.0,
                              assert_it=False))
    half = np.log(0.5) / np.log(1 - BETA)
    results.append(Result("correlation half-life t½ = ln 2 / −ln(1−β) (steps)", half, half, 0.0, assert_it=False))
    return results, {"est": est, "naive": naive, "bias": bias, "half": half}


def plot(data, path):
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    tt = np.arange(1, 121)
    ax.semilogy(tt, theory(tt), "k", lw=1.5, label="theory  −(D/2) log(1 − (1−β)^t)")
    ts = sorted(data["est"])
    ax.semilogy(ts, [data["est"][t] for t in ts], "o", color="#1f5fa8", ms=6, label="joint-Gaussian estimate")
    ax.semilogy(ts, [max(data["naive"][t], 1e-3) for t in ts], "s", color="#e8871e", ms=5,
                label="per-coordinate estimate (misses the rotation)")
    ax.axvline(data["half"], color="#999", ls=":")
    ax.text(data["half"] + 1, theory(1), f"correlation half-life ≈ {data['half']:.0f} steps", fontsize=8, color="#666")
    ax.set_xlabel("steps t")
    ax.set_ylabel("I(b₀; b_t)  [nats]")
    ax.set_title(f"§6  Fixed β = {BETA}: one forgetting rate for everything (D = {D})", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    import sys

    main(sys.modules[__name__])
