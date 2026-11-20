"""§4 Variance-preserving update: b' = √(1−β) R b + √β ε keeps N(0, I).

    uv run python scripts/checks/s4_vp_update.py

Two runs with the same R (a random rotation) and β:

  stationary  b₀ ~ N(0, I). Covariance error, ‖b‖²/D and SIGReg should stay at
              their sampling-noise levels for 1000 steps.
  converging  b₀ = 0 (collapsed). Unrolling the update,
                  Cov_t − I = (1−β)^t (R^t C₀ R^{−t} − I),
              and the Frobenius norm is rotation invariant, so
                  ‖Cov_t − I‖_F = (1−β)^t ‖C₀ − I‖_F = (1−β)^t √D.
              Sampling noise adds in quadrature. The true covariance at step t
              is (1 − (1−β)^t) I, and each entry's sampling variance scales with
              the true variance squared, so the noise floor is
              (1 − (1−β)^t) · √((D² + D)/N), not the full N(0, I) floor.

Plus the continuous-time claim: for dz = (A − ½I) z dt + dW with A skew, the
stationary covariance Σ solves (A − ½I)Σ + Σ(A − ½I)ᵀ + I = 0; Σ = I works
because A + Aᵀ = 0.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from third_brain.losses import null_mean, sigreg  # noqa: E402

try:
    from _common import Result, cov_dev, main, noise_floor, random_rotation  # noqa: E402
except ImportError:
    from ._common import Result, cov_dev, main, noise_floor, random_rotation  # noqa: E402

TITLE = "§4 Variance-preserving update"
D, BETA = 64, 0.1


def sig(x, k):
    return float(sigreg(jax.random.key(k), jnp.asarray(x, jnp.float32)))


def run(small: bool = False, seed: int = 0):
    rng = np.random.default_rng(seed)
    n, steps = (2048, 200) if small else (8192, 1000)
    R = random_rotation(rng, D)
    a, c = np.sqrt(1 - BETA), np.sqrt(BETA)
    floor = noise_floor(n, D)

    b_st = rng.standard_normal((n, D))
    b_cv = np.zeros((n, D))
    rec_every = max(steps // 100, 1)
    log = {"t": [], "st_dev": [], "cv_dev": [], "st_sig": [], "cv_sig": [], "st_r": []}
    for t in range(steps + 1):
        if t % rec_every == 0 or t <= 40:
            log["t"].append(t)
            log["st_dev"].append(cov_dev(b_st))
            log["cv_dev"].append(cov_dev(b_cv))
            log["st_r"].append(float(np.mean(np.sum(b_st**2, 1)) / D))
            log["st_sig"].append(sig(b_st, t))
            log["cv_sig"].append(sig(b_cv, t))
        b_st = a * b_st @ R.T + c * rng.standard_normal((n, D))
        b_cv = a * b_cv @ R.T + c * rng.standard_normal((n, D))
    log = {k: np.array(v) for k, v in log.items()}

    late = log["t"] >= steps // 2
    pred = lambda t: np.hypot((1 - BETA) ** t * np.sqrt(D), (1 - (1 - BETA) ** t) * floor)  # noqa: E731
    i10, i20 = list(log["t"]).index(10), list(log["t"]).index(20)

    A = rng.standard_normal((D, D))
    A = A - A.T
    M = A - 0.5 * np.eye(D)
    lyap = M @ np.eye(D) + np.eye(D) @ M.T + np.eye(D)

    results = [
        Result("stationary: mean ‖Ĉ−I‖_F, 2nd half (= noise floor)", log["st_dev"][late].mean(), floor, 0.1),
        Result("stationary: mean ‖b‖²/D, 2nd half (= 1)", log["st_r"][late].mean(), 1.0, 0.01),
        Result("stationary: mean SIGReg, 2nd half (= null mean)", log["st_sig"][late].mean(), null_mean(), 0.15),
        Result("converging: ‖Ĉ−I‖_F at t=10", log["cv_dev"][i10], pred(10), 0.03),
        Result("converging: ‖Ĉ−I‖_F at t=20", log["cv_dev"][i20], pred(20), 0.04),
        Result("continuous time: max |Lyapunov residual| at Σ = I", np.abs(lyap).max(), 0.0, 1e-12, absolute=True),
    ]
    return results, {"log": log, "floor": floor, "n": n}


def plot(data, path):
    log, floor = data["log"], data["floor"]
    t = log["t"]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    tt = np.arange(0, 61)
    ax.semilogy(t, log["cv_dev"], "o", ms=3, color="#e8871e", label="start collapsed (b₀ = 0), measured")
    ax.semilogy(tt, np.hypot((1 - BETA) ** tt * np.sqrt(D), (1 - (1 - BETA) ** tt) * floor), color="k", lw=1,
                label="theory: (1−β)^t √D, plus sampling noise")
    ax.semilogy(t, log["st_dev"], "o", ms=3, color="#1f5fa8", label="start at N(0, I), measured")
    ax.axhline(floor, color="#999", ls=":", label=f"sampling noise floor (N = {data['n']})")
    ax.set_xlim(0, 60)
    ax.set_xlabel("step t")
    ax.set_ylabel("‖Ĉ_t − I‖_F")
    ax.set_title(f"covariance error, β = {BETA}, D = {D}", fontsize=10)
    ax.legend(fontsize=8)
    ax2.plot(t, log["st_sig"], color="#1f5fa8", lw=1, label="start at N(0, I)")
    ax2.plot(t, log["cv_sig"], color="#e8871e", lw=1, label="start collapsed")
    ax2.axhline(null_mean(), color="k", ls=":", label=f"Gaussian null mean ({null_mean():.2f})")
    ax2.set_yscale("log")
    ax2.set_xlabel("step t")
    ax2.set_ylabel("SIGReg")
    ax2.set_title("SIGReg stays at the null mean for 1000 steps", fontsize=10)
    ax2.legend(fontsize=8)
    fig.suptitle("§4  b' = √(1−β) R b + √β ε preserves N(0, I) and pulls everything else towards it", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    import sys

    main(sys.modules[__name__])
