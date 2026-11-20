"""§2 Rotation invariance: Rz ~ N(0, I) for orthogonal R, and what SIGReg sees.

    uv run python scripts/checks/s2_rotation.py

Three things are checked, because "SIGReg is unchanged by rotation" turns out
to be true for *every* distribution, so it can't be the test of §2:

  (a) Identity: SIGReg(Rz; U) = SIGReg(z; RᵀU) exactly, since (Rz)ᵀu = zᵀ(Rᵀu).
      Directions are uniform, so RᵀU is too: E_U SIGReg is rotation invariant
      for any distribution.
  (b) The real content of §2: rotation leaves the Gaussian's *coordinates*
      unchanged in distribution (axis-aligned Epps–Pulley stays at the null
      value), but changes a non-Gaussian's (the cube's axis EP collapses
      from ≈34 to near the null value as its coordinates become CLT sums).
  (c) Covariance: ‖R Ĉ Rᵀ − I‖_F = ‖Ĉ − I‖_F (Frobenius norm is rotation invariant).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from third_brain.losses import SIGRegConfig, epps_pulley, null_mean, sample_directions  # noqa: E402

try:
    from _common import Result, cov_dev, main, random_rotation  # noqa: E402
except ImportError:
    from ._common import Result, cov_dev, main, random_rotation  # noqa: E402

TITLE = "§2 Rotation invariance"


def axis_ep(x: np.ndarray) -> float:
    """Mean Epps–Pulley statistic of each coordinate (projections on the basis vectors)."""
    return float(epps_pulley(jnp.asarray(x, jnp.float32)).mean())


def run(small: bool = False, seed: int = 0):
    rng = np.random.default_rng(seed)
    n, d = (2048, 64) if small else (8192, 64)
    R = random_rotation(rng, d)
    gauss = rng.standard_normal((n, d))
    cube = rng.uniform(-np.sqrt(3), np.sqrt(3), (n, d))  # unit variance, not Gaussian
    null = null_mean()

    # (a) exact identity with fixed directions U
    U = np.asarray(sample_directions(jax.random.key(seed), d, SIGRegConfig().num_slices), np.float64)
    lhs = np.asarray(epps_pulley(jnp.asarray((gauss @ R.T) @ U, jnp.float32)))
    rhs = np.asarray(epps_pulley(jnp.asarray(gauss @ (R.T @ U), jnp.float32)))

    results = [
        Result("‖RᵀR − I‖_max", np.abs(R.T @ R - np.eye(d)).max(), 0.0, 1e-12, absolute=True),
        Result("det R", np.linalg.det(R), 1.0, 1e-9),
        Result("(a) SIGReg(Rz;U) − SIGReg(z;RᵀU), max over slices", np.abs(lhs - rhs).max(), 0.0, 1e-3, absolute=True),
        Result("(b) Gaussian: axis EP of z  (= null)", axis_ep(gauss), null, 0.25),
        Result("(b) Gaussian: axis EP of Rz (= null)", axis_ep(gauss @ R.T), null, 0.25),
        Result("(b) cube: axis EP of z, in units of null (≫ 1; grows ∝ N)", axis_ep(cube) / null, 1.0, 0.0, assert_it=False),
        Result("(b) cube: axis EP of Rz (≈ null: CLT)", axis_ep(cube @ R.T), null, 0.4),
        Result("(c) ‖RĈRᵀ − I‖_F − ‖Ĉ − I‖_F", cov_dev(gauss @ R.T) - cov_dev(gauss), 0.0, 1e-9, absolute=True),
    ]

    # 2D picture: rotate by 30°
    th = np.pi / 6
    R2 = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    g2 = rng.standard_normal((3000, 2))
    c2 = rng.uniform(-np.sqrt(3), np.sqrt(3), (3000, 2))
    data = {"g2": g2, "c2": c2, "R2": R2}
    return results, data


def plot(data, path):
    g2, c2, R2 = data["g2"], data["c2"], data["R2"]
    panels = [("Gaussian", g2), ("Gaussian, rotated 30°", g2 @ R2.T), ("square", c2), ("square, rotated 30°", c2 @ R2.T)]
    fig, axes = plt.subplots(2, 4, figsize=(13, 5.6), gridspec_kw={"height_ratios": [3, 1]})
    for j, (title, x) in enumerate(panels):
        ax, axh = axes[0, j], axes[1, j]
        ax.scatter(x[:, 0], x[:, 1], s=2, alpha=0.4, color="#1f5fa8" if j < 2 else "#e8871e")
        ax.set_xlim(-3.5, 3.5)
        ax.set_ylim(-3.5, 3.5)
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
        axh.hist(x[:, 0], bins=60, range=(-3.5, 3.5), density=True, color="#999")
        tt = np.linspace(-3.5, 3.5, 200)
        axh.plot(tt, np.exp(-tt**2 / 2) / np.sqrt(2 * np.pi), "k", lw=1)
        axh.set_yticks([])
        ep = float(epps_pulley(jnp.asarray(x[:, :1], jnp.float32))[0])
        axh.set_title(f"x-coordinate (EP = {ep:.1f})", fontsize=8)
    fig.suptitle("§2  Rotating a Gaussian changes nothing; rotating a square changes its coordinate marginals", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    import sys

    main(sys.modules[__name__])
