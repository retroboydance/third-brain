"""§1 Concentration on a shell: ‖z‖² ~ χ²_D, and ‖z‖/√D concentrates at 1.

    uv run python scripts/checks/s1_shell.py
"""

from __future__ import annotations

import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

try:
    from _common import Result, main  # noqa: E402
except ImportError:  # imported as scripts.checks.s1_shell
    from ._common import Result, main  # noqa: E402

TITLE = "§1 Concentration on a shell"
DIMS = (2, 16, 64, 256)


def chi_moments(d: int) -> tuple[float, float]:
    """Exact mean and std of ‖z‖ for z ~ N(0, I_d): E‖z‖ = √2 Γ((d+1)/2) / Γ(d/2), Var = d − E²."""
    mean = math.sqrt(2) * math.exp(math.lgamma((d + 1) / 2) - math.lgamma(d / 2))
    return mean, math.sqrt(d - mean**2)


def run(small: bool = False, seed: int = 0):
    rng = np.random.default_rng(seed)
    n = 20_000 if small else 200_000
    results, radii = [], {}
    for d in DIMS:
        z = rng.standard_normal((n, d))
        sq = np.sum(z**2, axis=1)  # (n,) ~ χ²_d
        r = np.sqrt(sq / d)  # (n,) ‖z‖/√D
        radii[d] = r
        m, s = chi_moments(d)
        results += [
            Result(f"D={d}: mean ‖z‖²  (= D)", sq.mean(), d, 0.02),
            Result(f"D={d}: var ‖z‖²   (= 2D)", sq.var(), 2 * d, 0.05),
            Result(f"D={d}: std ‖z‖/√D (exact χ)", r.std(), s / math.sqrt(d), 0.03),
            Result(f"D={d}: std ‖z‖/√D vs approx 1/√(2D)", r.std(), 1 / math.sqrt(2 * d), 0.03, assert_it=False),
        ]
    return results, {"radii": radii}


def plot(data, path):
    fig, ax = plt.subplots(figsize=(7, 4))
    for d, r in data["radii"].items():
        ax.hist(r, bins=200, range=(0, 2.2), density=True, histtype="step", lw=2, label=f"D = {d}")
    ax.axvline(1, color="k", ls=":", lw=1)
    ax.set_xlabel("‖z‖ / √D")
    ax.set_ylabel("density")
    ax.set_title("§1  Gaussian samples live on a shell of radius √D (width ≈ 1/√(2D))")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    import sys

    main(sys.modules[__name__])
