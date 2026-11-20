"""Shared helpers for the theory checks in scripts/checks/.

Each check module defines
    run(small: bool = False, seed: int = 0) -> (results: list[Result], data: dict)
    plot(data: dict, path: pathlib.Path) -> None
and a `__main__` that prints the results and saves the figure to
docs/figures/checks/<module>.png. `small=True` is a fast version for pytest.
"""

from __future__ import annotations

import dataclasses
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
FIG_DIR = ROOT / "docs" / "figures" / "checks"


@dataclasses.dataclass
class Result:
    name: str
    measured: float
    expected: float
    tol: float  # relative unless absolute=True
    absolute: bool = False
    assert_it: bool = True  # False: shown for information (e.g. an approximation's error)

    @property
    def ok(self) -> bool:
        scale = 1.0 if self.absolute else max(abs(self.expected), 1e-12)
        return abs(self.measured - self.expected) <= self.tol * scale


def report(title: str, results: list[Result]) -> bool:
    print(f"\n{title}")
    w = max(len(r.name) for r in results)
    for r in results:
        tag = ("ok  " if r.ok else "FAIL") if r.assert_it else "info"
        tol = f"±{r.tol:g}" + ("" if r.absolute else " rel")
        print(f"  [{tag}] {r.name:<{w}}  measured {r.measured:12.6g}   expected {r.expected:12.6g}   ({tol})")
    passed = all(r.ok for r in results if r.assert_it)
    print("  -> all checks pass" if passed else "  -> SOME CHECKS FAIL")
    return passed


def main(module) -> None:
    results, data = module.run(small="--small" in sys.argv)
    passed = report(module.TITLE, results)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / f"{pathlib.Path(module.__file__).stem}.png"
    module.plot(data, path)
    print(f"  figure: {path.relative_to(ROOT)}")
    sys.exit(0 if passed else 1)


def random_rotation(rng: np.random.Generator, d: int) -> np.ndarray:
    """Haar-random rotation (det +1) via QR with the sign fix."""
    q, r = np.linalg.qr(rng.standard_normal((d, d)))
    q = q * np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q


def cov_dev(x: np.ndarray) -> float:
    """‖Ĉ − I‖_F for samples x (N, D), Ĉ the second-moment matrix (mean assumed 0)."""
    c = x.T @ x / x.shape[0]
    return float(np.linalg.norm(c - np.eye(x.shape[1])))


def noise_floor(n: int, d: int) -> float:
    """E‖Ĉ − I‖_F for x ~ N(0, I): each entry of Ĉ − I has variance (1 + δ_ij)/N,
    so E‖Ĉ − I‖_F² = (D² + D)/N."""
    return float(np.sqrt((d * d + d) / n))
