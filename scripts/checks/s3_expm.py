"""§3 Rotations from the Lie algebra: R = expm(S − Sᵀ) is a rotation; the flow
dz/dt = A z stays on its sphere.

    uv run python scripts/checks/s3_expm.py

Also checks the float32 accuracy of jax.scipy.linalg.expm as ‖A‖ grows (the
code runs in float32): it stays orthogonal to ~1e-6 up to spectral radius ~250, and shows why the flow must use expm and not Euler:
one Euler step z + hAz has ‖·‖² = ‖z‖² + h²‖Az‖² exactly (zᵀAz = 0 for skew A),
so Euler always spirals outwards.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

try:
    from _common import Result, main  # noqa: E402
except ImportError:
    from ._common import Result, main  # noqa: E402

TITLE = "§3 Rotations from the Lie algebra"
D = 64


def skew(rng, d, scale):
    s = scale * rng.standard_normal((d, d)) / np.sqrt(d)  # spectral radius of A ≈ 2·scale·√2
    return s - s.T


def run(small: bool = False, seed: int = 0):
    rng = np.random.default_rng(seed)
    results = []
    expm = jax.jit(jax.scipy.linalg.expm)

    acc = {}
    for scale in (0.1, 1.0, 10.0, 100.0):
        A = skew(rng, D, scale)
        R = np.asarray(expm(jnp.asarray(A, jnp.float32)), np.float64)
        err = np.abs(R.T @ R - np.eye(D)).max()
        acc[scale] = (np.abs(np.linalg.eigvals(A)).max(), err)
        results.append(Result(f"float32 ‖RᵀR − I‖_max, ‖A‖≈{acc[scale][0]:.1f}", err, 0.0, 2e-5, absolute=True))
        # det multiplies D singular values, each off by ≲ 1e-5, so its error can reach ≈ D·1e-5.
        results.append(Result(f"det R, ‖A‖≈{acc[scale][0]:.1f}", np.linalg.det(R), 1.0, D * 1.5e-5))

    # flow: z(t) = expm(tA) z0 vs Euler
    A = skew(rng, D, 1.0)
    z0 = rng.standard_normal(D)
    ts = np.linspace(0, 10, 201)
    flow = np.stack([np.asarray(expm(jnp.asarray(t * A, jnp.float32)) @ jnp.asarray(z0, jnp.float32)) for t in ts])
    norms_flow = np.linalg.norm(flow, axis=1) / np.linalg.norm(z0)
    euler = {}
    for h in (0.01, 0.05):
        z, out = z0.copy(), [1.0]
        for _ in range(int(10 / h)):
            z_new = z + h * A @ z
            out.append(np.linalg.norm(z_new) / np.linalg.norm(z0))
            z = z_new
        euler[h] = (np.linspace(0, 10, len(out)), np.array(out))
    one = z0 + 0.05 * A @ z0
    results += [
        Result("flow: max |‖z(t)‖/‖z0‖ − 1|, t∈[0,10]", np.abs(norms_flow - 1).max(), 0.0, 1e-4, absolute=True),
        Result("Euler one step: ‖z+hAz‖² − (‖z‖² + h²‖Az‖²)", one @ one - (z0 @ z0 + 0.05**2 * (A @ z0) @ (A @ z0)),
               0.0, 1e-9, absolute=True),
        Result("Euler h=0.05: norm growth at t=10", euler[0.05][1][-1], 1.0, 0.0, assert_it=False),
    ]
    return results, {"ts": ts, "norms_flow": norms_flow, "euler": euler, "acc": acc}


def plot(data, path):
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax.plot(data["ts"], data["norms_flow"], lw=2.5, label="expm(tA) z₀")
    for h, (t, n) in data["euler"].items():
        ax.plot(t, n, lw=1.5, ls="--", label=f"Euler, h = {h}")
    ax.set_xlabel("t")
    ax.set_ylabel("‖z(t)‖ / ‖z₀‖")
    ax.set_title("flow dz/dt = Az: expm stays on the sphere, Euler spirals out", fontsize=10)
    ax.legend()
    sc = sorted(data["acc"])
    ax2.loglog([data["acc"][s][0] for s in sc], [max(data["acc"][s][1], 1e-16) for s in sc], "o-")
    ax2.set_xlabel("spectral radius of A")
    ax2.set_ylabel("max |RᵀR − I|  (float32)")
    ax2.set_title("float32 expm stays orthogonal to ~1e-6 even for large ‖A‖", fontsize=10)
    fig.suptitle("§3  Rotations from skew-symmetric matrices", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    import sys

    main(sys.modules[__name__])
