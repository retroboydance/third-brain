"""§15 check: mixing N(0, I) streams with doubly stochastic (convex) vs orthogonal matrices.

    uv run python scripts/checks/s15_stream_mixing.py

Claim (theory-notes §15, from cmHC, He et al. 2026, docs/papers/he2026-cmhc.md): convex stream mixing
(the Birkhoff polytope used by mHC / cmHC) shrinks the variance of independent N(0, I) streams and,
repeated without a refresh, collapses them to one stream (variance → 1/n, |cos| → 1); orthogonal mixing
keeps N(0, I) exactly and keeps the streams distinct. Also: the entrywise square of an orthogonal
matrix is doubly stochastic (orthostochastic), so "mixing weights summing to one" survive as squared
weights, as in the VP step √(1−β)z + √β ε̂.
"""

from __future__ import annotations

import itertools

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

try:
    from _common import Result, main  # noqa: E402
except ImportError:  # imported as a package module
    from ._common import Result, main  # noqa: E402

TITLE = "§15 Stream mixing: convex (doubly stochastic) vs orthogonal"
DEPTHS = (4, 24, 96)


def run(small: bool = False, seed: int = 0):
    rng = np.random.default_rng(seed)
    n, d, trials = 4, 64, (60 if small else 200)
    perms = [np.eye(n)[list(p)] for p in itertools.permutations(range(n))]

    def doubly_stochastic(lam, w_id=0.95):  # mass near the identity vertex (mHC-lite init), cmHC contraction
        a = rng.dirichlet(np.ones(len(perms) - 1)) * (1 - w_id)
        H = w_id * np.eye(n) + sum(w * P for w, P in zip(a, perms[1:]))
        lp = (n * lam - 1) / (n - 1)
        return lp * H + (1 - lp) / n * np.ones((n, n))

    def orthogonal(theta):  # exp of a random skew matrix, angle scale theta
        S = rng.normal(size=(n, n))
        w, V = np.linalg.eig(theta * (S - S.T) / 2)
        return np.real(V @ np.diag(np.exp(w)) @ np.linalg.inv(V))

    def stats(make, L):
        var, cos = [], []
        for _ in range(trials):
            X = rng.normal(size=(n, d))  # (n streams, d)
            for _ in range(L):
                X = make() @ X
            var.append((X ** 2).mean())
            Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
            cos.append(np.abs((Xn @ Xn.T)[np.triu_indices(n, 1)]).mean())
        return float(np.mean(var)), float(np.mean(cos))

    makers = {"doubly stochastic, λ = 1 (mHC-lite)": lambda: doubly_stochastic(1.0),
              "doubly stochastic, λ = 0.97 (cmHC)": lambda: doubly_stochastic(0.97),
              "orthogonal, angle 0.1": lambda: orthogonal(0.1),
              "orthogonal, angle 0.5": lambda: orthogonal(0.5)}
    table = {name: {L: stats(f, L) for L in DEPTHS} for name, f in makers.items()}
    cos0 = stats(lambda: np.eye(n), 0)[1]
    Q = orthogonal(0.8)
    B = Q ** 2
    ds = table["doubly stochastic, λ = 1 (mHC-lite)"]
    results = [
        Result("convex, 96 steps: variance (→ 1/n)", ds[96][0], 1 / n, 0.15),
        Result("convex, 96 steps: mean |cos| between streams (→ 1)", ds[96][1], 1.0, 0.05),
        Result("convex, 4 steps: variance (info)", ds[4][0], 1.0, 0.0, assert_it=False),
        Result("cmHC λ=0.97, 24 steps: mean |cos| (info)", table["doubly stochastic, λ = 0.97 (cmHC)"][24][1], 1.0, 0.0,
               assert_it=False),
    ]
    for name in ("orthogonal, angle 0.1", "orthogonal, angle 0.5"):
        results += [Result(f"{name}, 96 steps: variance (= 1)", table[name][96][0], 1.0, 0.05),
                    Result(f"{name}, 96 steps: mean |cos| (= start {cos0:.2f})", table[name][96][1], cos0, 0.25)]
    results.append(Result("orthostochastic: max |row/col sum of Q∘Q − 1|",
                          float(max(np.abs(B.sum(0) - 1).max(), np.abs(B.sum(1) - 1).max())), 0.0, 1e-9, absolute=True))
    return results, {"table": table, "n": n}


def plot(data, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for name, res in data["table"].items():
        ls = "-" if name.startswith("orthogonal") else "--"
        axes[0].plot(DEPTHS, [res[L][0] for L in DEPTHS], ls, marker="o", label=name)
        axes[1].plot(DEPTHS, [res[L][1] for L in DEPTHS], ls, marker="o", label=name)
    axes[0].axhline(1 / data["n"], color="k", ls=":", lw=1, label="1/n (collapsed)")
    axes[0].set_title("variance of the streams (N(0, I): 1)", fontsize=10)
    axes[1].set_title("mean |cos| between streams (1: identical)", fontsize=10)
    for a in axes:
        a.set_xscale("log", base=2)
        a.set_xlabel("mixing steps")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    import sys

    main(sys.modules[__name__])
