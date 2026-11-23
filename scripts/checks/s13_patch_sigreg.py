"""§13 SIGReg on a grid of patch latents: pooled over positions, or per position?

    uv run python scripts/checks/s13_patch_sigreg.py

A patch encoder gives every frame a grid of latents z_{n,p} ∈ ℝ^D (n = frame, p = patch
position). Two ways to apply SIGReg:

  pooled:        SIGReg on all N·P vectors together
  per position:  SIGReg across the N frames at each position p, averaged over p

The worry (the same failure as the whole-frame encoder, where the agent's position supplied
the spread and the walls were dropped): with pooled SIGReg, a *content-free* encoder,
z_{n,p} = e_p (a learned vector per position, identical for every frame), might already look
Gaussian, so nothing would force the latents to describe what is in the patch. Result: it
doesn't. 64 positions are 64 points, and 64 points can't look Gaussian in 32 dimensions, so
pooled SIGReg punishes a content-free grid almost as hard as per-position SIGReg does.
The real loophole is a *continuous* factor copied into every patch (check 4).

Checks:
  1. Per position, a content-free encoder is a collapsed batch at every position, so its
     loss is at least the collapse value N ∫ (1 − φ)² w ≈ 0.41 N (exact formula).
  2. Pooled, optimise the P content-free vectors e_p directly to minimise SIGReg: how low
     does it go, compared with the collapse value and with a truly Gaussian batch (≈ 1.06)?
  3. Per position, give each patch one binary content bit (wall / no wall, p = 0.4) and
     optimise the two latents per position: how much of the collapse penalty does a single
     bit of content remove? (It shows what per-position SIGReg asks for: rich content.)
  4. k independent Gaussian factors (e.g. the agent's x, y: k = 2), embedded linearly in
     D = 32 at the best scale: SIGReg against k. It reaches the Gaussian value only near
     k = D: SIGReg asks for about D independent factors of variation per position.
  5. ...unless the embedding is nonlinear. One scalar x ~ U(0, 1), mapped to D = 32 by
     random cosines z_d = √2 cos(ω_d x + b_d), ω_d ~ N(0, Ω²): smooth for small Ω, a
     "hash" of x for large Ω. SIGReg falls to near the Gaussian value as Ω grows: a single
     continuous variable, scrambled, satisfies SIGReg. (Found in the first masked-patch run:
     every patch latent was a jagged function of the agent's exact position.)
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import optax  # noqa: E402

from third_brain.losses.sigreg import SIGRegConfig, epps_pulley, null_mean, quadrature, sample_directions  # noqa: E402

try:
    from _common import Result, main  # noqa: E402
except ImportError:
    from ._common import Result, main  # noqa: E402

TITLE = "§13 Patch latents: neither pooled nor per-position SIGReg is fooled by position alone; it asks for ~D factors"


def collapse_value(n: int) -> float:
    """EP of n identical samples at 0: n · Σ_k w_k (1 − φ_k)²."""
    _, phi, w = quadrature()
    return float(n * jnp.sum(w * (1 - phi) ** 2))


def sig(key, z, m):  # z (N, D) -> mean EP over m directions
    u = sample_directions(key, z.shape[-1], m)  # (D, M)
    return epps_pulley(z @ u).mean()


def sig_per_position(key, z, m):  # z (N, P, D): same directions at every position
    u = sample_directions(key, z.shape[-1], m)  # (D, M)
    s = jnp.einsum("npd,dm->pnm", z, u)  # (P, N, M)
    return jax.vmap(epps_pulley)(s).mean()


def optimise(loss_fn, init, steps, seed, lr=0.05):
    opt = optax.adam(lr)
    state = opt.init(init)

    @jax.jit
    def step(x, state, key):
        val, g = jax.value_and_grad(loss_fn)(x, key)
        upd, state = opt.update(g, state)
        return optax.apply_updates(x, upd), state, val

    x, key, trace = init, jax.random.key(seed), []
    for _ in range(steps):
        key, k = jax.random.split(key)
        x, state, val = step(x, state, k)
        trace.append(float(val))
    return x, np.array(trace)


def run(small: bool = False, seed: int = 0):
    P, D, N = 64, 32, 128
    M, steps = (64, 150) if small else (128, 400)
    key = jax.random.key(seed)
    results = []

    # 1. content-free, per position: every position is a collapsed batch
    e = jax.random.normal(key, (P, D))  # any position embeddings
    z_free = jnp.broadcast_to(e[None], (N, P, D))  # (N, P, D)
    per_pos_free = float(sig_per_position(jax.random.key(seed + 1), z_free, M))
    lower = collapse_value(N)
    results.append(Result("1. per-position SIGReg of a content-free grid ≥ collapse 0.41·N", min(per_pos_free, lower),
                          lower, 1e-4))
    results.append(Result("   (measured, random position vectors)", per_pos_free, lower, 0, assert_it=False))

    # 2. content-free, pooled: optimise the P vectors; batch = each vector repeated N times
    def pooled_loss(e, k):
        return sig(k, jnp.repeat(e, N, axis=0), M)  # (N·P, D)

    e_opt, trace_pooled = optimise(pooled_loss, 0.5 * jax.random.normal(key, (P, D)), steps, seed)
    pooled_free = float(np.mean([pooled_loss(e_opt, jax.random.key(1000 + i)) for i in range(8)]))
    gauss = float(np.mean([sig(jax.random.key(2000 + i), jax.random.normal(jax.random.key(3000 + i), (N * P, D)), M)
                           for i in range(8)]))
    results.append(Result("2. pooled, optimised content-free: loss (vs collapse below)", pooled_free, lower, 0,
                          assert_it=False))
    results.append(Result("   pooled Gaussian batch N·P (≈ null)", gauss, null_mean(), 0.15))
    results.append(Result("   pooled punishes content-free nearly as hard (0.5 < pooled / collapse < 1)",
                          float(0.5 < pooled_free / lower < 1.0), 1.0, 0, absolute=True))

    # 3. per position, one Bernoulli(0.4) bit of content per patch; optimise the two latents per position
    bits = jax.random.bernoulli(jax.random.key(seed + 2), 0.4, (N, P))  # (N, P)

    def bit_loss(ab, k):
        a, b = ab  # (P, D) each
        z = jnp.where(bits[..., None], b[None], a[None])  # (N, P, D)
        return sig_per_position(k, z, M)

    ab0 = (0.1 * jax.random.normal(key, (P, D)), 0.1 * jax.random.normal(jax.random.key(seed + 3), (P, D)))
    ab, trace_bit = optimise(bit_loss, ab0, steps, seed + 4)
    per_pos_bit = float(np.mean([bit_loss(ab, jax.random.key(4000 + i)) for i in range(8)]))
    results.append(Result("3. per position, one content bit, optimised: loss / collapse", per_pos_bit / lower, 1.0, 0,
                          assert_it=False))
    results.append(Result("   one bit removes part, not most, of the penalty (0.4 < ratio < 1)",
                          float(0.4 < per_pos_bit / lower < 1.0), 1.0, 0, absolute=True))
    # 4. k Gaussian factors embedded in D dims (one position), best overall scale
    ks = [1, 2, 4, 8, 16, 32]
    factor_loss = []
    for k in ks:
        a = jax.random.normal(jax.random.key(seed + 10 + k), (N, k))
        q = jnp.linalg.qr(jax.random.normal(jax.random.key(seed + 50 + k), (D, D)))[0][:, :k]  # (D, k) orthonormal
        best = min(float(np.mean([sig(jax.random.key(5000 + i), c * a @ q.T, M) for i in range(4)]))
                   for c in np.sqrt(D / k) * np.array([0.5, 0.7, 1.0, 1.4]))
        factor_loss.append(best)
    results.append(Result("4. SIGReg with k = 2 factors / collapse", factor_loss[1] / lower, 1.0, 0, assert_it=False))
    results.append(Result("   k = 32 factors ≈ Gaussian value (scale fitted, so a little below)", factor_loss[-1], null_mean(), 0.5))
    results.append(Result("   loss falls with k (monotone)", float(all(np.diff(factor_loss) < 0)), 1.0, 0, absolute=True))
    results.append(Result("   k = 2 is still > 10× the Gaussian value", float(factor_loss[1] > 10 * null_mean()), 1.0, 0,
                          absolute=True))
    # 5. one scalar, scrambled by random cosines of growing frequency
    x = jax.random.uniform(jax.random.key(seed + 90), (N, 1))
    omegas = [1.0, 3.0, 10.0, 30.0, 100.0]
    hash_loss = []
    for om in omegas:
        w_ = om * jax.random.normal(jax.random.key(seed + 91), (1, D))
        b_ = jax.random.uniform(jax.random.key(seed + 92), (1, D), maxval=2 * np.pi)
        z = np.sqrt(2.0) * jnp.cos(x @ w_ + b_)  # (N, D)
        hash_loss.append(float(np.mean([sig(jax.random.key(6000 + i), z, M) for i in range(4)])))
    results.append(Result("5. one scalar, smooth embedding (Ω = 1): SIGReg / collapse", hash_loss[0] / lower, 1.0, 0, assert_it=False))
    results.append(Result("   one scalar, scrambled (Ω = 100): SIGReg", hash_loss[-1], null_mean(), 0, assert_it=False))
    results.append(Result("   scrambling one scalar gets within 3× of Gaussian", float(hash_loss[-1] < 3 * null_mean()), 1.0, 0, absolute=True))
    results.append(Result("   and beats 8 linear factors", float(hash_loss[-1] < factor_loss[3]), 1.0, 0, absolute=True))
    data = dict(omegas=omegas, hash_loss=hash_loss, ks=ks, factor_loss=factor_loss, trace_pooled=trace_pooled, trace_bit=trace_bit, lower=lower, null=null_mean(), per_pos_free=per_pos_free,
                pooled_free=pooled_free, per_pos_bit=per_pos_bit, N=N)
    return results, data


def plot(data, path):
    fig, (ax, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 4))
    ax3.plot(data["omegas"], data["hash_loss"], "o-", color="#8a3ab9")
    ax3.axhline(data["lower"], ls="--", color="k", lw=1, label="collapse")
    ax3.axhline(data["null"], ls=":", color="gray", lw=1, label="Gaussian batch")
    ax3.set_xscale("log"), ax3.set_yscale("log")
    ax3.set_xlabel("Ω: how jagged the map from one scalar to ℝ³² is")
    ax3.set_title("one variable, scrambled, satisfies SIGReg", fontsize=9)
    ax3.legend(fontsize=7)
    ax.plot(data["trace_pooled"], label="pooled SIGReg, content-free grid (optimised)", color="#c8102e")
    ax.plot(data["trace_bit"], label="per-position SIGReg, one content bit per patch (optimised)", color="#1f5fa8")
    ax.axhline(data["lower"], ls="--", color="k", lw=1, label=f"per-position, content-free = collapse ≈ 0.41·N = {data['lower']:.0f}")
    ax.axhline(data["null"], ls=":", color="gray", lw=1, label=f"Gaussian batch ≈ {data['null']:.2f}")
    ax.set_yscale("log")
    ax.set_xlabel("optimisation step")
    ax.set_ylabel("SIGReg (Epps–Pulley)")
    ax.set_title(f"N = {data['N']} frames, 64 patches, D = 32", fontsize=9)
    ax.legend(fontsize=7)
    ax2.plot(data["ks"], data["factor_loss"], "o-", color="#2a7f3e")
    ax2.axhline(data["lower"], ls="--", color="k", lw=1, label="collapse")
    ax2.axhline(data["null"], ls=":", color="gray", lw=1, label="Gaussian batch")
    ax2.set_xscale("log", base=2), ax2.set_yscale("log")
    ax2.set_xlabel("k independent Gaussian factors (D = 32)")
    ax2.set_ylabel("SIGReg at one position")
    ax2.set_title("how many factors SIGReg asks for", fontsize=9)
    ax2.legend(fontsize=7)
    fig.suptitle(TITLE, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    import sys

    main(sys.modules[__name__])
