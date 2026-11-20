"""SIGReg: Sketched Isotropic Gaussian Regularisation (LeJEPA, Balestriero & LeCun 2025).

Pushes a batch of embeddings Z (N, D) towards N(0, I_D):

  1. Draw M random unit directions u_1..u_M (fresh every step).
  2. Project: s_m = Z u_m ∈ ℝ^N.
  3. Score each s_m against N(0, 1) with the Epps–Pulley statistic
         EP(s) = N ∫ |φ̂_s(t) − φ(t)|² w(t) dt,
     φ̂_s(t) = mean_n exp(i t s_n) (empirical characteristic function),
     φ(t) = exp(−t²/2) (that of N(0, 1)), w(t) = exp(−t²/2).
  4. Average over directions.

Matches the reference library (github.com/rbalestr-lab/lejepa,
`univariate/epps_pulley.py` + `multivariate/slicing.py`, commit c293d29):
trapezoid rule on t ∈ [0, t_max] with doubled weights, which equals the
trapezoid rule on [−t_max, t_max] because the integrand is even. The paper's
pseudocode uses a coarser grid on [−5, 5]; see docs/decisions.md.

Scale (derived in docs/theory-notes.md §SIGReg, checked in the tests):
  Gaussian batch:   E[EP] = ∫ (1 − φ(t)²) w(t) dt ≈ 1.06 for any N (not 0!)
  Collapsed batch:  EP = N ∫ (1 − φ(t))² w(t) dt ≈ 0.41 N
Use `null_mean()` for the exact value on the chosen grid.
"""

from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp


@dataclasses.dataclass(frozen=True)
class SIGRegConfig:
    num_slices: int = 256  # M
    t_max: float = 3.0  # integrate over [−t_max, t_max]
    n_points: int = 17  # grid points on [0, t_max]


def quadrature(t_max: float = 3.0, n_points: int = 17) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Grid t (T,), target CF φ(t) (T,), and weights (T,) that include w(t)
    and the symmetry doubling. ∫_ℝ f(t) w(t) dt ≈ Σ_k weights_k f(t_k) for even f."""
    t = jnp.linspace(0.0, t_max, n_points)  # (T,)
    dt = t_max / (n_points - 1)
    trap = jnp.full(n_points, 2 * dt).at[0].set(dt).at[-1].set(dt)  # (T,)
    phi = jnp.exp(-0.5 * t**2)  # (T,)
    return t, phi, trap * phi


def epps_pulley(s: jax.Array, t_max: float = 3.0, n_points: int = 17) -> jax.Array:
    """Epps–Pulley statistic of each column of s (N, K) against N(0, 1). Returns (K,)."""
    t, phi, weights = quadrature(t_max, n_points)
    st = s[..., None] * t  # (N, K, T)
    cos_mean = jnp.cos(st).mean(axis=0)  # (K, T)  Re φ̂
    sin_mean = jnp.sin(st).mean(axis=0)  # (K, T)  Im φ̂
    err = (cos_mean - phi) ** 2 + sin_mean**2  # (K, T)  |φ̂ − φ|²
    return s.shape[0] * (err @ weights)  # (K,)


def sample_directions(key: jax.Array, dim: int, num: int) -> jax.Array:
    """`num` directions uniform on the unit sphere in ℝ^dim, as columns (dim, num)."""
    a = jax.random.normal(key, (dim, num))  # (D, M)
    return a / jnp.linalg.norm(a, axis=0, keepdims=True)


def sigreg_per_slice(key: jax.Array, z: jax.Array, cfg: SIGRegConfig = SIGRegConfig()) -> jax.Array:
    """Epps–Pulley statistic along each of M random directions. z (N, D) -> (M,)."""
    u = sample_directions(key, z.shape[-1], cfg.num_slices)  # (D, M)
    return epps_pulley(z @ u, cfg.t_max, cfg.n_points)  # (M,)


def sigreg(key: jax.Array, z: jax.Array, cfg: SIGRegConfig = SIGRegConfig()) -> jax.Array:
    """SIGReg loss: mean Epps–Pulley statistic over M random directions.

    z: (N, D). Flatten batch and time first: z.reshape(-1, D).
    The key picks the directions; pass a fresh one each training step.
    """
    return sigreg_per_slice(key, z, cfg).mean()


def null_mean(t_max: float = 3.0, n_points: int = 17) -> float:
    """E[EP] when the projections really are N(0, 1), on this grid.

    E|φ̂(t) − φ(t)|² = Var(mean_n e^{its_n}) = (1 − φ(t)²)/N, so
    E[EP] = Σ_k weights_k (1 − φ_k²), independent of N.
    """
    _, phi, weights = quadrature(t_max, n_points)
    return float(jnp.sum(weights * (1.0 - phi**2)))
