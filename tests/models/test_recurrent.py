"""P1–P3: interface, stability, orthogonality, and the theory-notes §4–§5 predictions."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from third_brain.models.predictors import (
    BeliefInvariant,
    BeliefLRU,
    BeliefSelective,
    belief_multistep,
    cayley,
    filter_beliefs,
    skew,
)

D, A = 8, 2


def make(kind):
    r = nnx.Rngs(0)
    return {
        "lru": lambda: BeliefLRU(D, A, belief_dim=D, hidden=16, rngs=r),
        "selective": lambda: BeliefSelective(D, A, belief_dim=D, hidden=16, rngs=r),
        "invariant": lambda: BeliefInvariant(D, A, hidden=16, rngs=r),
        "invariant_innov": lambda: BeliefInvariant(D, A, hidden=16, input_mode="innovation", rngs=r),
        "invariant_sel": lambda: BeliefInvariant(D, A, hidden=16, selective=True, rngs=r),
    }[kind]()


KINDS = ["lru", "selective", "invariant", "invariant_innov", "invariant_sel"]
Z = jax.random.normal(jax.random.key(0), (3, 9, D))
ACT = jax.random.uniform(jax.random.key(1), (3, 8, A), minval=-1, maxval=1)


@pytest.mark.parametrize("kind", KINDS)
def test_interface_and_determinism(kind):
    dyn = make(kind)
    s = filter_beliefs(dyn, Z, ACT)
    assert s.shape[:2] == (3, 9) and s.shape[2] >= dyn.belief_dim
    preds, targets = belief_multistep(dyn, Z, s, ACT, 3)
    assert preds.shape == (3, 6, 3, D)
    np.testing.assert_array_equal(s, filter_beliefs(make(kind), Z, ACT))
    assert np.all(np.isfinite(np.asarray(preds)))


def test_lru_is_stable_and_forgets_at_rate_lambda():
    dyn = make("lru")
    _, _, mod = dyn.eigenvalues()
    assert float(mod.max()) < 1 and float(mod.min()) > 0
    s1 = jax.random.normal(jax.random.key(2), (1, D))
    s2 = jnp.zeros((1, D))
    z, a = jnp.ones((1, D)), jnp.zeros((1, A))
    d0 = float(jnp.linalg.norm(s1 - s2))
    for t in range(1, 30):
        s1, s2 = dyn.update(s1, z, a), dyn.update(s2, z, a)
    assert float(jnp.linalg.norm(s1 - s2)) <= float(mod.max()) ** 29 * d0 * (1 + 1e-4)


def test_selective_decay_in_unit_interval():
    d = make("selective").decay(Z[:, 0], ACT[:, 0])
    assert float(d.min()) > 0 and float(d.max()) < 1


def test_cayley_rotations_are_orthogonal():
    dyn = make("invariant")
    a = jax.random.uniform(jax.random.key(3), (50, A), minval=-1, maxval=1)
    R = dyn.rotation(a)
    np.testing.assert_allclose(jnp.einsum("nij,nik->njk", R, R), np.broadcast_to(np.eye(D), (50, D, D)), atol=1e-5)
    np.testing.assert_allclose(np.linalg.det(np.asarray(R)), 1.0, atol=1e-4)
    W = dyn.W()
    np.testing.assert_allclose(W.T @ W, np.eye(D), atol=1e-5)
    big = cayley(skew(5.0 * jax.random.normal(jax.random.key(4), (D, D))))  # large angles too
    np.testing.assert_allclose(big.T @ big, np.eye(D), atol=1e-4)


def stationary_variance(dyn, inputs_fn, steps, n=4096, key=0):
    """Iterate update with inputs from inputs_fn(t, prev) and random actions; return mean Var(b)."""
    k = jax.random.key(key)
    s = dyn.init((n,))
    s = s.at[:, :D].set(jax.random.normal(jax.random.fold_in(k, 99), (n, D)))  # b_0 ~ N(0, I)
    s = s.at[:, 2 * D :].set(1.0) if s.shape[-1] > D else s
    z = jax.random.normal(jax.random.fold_in(k, 98), (n, D))
    upd = jax.jit(dyn.update)
    for t in range(steps):
        z = inputs_fn(jax.random.fold_in(k, t), z)
        a = jax.random.uniform(jax.random.fold_in(k, 10_000 + t), (n, A), minval=-1, maxval=1)
        s = upd(s, z, a)
    b = np.asarray(s[:, :D])
    return b.var(0).mean(), np.linalg.norm(np.cov(b, rowvar=False) - np.eye(D))


def test_p3_preserves_n01_with_independent_inputs():
    """theory-notes §4: b ~ N(0, I), u ~ N(0, I) independent -> b' ~ N(0, I), for any β, R(a), W."""
    dyn = make("invariant")
    dyn.beta_logit.value = jnp.array(math.log(0.2 / 0.8))
    var, dev = stationary_variance(dyn, lambda k, z: jax.random.normal(k, z.shape), steps=50)
    assert abs(var - 1) < 0.03
    assert dev < 2.0 * math.sqrt((D * D + D) / 4096)  # within twice the sampling-noise floor


def _p3_no_rotation(input_mode, beta=0.1, rho=0.9):
    dyn = BeliefInvariant(D, A, hidden=16, input_mode=input_mode, rngs=nnx.Rngs(0))
    dyn.K.value = jnp.zeros_like(dyn.K.value)  # R = I (θ = 0)
    dyn.S_W.value = jnp.zeros_like(dyn.S_W.value)  # W = I
    dyn.beta_logit.value = jnp.array(math.log(beta / (1 - beta)))
    dyn.rho_logit.value = jnp.array(math.log(rho / (1 - rho)))
    return dyn


def ar1(rho):
    return lambda k, z: rho * z + math.sqrt(1 - rho**2) * jax.random.normal(k, z.shape)


def test_p3_with_correlated_inputs_inflates_as_theory_predicts():
    """theory-notes §5: with z AR(1) (corr ρ) and R = I, Var(b) = (1 + aρ)/(1 − aρ), a = √(1 − β)."""
    a = math.sqrt(0.9)
    predicted = (1 + a * 0.9) / (1 - a * 0.9)  # ≈ 12.7
    var, _ = stationary_variance(_p3_no_rotation("z"), ar1(0.9), steps=300)
    assert abs(var / predicted - 1) < 0.1


def test_p3_innovation_input_restores_unit_variance():
    var, dev = stationary_variance(_p3_no_rotation("innovation"), ar1(0.9), steps=300)
    assert abs(var - 1) < 0.05


def test_p3_selective_beta_per_dimension():
    dyn = make("invariant_sel")
    beta = dyn.beta(Z[:, 0], ACT[:, 0])
    assert beta.shape == (3, D)
    assert float(beta.min()) > 0 and float(beta.max()) < 1
    np.testing.assert_allclose(beta, 0.1, atol=0.05)  # initialised near β = 0.1


def test_rotate_cg_matches_exact():
    """Planning applies R(a) by conjugate gradients (models/predictors/recurrent.py, cayley_apply_cg)."""
    from third_brain.models.predictors.recurrent import BeliefInvariant, cg_iters_for

    for scale in (1.0, 6.0):  # trained-size rotations, and much larger ones
        dyn = BeliefInvariant(16, 2, 32, 1, rot_scale=0.1 * scale, rngs=nnx.Rngs(0))
        a = jax.random.uniform(jax.random.key(1), (64, 2), minval=-1, maxval=1)
        b = jax.random.normal(jax.random.key(2), (64, 16))
        exact = dyn.rotate(a, b)
        dyn.rot_cg_iters = cg_iters_for(dyn.max_rotation_rate())
        np.testing.assert_allclose(dyn.rotate(a, b), exact, atol=2e-5)
        np.testing.assert_allclose(jnp.linalg.norm(dyn.rotate(a, b), axis=-1), jnp.linalg.norm(b, axis=-1), rtol=1e-5)
