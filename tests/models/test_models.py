"""Shape and determinism tests for the encoder and the MLP predictor."""

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from third_brain.models import Encoder, MLPPredictor, encode_uint8


def test_encoder_shapes_and_leading_dims():
    enc = Encoder(latent_dim=64, rngs=nnx.Rngs(0))
    x = jnp.zeros((3, 5, 64, 64, 3))
    assert enc(x).shape == (3, 5, 64)
    assert enc(x[0, 0]).shape == (64,)
    obs = jnp.zeros((2, 64, 64, 3), jnp.uint8)
    assert encode_uint8(enc, obs).dtype == jnp.float32


def test_encoder_deterministic_given_seed():
    x = jax.random.uniform(jax.random.key(0), (4, 64, 64, 3))
    a = Encoder(rngs=nnx.Rngs(1))(x)
    b = Encoder(rngs=nnx.Rngs(1))(x)
    c = Encoder(rngs=nnx.Rngs(2))(x)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)


def test_predictor_shapes_and_residual():
    pred = MLPPredictor(latent_dim=8, action_dim=2, hidden=16, rngs=nnx.Rngs(0))
    z = jax.random.normal(jax.random.key(0), (4, 7, 8))
    a = jnp.zeros((4, 7, 2))
    assert pred(z, a).shape == (4, 7, 8)
    pred.out.kernel.value = jnp.zeros_like(pred.out.kernel.value)  # MLP outputs 0 -> identity
    np.testing.assert_allclose(pred(z, a), z, atol=1e-6)
    plain = MLPPredictor(latent_dim=8, action_dim=2, hidden=16, residual=False, rngs=nnx.Rngs(0))
    plain.out.kernel.value = jnp.zeros_like(plain.out.kernel.value)
    np.testing.assert_allclose(plain(z, a), 0.0, atol=1e-6)
