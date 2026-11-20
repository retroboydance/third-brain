"""Latent-planning harness tests (tiny untrained model: checks plumbing, not skill)."""

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from third_brain.configs import ModelConfig, TrainConfig
from third_brain.env import make_params
from third_brain.planning import CEMConfig
from third_brain.planning.latent import PlanningSuite, decode_positions, summarise
from third_brain.train import WorldModel

P = make_params(1)
CFG = TrainConfig(model=ModelConfig(latent_dim=8, channels=(4, 4, 8, 8), pred_hidden=16))
CEM = CEMConfig(horizon=16, n_samples=64, n_elites=8, n_iters=3)
PROBE = {"x_mean": jnp.zeros(8), "x_std": jnp.ones(8), "y_mean": jnp.full(2, 0.5), "W": jnp.zeros((8, 2))}


def suite():
    return PlanningSuite(WorldModel(CFG, rngs=nnx.Rngs(0)), P, CEM, episode_len=30)


def test_true_oracle_reaches_goals():
    """With the true dynamics the harness must solve stage 1 (validates the MPC loop)."""
    out = suite().run("true", jax.random.key(0), 16)
    s = summarise(out, P.goal_radius)
    assert s["reached"].mean() == 1.0


def test_shapes_and_same_episodes_across_planners():
    sut = suite()
    a = sut.run("latent", jax.random.key(1), 4)
    b = sut.run("probe", jax.random.key(1), 4, PROBE)
    c = sut.run("true", jax.random.key(1), 4)
    assert a["pos"].shape == (4, 31, 2) and a["success"].shape == (4, 30)
    for o in (b, c):  # same key -> same starts and goals for every planner
        np.testing.assert_array_equal(o["pos"][:, 0], a["pos"][:, 0])
        np.testing.assert_array_equal(o["goal"], a["goal"])


def test_deterministic():
    sut = suite()
    a = sut.run("latent", jax.random.key(2), 3)
    b = sut.run("latent", jax.random.key(2), 3)
    np.testing.assert_array_equal(a["pos"], b["pos"])


def test_decode_positions():
    probe = {"x_mean": jnp.ones(3), "x_std": 2 * jnp.ones(3), "y_mean": jnp.array([0.1, 0.2]),
             "W": jnp.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])}
    z = jnp.array([[3.0, 5.0, 7.0]])
    np.testing.assert_allclose(decode_positions(z, probe), [[1.1, 2.2]])
