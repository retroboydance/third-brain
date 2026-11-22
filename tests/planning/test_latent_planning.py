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


# --- belief-state models (M4 part B3) ---------------------------------------------------------

import dataclasses  # noqa: E402

import pytest  # noqa: E402

from third_brain.models.predictors.belief import belief_multistep, filter_beliefs  # noqa: E402


def belief_model(dynamics, p3_input="z"):
    cfg = dataclasses.replace(CFG, model=dataclasses.replace(CFG.model, dynamics=dynamics, belief_dim=8,
                                                             p3_input=p3_input))
    return WorldModel(cfg, rngs=nnx.Rngs(0))


@pytest.mark.parametrize("dynamics,p3_input", [("mlp", "z"), ("invariant", "innovation")])
def test_belief_planning_shapes_and_same_episodes(dynamics, p3_input):
    sut = PlanningSuite(belief_model(dynamics, p3_input), P, CEM, episode_len=12)
    assert sut.belief
    a = sut.run("latent", jax.random.key(1), 3)
    b = sut.run("probe", jax.random.key(1), 3, PROBE)
    ref = suite().run("latent", jax.random.key(1), 3)
    assert a["pos"].shape == (3, 13, 2) and a["success"].shape == (3, 12)
    assert np.isfinite(a["pos"]).all() and np.isfinite(b["pos"]).all()
    np.testing.assert_array_equal(a["pos"][:, 0], ref["pos"][:, 0])  # same starts as the memoryless planner


def test_belief_rollout_matches_training_imagination():
    """The planner's imagined rollout is the same open loop as belief_multistep (what H1 measured)."""
    model = belief_model("invariant", "innovation")
    sut = PlanningSuite(model, P, CEM)
    key = jax.random.key(3)
    z = jax.random.normal(key, (1, 6, 8))  # (B, T+1, D)
    acts = jax.random.uniform(jax.random.fold_in(key, 1), (1, 5, 2), minval=-1, maxval=1)
    b = filter_beliefs(model.dynamics, z, acts)  # (1, 6, Db)
    preds, _ = belief_multistep(model.dynamics, z, b, acts, horizon=5)  # start t = 0 only
    mine = sut.model_rollout(sut.state, (b[0, 0], z[0, 0]), acts[0])  # (5, D)
    np.testing.assert_allclose(mine, preds[0, 0], rtol=1e-5, atol=1e-5)


def test_replan_every():
    sut = PlanningSuite(belief_model("mlp"), P, CEM, episode_len=10, replan_every=4)
    assert sut.T == 12 and sut.n_plans == 3  # rounded up to a multiple of k
    out = sut.run("latent", jax.random.key(0), 2)
    assert out["pos"].shape == (2, 13, 2)
    true = PlanningSuite(belief_model("mlp"), P, CEM, episode_len=30, replan_every=4).run("true", jax.random.key(0), 8)
    assert summarise(true, P.goal_radius)["reached"].mean() == 1.0  # open-loop chunks still solve it with true dynamics
    with pytest.raises(ValueError):
        PlanningSuite(belief_model("mlp"), P, CEM, replan_every=CEM.horizon + 1)


def test_distance_mode():
    """Mode 'distance' (avenue A): the cost is a learned step count on predicted latents."""
    from third_brain.models import DistanceHead

    head = DistanceHead(8, 4, 16, rngs=nnx.Rngs(0))
    sut = PlanningSuite(belief_model("mlp"), P, CEM, episode_len=6, distance_head=head)
    out = sut.run("distance", jax.random.key(0), 2)
    assert out["pos"].shape == (2, 7, 2) and np.isfinite(out["pos"]).all()
    sut.set_head(DistanceHead(8, 4, 16, rngs=nnx.Rngs(1)))
    out2 = sut.run("distance", jax.random.key(0), 2)
    np.testing.assert_array_equal(out["pos"][:, 0], out2["pos"][:, 0])  # same episodes, different head
    with pytest.raises(ValueError):
        PlanningSuite(belief_model("mlp"), P, CEM).run("distance", jax.random.key(0), 1)


def test_true_distance_mode_and_lookup():
    """Diagnostic 'true_distance': true dynamics + learned cost through a φ lattice. The bilinear lookup
    reproduces φ exactly at lattice points."""
    from third_brain.models import DistanceHead

    head = DistanceHead(8, 4, 16, rngs=nnx.Rngs(0))
    sut = PlanningSuite(belief_model("mlp"), P, CEM, episode_len=5, distance_head=head)
    grid = sut._phi_grid(sut.state, sut.head_state)  # (G, G, 4)
    x0, c = sut._lattice_x0, sut._lattice_c
    p = jnp.array([x0 + 3 * c, x0 + 5 * c])
    np.testing.assert_allclose(sut._lookup(grid, p), grid[3, 5], atol=1e-5)
    mid = sut._lookup(grid, jnp.array([x0 + 3.5 * c, x0 + 5 * c]))
    np.testing.assert_allclose(mid, (grid[3, 5] + grid[4, 5]) / 2, atol=1e-5)
    out = sut.run("true_distance", jax.random.key(0), 2)
    assert out["pos"].shape == (2, 6, 2)
