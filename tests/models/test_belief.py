"""Belief-state dynamics (P0): filtering, open-loop imagination, training, checkpoints, evaluation."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from third_brain.configs import DataConfig, LossConfig, ModelConfig, OptimConfig, TrainConfig
from third_brain.data import OUPolicy, rollout_batch
from third_brain.env import make_params
from third_brain.models import BeliefMLP
from third_brain.models.predictors import belief_multistep, belief_multistep_loss, filter_beliefs
from third_brain.probes import evaluate
from third_brain.train import WorldModel, load_checkpoint, make_optimizer, make_train_step, save_checkpoint

DYN = BeliefMLP(latent_dim=6, action_dim=2, belief_dim=5, hidden=16, rngs=nnx.Rngs(0))
Z = jax.random.normal(jax.random.key(0), (3, 9, 6))
A = jax.random.uniform(jax.random.key(1), (3, 8, 2), minval=-1, maxval=1)


def test_filter_matches_manual_loop():
    b = filter_beliefs(DYN, Z, A)
    assert b.shape == (3, 9, 5)
    manual = DYN.init((3,))
    for t in range(9):
        a_prev = jnp.zeros((3, 2)) if t == 0 else A[:, t - 1]
        manual = DYN.update(manual, Z[:, t], a_prev)
        np.testing.assert_allclose(b[:, t], manual, rtol=1e-5, atol=1e-6)


def test_open_loop_feeds_predictions_back():
    b = filter_beliefs(DYN, Z, A)
    preds, targets = belief_multistep(DYN, Z, b, A, 3)
    assert preds.shape == targets.shape == (3, 6, 3, 6)
    t = 2
    zc, bc = Z[:, t], b[:, t]
    for k in range(3):
        zc = DYN.predict(bc, zc, A[:, t + k])
        np.testing.assert_allclose(preds[:, t, k], zc, rtol=1e-5, atol=1e-6)
        np.testing.assert_array_equal(targets[:, t, k], Z[:, t + k + 1])
        bc = DYN.update(bc, zc, A[:, t + k])  # imagined, not observed


def test_future_observations_cannot_leak_into_rollouts():
    """Changing z after the start must not change open-loop predictions from that start."""
    b = filter_beliefs(DYN, Z, A)
    p1, _ = belief_multistep(DYN, Z, b, A, 3)
    Z2 = Z.at[:, 4:].add(10.0)
    b2 = filter_beliefs(DYN, Z2, A)
    p2, _ = belief_multistep(DYN, Z2, b2, A, 3)
    np.testing.assert_allclose(p1[:, :2], p2[:, :2], rtol=1e-5)  # starts t = 0, 1 only see z_0..z_1 (+ predictions)


def test_loss_has_gradients():
    loss, per_k = belief_multistep_loss(DYN, Z, A, 2)
    g = nnx.grad(lambda d: belief_multistep_loss(d, Z, A, 2)[0])(DYN)
    assert per_k.shape == (2,) and np.isfinite(float(loss))
    assert all(float(jnp.abs(x).sum()) > 0 for x in jax.tree.leaves(nnx.state(g, nnx.Param)))


CFG = TrainConfig(model=ModelConfig(latent_dim=8, channels=(4, 4, 8, 8), pred_hidden=16, dynamics="mlp", belief_dim=8),
                  loss=LossConfig(num_slices=8, pred_horizon=3),
                  data=DataConfig(batch_episodes=2, seq_len=5, n_dots=2, dot_motion="billiard"),
                  optim=OptimConfig(steps=10, warmup_steps=1, lr=1e-3))


def test_train_step_and_checkpoint(tmp_path):
    model = WorldModel(CFG, rngs=nnx.Rngs(0))
    p = make_params(1, n_dots=2, dot_motion="billiard")
    step = make_train_step(CFG, p, OUPolicy())
    opt = make_optimizer(model, CFG)
    losses = [float(step(model, opt, jax.random.key(i))["loss"]) for i in range(10)]
    assert all(np.isfinite(losses))
    save_checkpoint(model, tmp_path / "ck")
    restored = load_checkpoint(CFG, tmp_path / "ck")
    z8 = jax.random.normal(jax.random.key(5), (3, 9, 8))
    np.testing.assert_array_equal(filter_beliefs(model.dynamics, z8, A), filter_beliefs(restored.dynamics, z8, A))


def test_evaluate_with_beliefs():
    model = WorldModel(CFG, rngs=nnx.Rngs(0))
    p = make_params(1, n_dots=2, dot_motion="billiard")
    obs, actions, gt = rollout_batch(jax.random.key(3), p, OUPolicy(), 20, 8)
    ev = evaluate(model.encoder, None, np.asarray(obs), np.asarray(actions), gt, jax.random.key(4), p,
                  dynamics=model.dynamics)
    for k in ("b_agent_pos_r2", "b_dots_vel_r2", "b_dots_vel_knn_r2", "pred_mse", "copy_mse"):
        assert np.isfinite(ev[k]), k
    assert len(ev["rollout_mse"]) == 16


def test_memoryless_configs_unchanged():
    cfg = dataclasses.replace(CFG, model=dataclasses.replace(CFG.model, dynamics="none"))
    m = WorldModel(cfg, rngs=nnx.Rngs(0))
    assert hasattr(m, "predictor") and not hasattr(m, "dynamics")
