"""Training-loop tests on a tiny config: a step runs and learns, checkpoints round-trip,
evaluation returns every metric."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from third_brain.configs import DataConfig, LossConfig, ModelConfig, OptimConfig, TrainConfig
from third_brain.data import OUPolicy, rollout_batch
from third_brain.env import make_params
from third_brain.probes import evaluate
from third_brain.train import WorldModel, load_checkpoint, make_optimizer, make_train_step, save_checkpoint

CFG = TrainConfig(
    model=ModelConfig(latent_dim=16, channels=(8, 8, 16, 16), pred_hidden=32),
    loss=LossConfig(num_slices=16),
    data=DataConfig(batch_episodes=2, seq_len=4),
    optim=OptimConfig(steps=20, warmup_steps=2, lr=1e-3),
)
P = make_params(1)
POLICY = OUPolicy(r_agent=P.r_agent)


def test_train_step_runs_and_reduces_loss():
    model = WorldModel(CFG, rngs=nnx.Rngs(0))
    opt = make_optimizer(model, CFG)
    step = make_train_step(CFG, P, POLICY)
    before = jax.tree.map(lambda x: x.copy(), nnx.state(model, nnx.Param))
    losses = [float(step(model, opt, jax.random.key(i))["loss"]) for i in range(20)]
    assert all(np.isfinite(losses))
    assert np.mean(losses[-5:]) < np.mean(losses[:5])
    after = nnx.state(model, nnx.Param)
    changed = jax.tree.map(lambda a, b: bool(jnp.any(a != b)), before, after)
    assert all(jax.tree.leaves(changed))


def test_train_step_deterministic():
    def run():
        model = WorldModel(CFG, rngs=nnx.Rngs(0))
        opt = make_optimizer(model, CFG)
        step = make_train_step(CFG, P, POLICY)
        return [float(step(model, opt, jax.random.key(i))["loss"]) for i in range(3)]
    assert run() == run()


def test_checkpoint_round_trip(tmp_path):
    model = WorldModel(CFG, rngs=nnx.Rngs(3))
    save_checkpoint(model, tmp_path / "ckpt")
    restored = load_checkpoint(CFG, tmp_path / "ckpt")
    x = jax.random.uniform(jax.random.key(0), (2, 64, 64, 3))
    np.testing.assert_array_equal(model.encoder(x), restored.encoder(x))


def test_evaluate_returns_all_metrics():
    model = WorldModel(CFG, rngs=nnx.Rngs(0))
    obs, actions, gt = rollout_batch(jax.random.key(0), P, POLICY, 10, 8)
    ev = evaluate(model.encoder, model.predictor, np.asarray(obs), np.asarray(actions), gt, jax.random.key(1))
    assert len(ev["rollout_mse"]) == 0  # eval episodes of length 10 < 16
    for k in ("pos_r2_x", "pos_r2_y", "vel_r2_single", "vel_r2_pair", "pred_mse", "copy_mse", "sigreg",
              "axis_ep", "norm_mean", "eig_min", "eig_max"):
        assert np.isfinite(ev[k]), k


def test_config_is_hashable_and_tyro_friendly():
    hash(CFG)
    assert dataclasses.replace(CFG, seed=1).seed == 1


def test_multistep_k1_equals_one_step_loss():
    from third_brain.losses import multistep_loss, prediction_loss
    from third_brain.models import MLPPredictor

    pred = MLPPredictor(latent_dim=8, action_dim=2, hidden=16, rngs=nnx.Rngs(0))
    z = jax.random.normal(jax.random.key(0), (3, 11, 8))
    a = jax.random.uniform(jax.random.key(1), (3, 10, 2), minval=-1, maxval=1)
    one = prediction_loss(pred(z[:, :-1], a), z[:, 1:])
    k1, per_k = multistep_loss(pred, z, a, 1)
    np.testing.assert_allclose(k1, one, rtol=1e-6)
    assert per_k.shape == (1,)


def test_multistep_predictions_are_open_loop():
    """Step k must feed the predictor its own previous output, with the right actions and targets."""
    from third_brain.losses import multistep_predictions
    from third_brain.models import MLPPredictor

    pred = MLPPredictor(latent_dim=4, action_dim=2, hidden=8, rngs=nnx.Rngs(2))
    z = jax.random.normal(jax.random.key(3), (2, 9, 4))
    a = jax.random.uniform(jax.random.key(4), (2, 8, 2), minval=-1, maxval=1)
    preds, targets = multistep_predictions(pred, z, a, 3)
    assert preds.shape == targets.shape == (2, 6, 3, 4)
    t = 2
    manual = z[:, t]
    for k in range(3):
        manual = pred(manual, a[:, t + k])
        np.testing.assert_allclose(preds[:, t, k], manual, rtol=1e-5, atol=1e-6)
        np.testing.assert_array_equal(targets[:, t, k], z[:, t + k + 1])


def test_train_step_with_k_steps():
    cfg = dataclasses.replace(CFG, loss=dataclasses.replace(CFG.loss, pred_horizon=3))
    model = WorldModel(cfg, rngs=nnx.Rngs(0))
    step = make_train_step(cfg, P, POLICY)
    m = step(model, make_optimizer(model, cfg), jax.random.key(0))
    assert np.isfinite(float(m["loss"])) and float(m["pred_kK"]) >= 0
