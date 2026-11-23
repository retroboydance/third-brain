"""Train encoder + one-step predictor with (1 − λ)·L_pred + λ·SIGReg (M2).

    uv run python -m third_brain.train                       # defaults: stage 1, 3000 steps
    uv run python -m third_brain.train --optim.steps 500 --name quick
    uv run python -m third_brain.train --help

Data is generated on the fly inside the jitted step (fresh episodes every
step; ground truth is generated but discarded, it never reaches the loss).
Evaluation (probes, Gaussianity) uses a fixed held-out set.

Writes experiments/YYYY-MM-DD-<name>/ (never overwrites): config.json,
metrics.jsonl, checkpoint/ (Orbax, nnx.state of the model), plots, README.md.
"""

from __future__ import annotations

import dataclasses
import datetime
import json
import pathlib
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax
import orbax.checkpoint as ocp
import tyro
from flax import nnx

from third_brain.configs import TrainConfig
from third_brain.data import default_policy, load_or_make_eval_set, rollout_batch
from third_brain.env import make_params
from third_brain.losses import SIGRegConfig, multistep_loss, sigreg, total_loss
from third_brain.models import BeliefMLP, Encoder, MLPPredictor, encode_uint8
from third_brain.models.predictors import BeliefInvariant, BeliefLRU, BeliefSelective, belief_multistep_loss
from third_brain.probes import evaluate


class WorldModel(nnx.Module):
    """Encoder f_θ plus either a memoryless predictor (dynamics="none", attribute `predictor`) or a
    belief-state model (dynamics="mlp", attribute `dynamics`), trained jointly."""

    def __init__(self, cfg: TrainConfig, *, rngs: nnx.Rngs):
        m = cfg.model
        self.encoder = Encoder(m.latent_dim, m.channels, rngs=rngs)
        if m.dynamics == "none":
            self.predictor = MLPPredictor(m.latent_dim, 2, m.pred_hidden, m.pred_depth, m.pred_residual, rngs=rngs)
        elif m.dynamics == "mlp":
            self.dynamics = BeliefMLP(m.latent_dim, 2, m.belief_dim, m.pred_hidden, m.pred_depth, rngs=rngs)
        elif m.dynamics == "lru":
            self.dynamics = BeliefLRU(m.latent_dim, 2, m.belief_dim, m.pred_hidden, m.pred_depth, rngs=rngs)
        elif m.dynamics == "selective":
            self.dynamics = BeliefSelective(m.latent_dim, 2, m.belief_dim, m.pred_hidden, m.pred_depth, rngs=rngs)
        elif m.dynamics in ("invariant", "invariant_sel"):
            self.dynamics = BeliefInvariant(m.latent_dim, 2, m.pred_hidden, m.pred_depth,
                                            selective=m.dynamics == "invariant_sel", input_mode=m.p3_input, rngs=rngs)
        else:
            raise ValueError(f"unknown dynamics {m.dynamics!r}")


def env_params(cfg: TrainConfig):
    """The environment a run was trained on."""
    d = cfg.data
    layout = {"door_center": d.door_center, "door_width": d.door_width, "layout": d.layout,
              **({"maze_cells": d.maze_cells, "maze_layouts": d.maze_layouts, "maze_seed": d.maze_seed,
                  "maze_extra": d.maze_extra} if d.layout == "procedural" else {})} if d.stage == 2 else {}
    return make_params(d.stage, n_dots=d.n_dots, dot_motion=d.dot_motion, dot_cue=d.dot_cue, dot_speed=d.dot_speed,
                       dot_collide=d.dot_collide, dot_apart=d.dot_apart, **layout)


def make_optimizer(model: WorldModel, cfg: TrainConfig) -> nnx.Optimizer:
    o = cfg.optim
    warmup = min(o.warmup_steps, max(o.steps // 10, 1))  # short runs: warm up for 10% of the run
    schedule = optax.warmup_cosine_decay_schedule(0.0, o.lr, warmup, o.steps, end_value=o.lr / 1000)
    tx = optax.chain(optax.clip_by_global_norm(o.grad_clip), optax.adamw(schedule, weight_decay=o.weight_decay))
    return nnx.Optimizer(model, tx, wrt=nnx.Param)  # Flax 0.12: `wrt` is required


def make_train_step(cfg: TrainConfig, env_params, policy):
    """Returns step(model, optimizer, key) -> metrics. Config, env params and policy are
    closed over (static), so the step compiles once."""
    sig_cfg = SIGRegConfig(num_slices=cfg.loss.num_slices)
    B, T, D, K = cfg.data.batch_episodes, cfg.data.seq_len, cfg.model.latent_dim, cfg.loss.pred_horizon
    if not 1 <= K <= T:
        raise ValueError(f"loss.pred_horizon must be in [1, data.seq_len = {T}], got {K}")

    @nnx.jit
    def step(model: WorldModel, optimizer: nnx.Optimizer, key: jax.Array):
        k_data, k_sig = jax.random.split(key)
        obs, actions, _gt = rollout_batch(k_data, env_params, policy, T, B)  # gt discarded: SSL
        # obs (B, T+1, 64, 64, 3) uint8, actions (B, T, 2)

        def loss_fn(model):
            z = encode_uint8(model.encoder, obs)  # (B, T+1, D)
            if cfg.model.dynamics == "none":  # static
                l_pred, per_k = multistep_loss(model.predictor, z, actions, K, cfg.loss.stop_grad_target)
            else:
                l_pred, per_k = belief_multistep_loss(model.dynamics, z, actions, K, cfg.loss.stop_grad_target)
            if cfg.loss.sigreg_on in ("episode_centred", "centred_and_means"):  # static
                zs = z - jnp.mean(z, axis=1, keepdims=True)  # (B, T+1, D): within-episode variation only
            elif cfg.loss.sigreg_on == "frames":
                zs = z
            else:
                raise ValueError(f"unknown loss.sigreg_on {cfg.loss.sigreg_on!r}")
            l_sig = sigreg(k_sig, zs.reshape(-1, D), sig_cfg)
            if cfg.loss.sigreg_on == "centred_and_means":  # also spread the episode means: keeps the layout
                l_sig = l_sig + cfg.loss.means_weight * sigreg(jax.random.fold_in(k_sig, 1), jnp.mean(z, axis=1), sig_cfg)
            return total_loss(l_pred, l_sig, cfg.loss.lam), (l_pred, per_k, l_sig, z)

        (loss, (l_pred, per_k, l_sig, z)), grads = nnx.value_and_grad(loss_fn, has_aux=True)(model)
        optimizer.update(model, grads)
        return {
            "loss": loss,
            "pred": l_pred,
            "pred_k1": per_k[0],
            "pred_kK": per_k[-1],
            "sigreg": l_sig,
            "z_norm": jnp.mean(jnp.linalg.norm(z, axis=-1)) / jnp.sqrt(D),
            "grad_norm": optax.tree.norm(grads),
        }

    return step


def new_run_dir(cfg: TrainConfig) -> pathlib.Path:
    base = f"{datetime.date.today():%Y-%m-%d}-{cfg.name}"
    out, n = cfg.out_root / base, 2
    while out.exists():
        out, n = cfg.out_root / f"{base}-{n}", n + 1
    out.mkdir(parents=True)
    return out


def to_jsonable(x):
    if isinstance(x, pathlib.Path):
        return str(x)
    if isinstance(x, dict):
        return {k: to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_jsonable(v) for v in x]
    return x


def load_config(run_dir: pathlib.Path) -> TrainConfig:
    """Rebuild the TrainConfig a run was made with, from its config.json."""
    from third_brain.configs import DataConfig, LossConfig, ModelConfig, OptimConfig

    d = json.loads((pathlib.Path(run_dir) / "config.json").read_text())
    d["model"]["channels"] = tuple(d["model"]["channels"])
    return TrainConfig(
        **{k: v for k, v in d.items() if k not in ("model", "loss", "data", "optim", "out_root")},
        model=ModelConfig(**d["model"]), loss=LossConfig(**d["loss"]), data=DataConfig(**d["data"]),
        optim=OptimConfig(**d["optim"]), out_root=pathlib.Path(d["out_root"]),
    )


def save_checkpoint(model: WorldModel, path: pathlib.Path) -> None:
    ckpt = ocp.StandardCheckpointer()
    ckpt.save(path.resolve(), nnx.state(model))  # Orbax needs an absolute path
    ckpt.wait_until_finished()


def load_checkpoint(cfg: TrainConfig, path: pathlib.Path) -> WorldModel:
    model = WorldModel(cfg, rngs=nnx.Rngs(0))
    graphdef, abstract = nnx.split(model)
    restored = ocp.StandardCheckpointer().restore(path.resolve(), abstract)
    nnx.update(model, restored)
    return model


def m2_verdict(ev: dict) -> dict:
    """M2 'done when' (research-plan.md), made concrete. Gaussianity here means projection
    tests + isotropic covariance: stage-1 data has 2 degrees of freedom, so z lies on a
    2-D surface and can't be N(0, I_64) in the full sense (README of the run explains)."""
    null = ev["sigreg_null"]
    checks = {
        "position linearly decodable (R² > 0.9, x and y)": min(ev["pos_r2_x"], ev["pos_r2_y"]) > 0.9,
        "SIGReg < 2 × Gaussian null": ev["sigreg"] < 2 * null,
        "axis-aligned EP < 2 × null": ev["axis_ep"] < 2 * null,
        "covariance eigenvalues in [0.5, 2]": 0.5 <= ev["eig_min"] and ev["eig_max"] <= 2.0,
        "predictor beats copying the last latent": ev["pred_mse"] < ev["copy_mse"],
    }
    return checks


def main(cfg: TrainConfig) -> pathlib.Path:
    out = new_run_dir(cfg)
    (out / "config.json").write_text(json.dumps(to_jsonable(dataclasses.asdict(cfg)), indent=2))
    envp = env_params(cfg)
    policy = default_policy(envp)  # the eval set always uses the default policy, so runs stay comparable
    eval_obs, eval_actions, eval_gt = load_or_make_eval_set(envp, policy, cfg.data.eval_seed,
                                                            cfg.data.eval_episodes)
    policy = dataclasses.replace(policy, reflect_prob=cfg.data.reflect_prob)  # training data
    print(f"devices: {jax.devices()}  ->  {out}")

    key = jax.random.key(cfg.seed)
    key, k_init = jax.random.split(key)
    model = WorldModel(cfg, rngs=nnx.Rngs(k_init))
    optimizer = make_optimizer(model, cfg)
    step = make_train_step(cfg, envp, policy)
    log = (out / "metrics.jsonl").open("w")

    def run_eval(i):
        ev = evaluate(model.encoder, getattr(model, "predictor", None), eval_obs, eval_actions, eval_gt,
                      jax.random.fold_in(key, 10**6 + i), envp, dynamics=getattr(model, "dynamics", None))
        log.write(json.dumps({"step": i, "split": "eval", **ev}) + "\n")
        log.flush()
        print(f"  eval @ {i}: pos R² ({ev['pos_r2_x']:.3f}, {ev['pos_r2_y']:.3f})  vel R² single {ev['vel_r2_single']:.2f} "
              f"pair {ev['vel_r2_pair']:.2f}  SIGReg {ev['sigreg']:.2f} (null {ev['sigreg_null']:.2f})  "
              f"axis EP {ev['axis_ep']:.2f}  eig [{ev['eig_min']:.2f}, {ev['eig_max']:.2f}]  "
              f"pred/copy mse {ev['pred_mse']:.4f}/{ev['copy_mse']:.4f}  kNN R² {ev['knn_r2']:.3f}  "
              f"geometry: rank corr {ev['geo_rank_corr']:.2f}, range90 {ev['geo_range90']:.2f}")
        return ev

    run_eval(0)
    t0 = time.perf_counter()
    acc = []
    for i in range(1, cfg.optim.steps + 1):
        m = step(model, optimizer, jax.random.fold_in(key, i))
        acc.append(m)
        if i % cfg.log_every == 0:
            mean = {k: float(np.mean([float(x[k]) for x in acc])) for k in acc[0]}
            acc = []
            rate = i / (time.perf_counter() - t0)
            log.write(json.dumps({"step": i, "split": "train", **mean, "steps_per_s": rate}) + "\n")
            print(f"step {i:5d}  loss {mean['loss']:.4f}  pred {mean['pred']:.4f}  sigreg {mean['sigreg']:.3f}  "
                  f"‖z‖/√D {mean['z_norm']:.3f}  ({rate:.1f} steps/s)")
        if i % cfg.eval_every == 0 and i != cfg.optim.steps:
            run_eval(i)
    ev = run_eval(cfg.optim.steps)
    log.close()
    save_checkpoint(model, out / "checkpoint")

    checks = m2_verdict(ev)
    passed = all(checks.values())
    rows = "\n".join(f"| {k} | {'✅' if v else '❌'} |" for k, v in checks.items())
    (out / "README.md").write_text(
        f"# {cfg.name}\n\n"
        "**Hypothesis (M2):** an encoder trained only with one-step latent prediction + SIGReg on stage-1 "
        "frames learns latents from which the agent's position is linearly decodable (R² > 0.9), with "
        "Gaussian-looking 1-D projections and isotropic covariance.\n\n"
        f"| check | result |\n|---|---|\n{rows}\n\n"
        f"Position R² = ({ev['pos_r2_x']:.3f}, {ev['pos_r2_y']:.3f}); velocity R² from one frame "
        f"{ev['vel_r2_single']:.2f}, from two frames {ev['vel_r2_pair']:.2f}. SIGReg {ev['sigreg']:.2f} "
        f"(Gaussian null {ev['sigreg_null']:.2f}), axis EP {ev['axis_ep']:.2f}, covariance eigenvalues "
        f"[{ev['eig_min']:.2f}, {ev['eig_max']:.2f}], ‖z‖/√D = {ev['norm_mean']:.3f} ± {ev['norm_std']:.3f}. "
        f"5-NN position R² {ev['knn_r2']:.3f}. Geometry: rank correlation of latent vs physical distance "
        f"{ev['geo_rank_corr']:.2f}, latent distance reaches 90% of its plateau at {ev['geo_range90']:.2f} "
        "(a linear encoder: ≈ 0.63; a hash-like one: ≈ 0.08).\n\n"
        "Note: stage-1 frames have 2 degrees of freedom, so z lies on a 2-D surface in ℝ^D. 'Gaussian' can only "
        "mean that 1-D projections and the covariance look like N(0, I), not the full distribution.\n\n"
        f"**Conclusion:** {'M2 criteria met.' if passed else 'M2 criteria NOT all met; see table.'}\n"
        f"Plots: `uv run python scripts/viz/inspect_encoder.py {out}`\n")
    print("\n".join(f"  [{'ok' if v else 'FAIL'}] {k}" for k, v in checks.items()))
    return out


if __name__ == "__main__":
    main(tyro.cli(TrainConfig))
