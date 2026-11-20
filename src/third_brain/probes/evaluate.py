"""Evaluate a trained encoder (+ one-step predictor) on the held-out eval set.

Everything here uses ground truth, so it is evaluation only.

Probes (fit on the first half of the eval episodes, scored on the second half):
  pos_r2        agent (x, y) from z_t                       M2 target: > 0.9
  vel_r2_single agent velocity from z_t alone               should be ≈ 0: one frame has no velocity
  vel_r2_pair   agent velocity from [z_{t−1}, z_t]          should be high: two frames do

Prediction:
  pred_mse      mean ‖ẑ_{t+1} − z_{t+1}‖² / D
  copy_mse      mean ‖z_t − z_{t+1}‖² / D  (baseline "nothing moves"; the predictor should beat it)

Gaussianity of z (theory-notes §0–§1):
  sigreg        SIGReg on 2048 random eval latents; Gaussian null mean ≈ 1.05
  axis_ep       Epps–Pulley per latent coordinate (catches what SIGReg can't, §0)
  norm_mean, norm_std   of ‖z‖/√D; N(0, I) gives 1 and ≈ 1/√(2D) = 0.088 at D = 64
  eig_min, eig_max      covariance eigenvalues; N(0, I) gives ≈ 1 ± sampling noise
  mean_norm     ‖mean z‖ (should be ≈ 0)
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from third_brain.losses import epps_pulley, null_mean, sigreg
from third_brain.models import encode_uint8
from third_brain.probes.linear import probe_r2


@nnx.jit
def _encode(encoder, obs):
    return encode_uint8(encoder, obs)


@nnx.jit
def _predict(predictor, z, a):
    return predictor(z, a)


def encode_all(encoder, obs: np.ndarray, chunk: int = 512) -> np.ndarray:
    """obs (E, T+1, 64, 64, 3) uint8 -> z (E, T+1, D) as numpy, in chunks of frames."""
    E, T1 = obs.shape[:2]
    flat = obs.reshape(E * T1, *obs.shape[2:])
    out = []
    for i in range(0, len(flat), chunk):
        block = flat[i : i + chunk]
        pad = chunk - len(block)  # keep one compiled shape
        if pad:
            block = np.concatenate([block, np.zeros((pad, *block.shape[1:]), block.dtype)])
        out.append(np.asarray(_encode(encoder, jnp.asarray(block)))[: chunk - pad])
    return np.concatenate(out).reshape(E, T1, -1)


def gaussianity(z: np.ndarray, key: jax.Array, n: int = 2048) -> dict[str, float]:
    z = z.reshape(-1, z.shape[-1])
    k_sub, k_dir = jax.random.split(key)
    idx = np.asarray(jax.random.choice(k_sub, len(z), (min(n, len(z)),), replace=False))
    zs = jnp.asarray(z[idx], jnp.float32)
    d = z.shape[1]
    r = np.linalg.norm(z, axis=1) / np.sqrt(d)
    eig = np.linalg.eigvalsh(np.cov(z, rowvar=False))
    return {
        "sigreg": float(sigreg(k_dir, zs)),
        "sigreg_null": null_mean(),
        "axis_ep": float(epps_pulley(zs).mean()),
        "norm_mean": float(r.mean()),
        "norm_std": float(r.std()),
        "eig_min": float(eig.min()),
        "eig_max": float(eig.max()),
        "mean_norm": float(np.linalg.norm(z.mean(0))),
    }


def evaluate(encoder, predictor, obs: np.ndarray, actions: np.ndarray, gt: Any, key: jax.Array) -> dict[str, Any]:
    z = encode_all(encoder, obs)  # (E, T+1, D)
    E = z.shape[0]
    tr, te = slice(0, E // 2), slice(E // 2, E)
    D = z.shape[-1]
    pos = np.asarray(gt.agent_pos)  # (E, T+1, 2)
    vel = np.asarray(gt.agent_vel)  # (E, T+1, 2); vel[t] = displacement t−1 → t, over dt

    flat = lambda x: x.reshape(-1, x.shape[-1])  # noqa: E731
    pos_r2 = probe_r2(flat(z[tr]), flat(pos[tr]), flat(z[te]), flat(pos[te]))
    vel_single = probe_r2(flat(z[tr, 1:]), flat(vel[tr, 1:]), flat(z[te, 1:]), flat(vel[te, 1:]))
    pair = np.concatenate([z[:, :-1], z[:, 1:]], axis=-1)  # (E, T, 2D): [z_{t−1}, z_t] for t = 1..T
    vel_pair = probe_r2(flat(pair[tr]), flat(vel[tr, 1:]), flat(pair[te]), flat(vel[te, 1:]))

    z_pred = np.asarray(_predict(predictor, jnp.asarray(z[:, :-1]), jnp.asarray(actions)))  # (E, T, D)
    out = {
        "pos_r2_x": float(pos_r2[0]),
        "pos_r2_y": float(pos_r2[1]),
        "vel_r2_single": float(vel_single.mean()),
        "vel_r2_pair": float(vel_pair.mean()),
        "pred_mse": float(np.mean((z_pred - z[:, 1:]) ** 2)),
        "copy_mse": float(np.mean((z[:, :-1] - z[:, 1:]) ** 2)),
        "latent_dim": D,
    }
    out.update(gaussianity(z, key))
    return out
