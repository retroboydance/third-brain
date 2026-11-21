"""Evaluate a trained encoder (+ one-step predictor) on the held-out eval set.

Everything here uses ground truth, so it is evaluation only.

Probes (fit on the first half of the eval episodes, scored on the second half):
  pos_r2        agent (x, y) from z_t                       M2 target: > 0.9
  vel_r2_single agent velocity from z_t alone               should be ≈ 0: one frame has no velocity
  vel_r2_pair   agent velocity from [z_{t−1}, z_t]          should be high: two frames do
  dots_r2, dots_knn_r2   free dots' positions (if any) from z_t, linear / 5-NN: is the nuisance encoded?
  dots_vel_r2, dots_vel_knn_r2   and their velocities (billiards with a cue: visible in one frame)
  knn_r2        agent (x, y) from z_t by 5-nearest-neighbours: is the information there at all,
                linearly or not? (3000 train / 2000 test frames)

Prediction:
  pred_mse      mean ‖ẑ_{t+1} − z_{t+1}‖² / D
  copy_mse      mean ‖z_t − z_{t+1}‖² / D  (baseline "nothing moves"; the predictor should beat it)
  rollout_mse   list, k = 1..16: open-loop k-step error mean ‖ẑ_{t+k} − z_{t+k}‖² / D
  rollout_copy  list, k = 1..16: copy baseline mean ‖z_t − z_{t+k}‖² / D

Gaussianity of z (theory-notes §0–§1):
  sigreg        SIGReg on 2048 random eval latents; Gaussian null mean ≈ 1.05
  axis_ep       Epps–Pulley per latent coordinate (catches what SIGReg can't, §0)
  norm_mean, norm_std   of ‖z‖/√D; N(0, I) gives 1 and ≈ 1/√(2D) = 0.088 at D = 64
  eig_min, eig_max      covariance eigenvalues; N(0, I) gives ≈ 1 ± sampling noise
  mean_norm     ‖mean z‖ (should be ≈ 0)

Geometry (probes/geometry.py; needs env params):
  geo_rank_corr, geo_range90, geo_curve_*   does latent distance track physical distance?
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from third_brain.losses import epps_pulley, multistep_predictions, null_mean, sigreg
from third_brain.models import encode_uint8
from third_brain.models.predictors import belief_multistep, filter_beliefs
from third_brain.probes.geometry import latent_geometry
from third_brain.probes.linear import probe_r2, r2_score


@nnx.jit
def _encode(encoder, obs):
    return encode_uint8(encoder, obs)


@nnx.jit
def _predict(predictor, z, a):
    return predictor(z, a)


ROLLOUT_K = 16


@nnx.jit
def _rollout(predictor, z, a):
    return multistep_predictions(predictor, z, a, ROLLOUT_K)


@nnx.jit
def _filter(dynamics, z, a):
    return filter_beliefs(dynamics, z, a)


@nnx.jit
def _belief_one_step(dynamics, b, z, a):
    return dynamics.predict(b, z, a)


@nnx.jit
def _belief_rollout(dynamics, z, b, a):
    return belief_multistep(dynamics, z, b, a, ROLLOUT_K)


DRIFT_K = 64  # imagination length for the drift metrics (H1)
DRIFT_AT = (1, 2, 4, 8, 16, 32, 64)
DRIFT_WARMUP = 4  # frames filtered before imagining (so the belief has seen motion)


def _imagine(module, kind: str, z0, s0, actions):
    """Open-loop imagination with lax.scan over steps. z0 (N, D), s0 (N, S) or None, actions (N, K, A)
    -> imagined latents (N, K, D). kind: 'predictor' (memoryless) or 'belief'."""
    graphdef, state = nnx.split(module)

    def body(carry, a):
        m = nnx.merge(graphdef, state)
        if kind == "predictor":
            z = m(carry, a)
            return z, z
        z, s = carry
        z_new = m.predict(s, z, a)
        s_new = m.update(s, z_new, a)
        b = s_new[..., : m.belief_dim]
        return (z_new, s_new), (z_new, jnp.linalg.norm(b, axis=-1) / jnp.sqrt(m.belief_dim))

    if kind == "predictor":
        _, zs = jax.lax.scan(body, z0, jnp.swapaxes(actions, 0, 1))
        return jnp.swapaxes(zs, 0, 1), None
    _, (zs, bn) = jax.lax.scan(body, (z0, s0), jnp.swapaxes(actions, 0, 1))
    return jnp.swapaxes(zs, 0, 1), jnp.swapaxes(bn, 0, 1)  # (N, K, D), (N, K) imagined ‖b‖/√Db


_imagine_jit = nnx.jit(_imagine, static_argnames="kind")


def imagination_drift(z: np.ndarray, actions: np.ndarray, key: jax.Array, predictor=None, dynamics=None,
                      s: np.ndarray | None = None) -> dict:
    """H1's measurement: do imagined latents stay N(0, I)-like as the rollout gets longer?

    From every start t = DRIFT_WARMUP .. T − DRIFT_K of every eval episode, imagine DRIFT_K steps
    open-loop. At each k in DRIFT_AT, over all starts: SIGReg and mean ‖ẑ‖/√D of the imagined
    latents, and open-loop error vs the copy baseline. drift_sigreg_real is SIGReg of real latents
    with the same sample size, for reference."""
    E, T1, D = z.shape
    T = T1 - 1
    starts = np.arange(DRIFT_WARMUP, T - DRIFT_K + 1)
    if len(starts) == 0:
        return {}
    module, kind = (predictor, "predictor") if dynamics is None else (dynamics, "belief")
    zs, real, copy, bns = [], [], [], []
    for t in starts[:: max(len(starts) // 8, 1)]:  # ≤ ~8 starts per episode keeps it cheap
        a = jnp.asarray(actions[:, t : t + DRIFT_K])
        z0 = jnp.asarray(z[:, t])
        s0 = None if dynamics is None else jnp.asarray(s[:, t])
        zz, bn = _imagine_jit(module, kind, z0, s0, a)
        zs.append(np.asarray(zz))  # (E, K, D)
        if bn is not None:
            bns.append(np.asarray(bn))
        real.append(z[:, t + 1 : t + 1 + DRIFT_K])
        copy.append(np.broadcast_to(z[:, t : t + 1], (E, DRIFT_K, D)))
    zs, real, copy = (np.concatenate(x) for x in (zs, real, copy))  # (N, K, D)
    n = min(2048, len(zs))
    keys = jax.random.split(key, len(DRIFT_AT) + 1)
    pick = np.asarray(jax.random.choice(keys[-1], len(zs), (n,), replace=False))
    out = {"drift_k": list(DRIFT_AT), "drift_sigreg": [], "drift_norm": [], "drift_mse": [], "drift_copy": []}
    for k, kk in zip(DRIFT_AT, keys):
        x = zs[pick, k - 1]
        out["drift_sigreg"].append(float(sigreg(kk, jnp.asarray(x, jnp.float32))))
        out["drift_norm"].append(float(np.mean(np.linalg.norm(x, axis=1)) / np.sqrt(D)))
        out["drift_mse"].append(float(np.mean((zs[:, k - 1] - real[:, k - 1]) ** 2)))
        out["drift_copy"].append(float(np.mean((copy[:, k - 1] - real[:, k - 1]) ** 2)))
    out["drift_sigreg_real"] = float(sigreg(keys[0], jnp.asarray(real[pick, 0], jnp.float32)))
    if bns:  # imagined belief norm: P3 keeps b N(0, I)-like only if its inputs (here ẑ) are
        bn = np.concatenate(bns)
        out["drift_bnorm"] = [float(bn[:, k - 1].mean()) for k in DRIFT_AT]
        out["drift_bnorm_filtered"] = float(np.linalg.norm(s[:, DRIFT_WARMUP:, : dynamics.belief_dim], axis=-1).mean()
                                            / np.sqrt(dynamics.belief_dim))
    return out


def filter_all(dynamics, z: np.ndarray, actions: np.ndarray, chunk: int = 16) -> np.ndarray:
    """Filtered beliefs for every eval episode: (E, T+1, Db)."""
    return np.concatenate([np.asarray(_filter(dynamics, jnp.asarray(z[i : i + chunk]), jnp.asarray(actions[i : i + chunk])))
                           for i in range(0, len(z), chunk)])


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


def rollout_errors(predictor, z: np.ndarray, actions: np.ndarray, dynamics=None, b=None) -> dict[str, list[float]]:
    """Open-loop error vs horizon on the eval set, from every start (in chunks of episodes).
    With a belief model, each rollout starts from the filtered belief b_t."""
    T = actions.shape[1]
    if T < ROLLOUT_K:
        return {"rollout_mse": [], "rollout_copy": []}
    sq_pred, sq_copy, n = np.zeros(ROLLOUT_K), np.zeros(ROLLOUT_K), 0
    for i in range(0, len(z), 16):
        zz, aa = jnp.asarray(z[i : i + 16]), jnp.asarray(actions[i : i + 16])
        if dynamics is None:
            preds, targets = _rollout(predictor, zz, aa)  # (b, S, K, D)
        else:
            preds, targets = _belief_rollout(dynamics, zz, jnp.asarray(b[i : i + 16]), aa)
        starts = np.asarray(zz[:, : preds.shape[1]])[:, :, None]  # (b, S, 1, D)
        sq_pred += np.asarray(jnp.mean((preds - targets) ** 2, axis=(0, 1, 3))) * len(zz)
        sq_copy += np.mean((starts - np.asarray(targets)) ** 2, axis=(0, 1, 3)) * len(zz)
        n += len(zz)
    return {"rollout_mse": (sq_pred / n).tolist(), "rollout_copy": (sq_copy / n).tolist()}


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


def knn_r2(X_train, Y_train, X_test, Y_test, k: int = 5, n_train: int = 3000, n_test: int = 2000, seed: int = 0):
    rng = np.random.default_rng(seed)
    itr = rng.choice(len(X_train), min(n_train, len(X_train)), replace=False)
    ite = rng.choice(len(X_test), min(n_test, len(X_test)), replace=False)
    Xa, Ya, Xb = X_train[itr], Y_train[itr], X_test[ite]
    d = (Xb**2).sum(1)[:, None] - 2 * Xb @ Xa.T + (Xa**2).sum(1)[None]  # (n_test, n_train)
    nn = np.argpartition(d, k, axis=1)[:, :k]
    return r2_score(Y_test[ite], Ya[nn].mean(1))


def dots_probes(z, gt, tr, te) -> dict[str, float]:
    dots = np.asarray(gt.dots_pos)  # (E, T+1, n, 2)
    if dots.shape[2] == 0:
        return {}
    flat = lambda x: x.reshape(-1, x.shape[-1])  # noqa: E731
    Y = dots.reshape(*dots.shape[:2], -1)  # (E, T+1, 2n)
    lin = probe_r2(flat(z[tr]), flat(Y[tr]), flat(z[te]), flat(Y[te]))
    knn = knn_r2(flat(z[tr]), flat(Y[tr]), flat(z[te]), flat(Y[te]))
    V = np.asarray(gt.dots_vel).reshape(*dots.shape[:2], -1)
    vlin = probe_r2(flat(z[tr]), flat(V[tr]), flat(z[te]), flat(V[te]))
    vknn = knn_r2(flat(z[tr]), flat(V[tr]), flat(z[te]), flat(V[te]))
    return {"dots_r2": float(lin.mean()), "dots_knn_r2": float(knn.mean()),
            "dots_vel_r2": float(vlin.mean()), "dots_vel_knn_r2": float(vknn.mean())}


def belief_probes(b: np.ndarray, gt: Any, tr, te) -> dict[str, float]:
    """What the belief state knows: agent and dot positions and velocities from b_t alone.

    Dot velocity is the memory test: it isn't visible in one frame (without the cue) and the actions
    say nothing about it. Agent velocity is NOT a memory test: g receives a_{t−1}, and the agent's
    velocity is ≈ v_max · a_{t−1}, so even an untrained belief decodes it (R² ≈ 0.97, measured)."""
    flat = lambda x: x.reshape(-1, x.shape[-1])  # noqa: E731
    out = {}
    targets = {"agent_pos": np.asarray(gt.agent_pos), "agent_vel": np.asarray(gt.agent_vel)}
    dots = np.asarray(gt.dots_pos)
    if dots.shape[2]:
        targets["dots_pos"] = dots.reshape(*dots.shape[:2], -1)
        targets["dots_vel"] = np.asarray(gt.dots_vel).reshape(*dots.shape[:2], -1)
    for name, Y in targets.items():
        Y = Y[:, 1:]  # skip t = 0, where velocity is undefined (the belief has seen one frame)
        bb = b[:, 1:]
        out[f"b_{name}_r2"] = float(probe_r2(flat(bb[tr]), flat(Y[tr]), flat(bb[te]), flat(Y[te])).mean())
        out[f"b_{name}_knn_r2"] = float(knn_r2(flat(bb[tr]), flat(Y[tr]), flat(bb[te]), flat(Y[te])).mean())
    return out


def evaluate(encoder, predictor, obs: np.ndarray, actions: np.ndarray, gt: Any, key: jax.Array,
             env_params=None, dynamics=None) -> dict[str, Any]:
    """Pass predictor (memoryless model) or dynamics (belief model)."""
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

    knn = knn_r2(flat(z[tr]), flat(pos[tr]), flat(z[te]), flat(pos[te]))
    b = None
    if dynamics is None:
        z_pred = np.asarray(_predict(predictor, jnp.asarray(z[:, :-1]), jnp.asarray(actions)))  # (E, T, D)
    else:
        b = filter_all(dynamics, z, actions)  # (E, T+1, Db)
        z_pred = np.asarray(_belief_one_step(dynamics, jnp.asarray(b[:, :-1]), jnp.asarray(z[:, :-1]),
                                             jnp.asarray(actions)))
    out = {
        "pos_r2_x": float(pos_r2[0]),
        "pos_r2_y": float(pos_r2[1]),
        "vel_r2_single": float(vel_single.mean()),
        "vel_r2_pair": float(vel_pair.mean()),
        "knn_r2": float(knn.mean()),
        **dots_probes(z, gt, tr, te),
        "pred_mse": float(np.mean((z_pred - z[:, 1:]) ** 2)),
        "copy_mse": float(np.mean((z[:, :-1] - z[:, 1:]) ** 2)),
        **rollout_errors(predictor, z, actions, dynamics, b),
        **(belief_probes(b[..., : dynamics.belief_dim], gt, tr, te) if b is not None else {}),
        "latent_dim": D,
    }
    out.update(gaussianity(z, key))
    out.update(imagination_drift(z, actions, jax.random.fold_in(key, 7), predictor, dynamics, b))
    if env_params is not None:
        geo = latent_geometry(lambda f: encode_all(encoder, f[None])[0], env_params)
        out.update({f"geo_{k}": v for k, v in geo.items()})
    return out
