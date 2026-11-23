"""Does imagination respect walls? (maze diagnostic; evaluation only)

Episodes from a policy that keeps pushing into walls (OU, reflect_prob = 0), so the
agent often presses against a wall and stays put. Filter `warmup` real frames, then
imagine K steps open loop with the episode's own actions; decode imagined latents to
positions with a linear probe and compare with where the agent really was.

  ghost rate at k   fraction of rollouts whose decoded position at step k is in a
                    different corridor (side of the vertical walls) than the true one:
                    the model imagined passing through a wall (or failing to pass an
                    opening it really passed: both count, both mislead the planner)
  position error    mean ‖decoded − true‖ at k, in pixels
  floor             the same mismatch rate for the *real* latent at step k, decoded with the same
                    probe: what probe error alone produces (the agent often sits right at a wall)
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from third_brain.data import OUPolicy, rollout_batch
from third_brain.probes.evaluate import _imagine_jit, encode_all, filter_all


def corridor(x: np.ndarray, wall_xs: np.ndarray) -> np.ndarray:
    return np.searchsorted(np.sort(wall_xs), x)


def ghost_rate(model, params, probe, key: jax.Array, n: int = 256, warmup: int = 4, K: int = 32,
               at: tuple[int, ...] = (4, 8, 16, 32)) -> dict:
    """model: WorldModel (predictor or belief dynamics); probe: RidgeProbe (numpy) for agent position."""
    walls = np.asarray(params.walls, float).reshape(-1, 4)
    wall_xs = np.unique(np.round((walls[:, 0] + walls[:, 2]) / 2, 6))
    policy = OUPolicy(r_agent=params.r_agent, walls=params.walls, reflect_prob=0.0)  # keeps pushing into walls
    obs, actions, gt = rollout_batch(key, params, policy, warmup + K, n)
    obs, actions = np.asarray(obs), np.asarray(actions)
    true = np.asarray(gt.agent_pos)  # (n, T+1, 2)
    z = encode_all(model.encoder, obs)  # (n, T+1, D)
    a = jnp.asarray(actions[:, warmup : warmup + K])
    if hasattr(model, "predictor"):
        zz, _ = _imagine_jit(model.predictor, "predictor", jnp.asarray(z[:, warmup]), None, a)
    else:
        s = filter_all(model.dynamics, z[:, : warmup + 1], actions[:, :warmup])  # (n, warmup+1, S)
        zz, _ = _imagine_jit(model.dynamics, "belief", jnp.asarray(z[:, warmup]), jnp.asarray(s[:, warmup]), a)
    dec = probe.predict(np.asarray(zz).reshape(-1, z.shape[-1])).reshape(n, K, 2)  # (n, K, 2)
    tr = true[:, warmup + 1 : warmup + 1 + K]  # (n, K, 2)
    pinned = np.linalg.norm(np.diff(true[:, warmup:], axis=1), axis=-1) < 1e-3  # (n, K) steps the agent didn't move
    out = {"ghost_k": list(at), "pinned_share": float(pinned.mean())}
    out["ghost_rate"] = [float((corridor(dec[:, k - 1, 0], wall_xs) != corridor(tr[:, k - 1, 0], wall_xs)).mean())
                         for k in at]
    real = probe.predict(z[:, warmup + 1 : warmup + 1 + K].reshape(-1, z.shape[-1])).reshape(n, K, 2)
    out["floor"] = [float((corridor(real[:, k - 1, 0], wall_xs) != corridor(tr[:, k - 1, 0], wall_xs)).mean())
                    for k in at]
    out["pos_error_px"] = [float(np.linalg.norm(dec[:, k - 1] - tr[:, k - 1], axis=-1).mean() * params.image_size)
                           for k in at]
    return out


def impossible_rate(model, params, probe, key: jax.Array, n: int = 64, warmup: int = 4, K: int = 16,
                    at: tuple[int, ...] = (4, 8, 16), slack: int = 2) -> dict:
    """Ghosting for any layout (procedural mazes included): after k imagined steps, is the decoded
    position one the agent could not have reached from its start in k steps (true step count > k +
    slack)? Episodes from the collision-heavy policy (reflect_prob 0), as in ghost_rate."""
    import dataclasses as dc

    from third_brain.probes.distance import bfs_steps, nearest_cell, step_lattice

    policy = OUPolicy(r_agent=params.r_agent, walls=params.walls, reflect_prob=0.0)
    obs, actions, gt = rollout_batch(key, params, policy, warmup + K, n)
    obs, actions = np.asarray(obs), np.asarray(actions)
    z = encode_all(model.encoder, obs)
    a = jnp.asarray(actions[:, warmup : warmup + K])
    if hasattr(model, "predictor"):
        zz, _ = _imagine_jit(model.predictor, "predictor", jnp.asarray(z[:, warmup]), None, a)
    else:
        s = filter_all(model.dynamics, z[:, : warmup + 1], actions[:, :warmup])
        zz, _ = _imagine_jit(model.dynamics, "belief", jnp.asarray(z[:, warmup]), jnp.asarray(s[:, warmup]), a)
    dec = probe.predict(np.asarray(zz).reshape(-1, z.shape[-1])).reshape(n, K, 2)
    real = probe.predict(z[:, warmup + 1 : warmup + 1 + K].reshape(-1, z.shape[-1])).reshape(n, K, 2)
    start = np.asarray(gt.agent_pos)[:, warmup]
    walls = np.asarray(gt.walls)[:, 0] if np.asarray(gt.walls).shape[-2] else None
    bad = np.zeros((n, len(at)), bool)
    floor = np.zeros((n, len(at)), bool)  # the same test on decoded *real* latents: probe error alone
    for e in range(n):
        if walls is not None:
            act = tuple(tuple(map(float, r)) for r in walls[e] if r[0] > -5)
            lp = dc.replace(params, walls=act, maze_segments=(), maze_masks=())
        else:
            lp = params
        xs, free, offsets, can = step_lattice(lp)
        d = bfs_steps(free, offsets, can, nearest_cell(xs, start[e]))
        for j, k in enumerate(at):
            for arr, out in ((dec, bad), (real, floor)):
                c = nearest_cell(xs, np.clip(arr[e, k - 1], xs[0], xs[-1]))
                out[e, j] = (not free[c]) or d[c] > k + slack  # inside a wall, or too far to have got there
    return {"impossible_k": list(at), "impossible_rate": bad.mean(0).tolist(), "floor": floor.mean(0).tolist()}
