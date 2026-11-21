"""Does latent distance track physical distance? (What a goal-distance planning cost needs.)

Render the agent on a G × G grid of positions, encode, and compare
‖z(p) − z(q)‖² with ‖p − q‖ over all pairs. Evaluation only (uses ground truth).

  rank_corr   Spearman rank correlation of the two, over pairs with ‖p − q‖ ≤ 0.8.
              1 = latent distance grows monotonically with physical distance.
  range90     smallest physical distance at which the binned mean latent distance
              reaches 90% of its plateau (mean over ‖p − q‖ ∈ [0.5, 0.8]). Small = the
              cost "sees" the goal only from close by. A linear encoder gives ≈ 0.63 (tested).
  curve       binned mean latent distance (for plotting), with bin centres.
"""

from __future__ import annotations

from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np

from third_brain.env import EnvParams, EnvState, render
from third_brain.env.dynamics import overlaps_wall

BINS = np.linspace(0.0, 1.3, 27)


def grid_frames(params: EnvParams, grid: int = 25, drop_walls: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Frames with the agent on a grid × grid lattice (positions inside walls dropped unless
    drop_walls=False, which keeps the full lattice for image-shaped plots).
    Returns (N, 64, 64, 3) uint8, (N, 2), N ≤ G²."""
    lo, hi = params.r_agent, 1 - params.r_agent
    xs = np.linspace(lo, hi, grid)
    pos = np.stack(np.meshgrid(xs, xs), -1).reshape(-1, 2)  # x fastest
    if params.walls and drop_walls:  # keep only positions where the agent fits (stage 2)
        walls = params.walls_array
        inside = np.asarray(jax.vmap(lambda p: overlaps_wall(p, walls, params.r_agent))(jnp.asarray(pos, jnp.float32)))
        pos = pos[~inside]

    # Free dots (if any) are frozen at fixed positions, so only the agent varies across the grid.
    dots = jax.random.uniform(jax.random.key(0), (params.n_dots, 2), minval=params.dot_radius,
                              maxval=1 - params.dot_radius)

    def frame(p):
        st = EnvState(agent_pos=p, agent_vel=jnp.zeros(2), goal_pos=jnp.zeros(2), t=jnp.array(0), dots_pos=dots,
                      dots_vel=jnp.zeros_like(dots))
        return render(st, params)

    return np.asarray(jax.vmap(frame)(jnp.asarray(pos, jnp.float32))), pos


def rank(x: np.ndarray) -> np.ndarray:
    r = np.empty(len(x))
    r[np.argsort(x, kind="stable")] = np.arange(len(x))
    return r


def latent_geometry(encode: Callable[[np.ndarray], np.ndarray], params: EnvParams, grid: int = 25) -> dict:
    """encode: frames (N, 64, 64, 3) uint8 -> z (N, D)."""
    frames, pos = grid_frames(params, grid)
    z = np.asarray(encode(frames), np.float64)  # (G², D)
    iu = np.triu_indices(len(z), k=1)
    dz = (((z[:, None] - z[None]) ** 2).sum(-1))[iu]
    dp = np.linalg.norm(pos[:, None] - pos[None], axis=-1)[iu]

    near = dp <= 0.8
    rc = np.corrcoef(rank(dp[near]), rank(dz[near]))[0, 1]

    mids, means = [], []
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        m = (dp > lo) & (dp <= hi)
        if m.sum() > 20:
            mids.append((lo + hi) / 2)
            means.append(dz[m].mean())
    mids, means = np.array(mids), np.array(means)
    plateau = dz[(dp >= 0.5) & (dp <= 0.8)].mean()
    above = np.nonzero(means >= 0.9 * plateau)[0]
    range90 = float(mids[above[0]]) if len(above) else float("nan")
    return {"rank_corr": float(rc), "range90": range90, "plateau": float(plateau),
            "curve_d": mids.tolist(), "curve_dz": means.tolist()}
