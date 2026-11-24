"""The official Push-T (gym-pusht: Diffusion Policy's environment, used by DINO-WM, LeWM, H-JEPA),
behind a small numpy interface in this repo's conventions. For evaluation against published
numbers; CPU physics (pymunk), not jit/vmap-able. The pure-JAX version is `third_brain.env.pusht`.

    uv sync --group pusht        # optional dependencies: gym-pusht, pymunk < 7 (and pygame, shapely, opencv)

Conventions here:
- frames: (S, S, 3) uint8 (S = image_size, 64 by default, like our mazes; the benchmark uses 96 or 224);
- actions: a ∈ [−1, 1]². The official action is an absolute target position in [0, 512]² that a PD
  controller drives the agent towards. "relative": target = agent + max_delta · a (default; like our
  maze actions, a move); "absolute": target = 256 + 256 · a (the official action space, rescaled);
- ground truth (probes and evaluation only, never a training loss): agent position, block pose
  (x, y, angle), goal pose, coverage of the goal by the block, success (coverage > 0.95). Positions in
  the official pixel units [0, 512]; `normalise` maps them to [0, 1].

The official environment: agent = disk of radius 15 (kinematic, PD-controlled, k_p = 100, k_v = 20),
block = T of two 30 × 120 / 30 × 90 boxes (mass 1), no gravity, no damping, walls at the edges;
physics at dt = 0.01, 10 substeps per control step (10 Hz); goal pose fixed at (256, 256, π/4);
success when 95% of the goal area is covered; episodes of 300 steps in the registered version.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np

ARENA = 512.0
GOAL_POSE = np.array([256.0, 256.0, np.pi / 4])


@dataclasses.dataclass(frozen=True)
class PushTConfig:
    image_size: int = 64
    action_mode: str = "relative"  # "relative" (target = agent + max_delta·a) or "absolute" (target = 256 + 256·a)
    max_delta: float = 64.0  # official pixels per step for relative actions
    max_steps: int = 300


def _import_env():
    try:
        from gym_pusht.envs import PushTEnv  # noqa: PLC0415
    except ImportError as e:  # pragma: no cover - depends on the optional group
        raise ImportError("the official Push-T needs the optional dependencies: `uv sync --group pusht`") from e
    return PushTEnv


def normalise(xy: np.ndarray) -> np.ndarray:
    """Official pixel units [0, 512] -> [0, 1]."""
    return np.asarray(xy, float) / ARENA


def to_target(agent_pos: np.ndarray, action: np.ndarray, cfg: PushTConfig) -> np.ndarray:
    """Our action a ∈ [−1, 1]² -> the official target position in [0, 512]²."""
    a = np.clip(np.asarray(action, float), -1.0, 1.0)
    if cfg.action_mode == "absolute":
        t = ARENA / 2 + ARENA / 2 * a
    elif cfg.action_mode == "relative":
        t = np.asarray(agent_pos, float) + cfg.max_delta * a
    else:
        raise ValueError(f"action_mode must be 'relative' or 'absolute', got {cfg.action_mode!r}")
    return np.clip(t, 0.0, ARENA)


class OfficialPushT:
    """One official Push-T environment. reset(seed) -> (frame, gt); step(a) -> (frame, gt)."""

    def __init__(self, cfg: PushTConfig = PushTConfig()):
        self.cfg = cfg
        self.env = _import_env()(obs_type="pixels_agent_pos", observation_width=cfg.image_size,
                                 observation_height=cfg.image_size)
        self.t = 0
        self._agent = np.zeros(2)

    def _gt(self, info: dict[str, Any], coverage: float | None = None) -> dict[str, np.ndarray]:
        cov = float(self.env._get_coverage()) if coverage is None else float(coverage)
        return {"agent_pos": np.asarray(info["pos_agent"], float), "block_pose": np.asarray(info["block_pose"], float),
                "goal_pose": np.asarray(info["goal_pose"], float), "coverage": np.asarray(cov),
                "success": np.asarray(cov > self.env.success_threshold)}

    def reset(self, seed: int, state: np.ndarray | None = None, exact: bool = False):
        """state: optional [agent_x, agent_y, block_x, block_y, block_angle] (official units).

        exact=False is the official `reset_to_state`, which sets the block's position and then its angle;
        pymunk rotates about the T's centre of gravity (offset 45 px), so the block ends up displaced from
        the requested pose (measured: (256, 256, π/4) -> (287.8, 269.2)). Datasets recorded with the
        official code share that convention, so it's the default. exact=True places the block at exactly
        the requested pose (angle first, then position)."""
        opts = None if state is None else {"reset_to_state": np.asarray(state, float)}
        obs, info = self.env.reset(seed=int(seed), options=opts)
        if state is not None and exact:
            s = np.asarray(state, float)
            self.env.block.angle = float(s[4])
            self.env.block.position = (float(s[2]), float(s[3]))
            self.env.agent.position = (float(s[0]), float(s[1]))
            obs, info = self.env.get_obs(), self.env._get_info()
        self.t, self._agent = 0, np.asarray(obs["agent_pos"], float)
        return obs["pixels"], self._gt(info)

    def step(self, action: np.ndarray):
        target = to_target(self._agent, action, self.cfg)
        obs, _, _, _, info = self.env.step(target)
        self.t += 1
        self._agent = np.asarray(obs["agent_pos"], float)
        return obs["pixels"], self._gt(info, info["coverage"])

    def close(self):
        self.env.close()


def ou_actions(rng: np.random.Generator, T: int, rho: float = 0.9, sigma: float = 0.6) -> np.ndarray:
    """Temporally correlated random actions (T, 2) in [−1, 1]², the same AR(1) process as
    data.policies.OUPolicy: u_{t+1} = ρ u_t + σ √(1 − ρ²) ξ_t, a_t = clip(u_t)."""
    u = np.empty((T, 2))
    u[0] = sigma * rng.standard_normal(2)
    for t in range(1, T):
        u[t] = rho * u[t - 1] + sigma * np.sqrt(1 - rho ** 2) * rng.standard_normal(2)
    return np.clip(u, -1.0, 1.0)


def collect(n_episodes: int, T: int, seed: int = 0, cfg: PushTConfig = PushTConfig(),
            actions: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Episodes from the official environment: obs (n, T+1, S, S, 3) uint8, actions (n, T, 2) in [−1, 1]²,
    and ground truth (n, T+1, ...) for evaluation. Random OU actions unless `actions` (n, T, 2) is given."""
    env = OfficialPushT(cfg)
    rng = np.random.default_rng(seed)
    out = {k: [] for k in ("obs", "actions", "agent_pos", "block_pose", "coverage", "success")}
    for i in range(n_episodes):
        a = ou_actions(rng, T) if actions is None else np.asarray(actions[i], float)
        frame, gt = env.reset(seed=seed * 100_003 + i)
        ep = {"obs": [frame], "agent_pos": [gt["agent_pos"]], "block_pose": [gt["block_pose"]],
              "coverage": [gt["coverage"]], "success": [gt["success"]]}
        for t in range(T):
            frame, gt = env.step(a[t])
            for k in ("agent_pos", "block_pose", "coverage", "success"):
                ep[k].append(gt[k])
            ep["obs"].append(frame)
        for k, v in ep.items():
            out[k].append(np.stack(v))
        out["actions"].append(a)
    env.close()
    return {k: np.stack(v) for k, v in out.items()}
