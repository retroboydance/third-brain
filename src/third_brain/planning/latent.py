"""Planning with the learned world model (M3): MPC with CEM in latent space.

Three planners, same CEM and same episodes, so differences can be attributed:

  latent   learned model, cost ‖ẑ − z_goal‖² with z_goal = f(goal image)   <- the method
  probe    learned model, cost ‖probe(ẑ) − p_goal‖²: the linear probe decodes predicted
           latents to positions. ORACLE: the probe was fitted on ground truth.
  true     true dynamics, cost ‖p − p_goal‖². ORACLE upper bound for this CEM setup.

  latent vs probe  = what latent-distance geometry costs (same model, different cost)
  probe  vs true   = what model error costs (same cost, different dynamics)

All costs use goal_cost (terminal + running term), so only the space differs.
CEM ranks samples, so the cost's units don't matter.

Episodes run entirely in JAX: lax.scan over MPC steps, vmap over episodes.
"""

from __future__ import annotations

import functools
from typing import Any, Callable, Literal

import jax
import jax.numpy as jnp
from flax import nnx

from third_brain.env import EnvParams, goal_observation, reset, step
from third_brain.env.dynamics import move
from third_brain.models import encode_uint8
from third_brain.planning.cem import CEMConfig, cem_plan
from third_brain.planning.common import goal_cost, shift_plan

Mode = Literal["latent", "probe", "true"]
MODES: tuple[Mode, ...] = ("latent", "probe", "true")


def probe_to_pytree(probe) -> dict[str, jax.Array]:
    """RidgeProbe (numpy, from probes.linear) -> jnp pytree usable inside jit."""
    return {k: jnp.asarray(getattr(probe, k), jnp.float32) for k in ("x_mean", "x_std", "y_mean", "W")}


def decode_positions(latents: jax.Array, probe: dict) -> jax.Array:
    """(..., D) -> (..., 2) with the linear probe."""
    return ((latents - probe["x_mean"]) / probe["x_std"]) @ probe["W"] + probe["y_mean"]


def latent_cost(latents, actions, goal):
    return goal_cost(latents, actions, goal["z"])


def probe_cost(latents, actions, goal):
    return goal_cost(decode_positions(latents, goal["probe"]), actions, goal["p"])


def true_cost(positions, actions, goal):
    return goal_cost(positions, actions, goal["p"])


class PlanningSuite:
    """Everything needed to run MPC episodes with one trained model. Build once per
    (model, env params, CEM config): the jitted functions are created here, so they
    compile once and are reused."""

    def __init__(self, model: Any, env_params: EnvParams, cem_cfg: CEMConfig, episode_len: int = 60):
        if not hasattr(model, "predictor"):
            raise NotImplementedError("planning with a belief-state model (dynamics != 'none') comes in M4 part B")
        self.graphdef, self.state = nnx.split(model)
        self.env_params, self.cem_cfg, self.T = env_params, cem_cfg, episode_len
        graphdef = self.graphdef

        def encode(state, obs):
            return encode_uint8(nnx.merge(graphdef, state).encoder, obs)

        def model_rollout(state, z0, actions):  # (H, A) -> (H, D)
            predictor = nnx.merge(graphdef, state).predictor

            def body(z, a):
                z = predictor(z, a)
                return z, z

            return jax.lax.scan(body, z0, actions)[1]

        def true_rollout(_model, p0, actions):  # (H, A) -> (H, 2)
            def body(p, a):
                p, _ = move(p, a, env_params)
                return p, p

            return jax.lax.scan(body, p0, actions)[1]

        self.encode = jax.jit(encode)
        self._encode = encode
        self.model_rollout, self.true_rollout = model_rollout, true_rollout
        self._run = {m: jax.jit(functools.partial(self._episodes, m), static_argnames="n") for m in MODES}

    def plan_inputs(self, mode: Mode, state, probe, env_state, obs, z_goal):
        """(rollout_fn, cost_fn, model, start, goal) for one planning call."""
        if mode == "latent":
            return self.model_rollout, latent_cost, state, self._encode(state, obs), {"z": z_goal}
        if mode == "probe":
            return self.model_rollout, probe_cost, state, self._encode(state, obs), {"probe": probe, "p": env_state.goal_pos}
        return self.true_rollout, true_cost, None, env_state.agent_pos, {"p": env_state.goal_pos}

    def _episode(self, mode: Mode, key, state, probe):
        k_reset, k_loop = jax.random.split(key)
        env_state, obs = reset(k_reset, self.env_params)
        z_goal = self._encode(state, goal_observation(env_state, self.env_params))
        plan0 = jnp.zeros((self.cem_cfg.horizon, self.cem_cfg.action_dim))

        def body(carry, k):
            env_state, obs, plan = carry
            k_plan, k_step = jax.random.split(k)
            rf, cf, model, start, goal = self.plan_inputs(mode, state, probe, env_state, obs, z_goal)
            actions, _ = cem_plan(k_plan, self.cem_cfg, rf, cf, model, start, goal, plan)
            new_state, new_obs, info = step(k_step, env_state, actions[0], self.env_params)
            return (new_state, new_obs, shift_plan(actions)), (new_state.agent_pos, info["success"])

        _, (pos, success) = jax.lax.scan(body, (env_state, obs, plan0), jax.random.split(k_loop, self.T))
        pos = jnp.concatenate([env_state.agent_pos[None], pos])  # (T+1, 2)
        return {
            "pos": pos,
            "goal": env_state.goal_pos,
            "success": success,  # (T,)
            "start_dist": jnp.linalg.norm(env_state.agent_pos - env_state.goal_pos),
        }

    def _episodes(self, mode: Mode, key, state, probe, n: int):
        return jax.vmap(lambda k: self._episode(mode, k, state, probe))(jax.random.split(key, n))

    def run(self, mode: Mode, key: jax.Array, n: int, probe: dict | None = None) -> dict:
        """n episodes of length T. Returns pos (n, T+1, 2), goal (n, 2), success (n, T), start_dist (n,)."""
        if mode == "probe" and probe is None:
            raise ValueError("mode 'probe' needs a probe (probe_to_pytree(fit_ridge(...)))")
        dummy = {"x_mean": jnp.zeros(1), "x_std": jnp.ones(1), "y_mean": jnp.zeros(2), "W": jnp.zeros((1, 2))}
        return self._run[mode](key, self.state, probe if probe is not None else dummy, n=n)


def summarise(out: dict, goal_radius: float) -> dict:
    """Per-episode outcomes: reached (ever within goal_radius), steps to reach, final distance."""
    import numpy as np

    success = np.asarray(out["success"])
    reached = success.any(1)
    first = np.where(reached, success.argmax(1) + 1, -1)
    final = np.linalg.norm(np.asarray(out["pos"])[:, -1] - np.asarray(out["goal"]), axis=1)
    return {"reached": reached, "steps_to_goal": first, "final_dist": final,
            "start_dist": np.asarray(out["start_dist"])}
