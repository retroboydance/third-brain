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
import numpy as np
from flax import nnx

from third_brain.env import EnvParams, goal_observation, render, reset, step
from third_brain.env.dynamics import move, picks_up_key
from third_brain.models import encode_uint8, pair_distance
from third_brain.models.predictors.recurrent import cg_iters_for
from third_brain.planning.cem import CEMConfig, cem_plan
from third_brain.planning.common import goal_cost

Mode = Literal["latent", "probe", "true", "distance", "true_distance"]
MODES: tuple[Mode, ...] = ("latent", "probe", "true")  # + "distance", "true_distance" when given a distance head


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


def step_cost(d: jax.Array, running_weight: float = 1.0) -> jax.Array:
    """Same shape of cost as goal_cost (terminal + running mean), but on a learned step count
    d (H,) instead of a squared distance: d is already in steps (theory-notes §11)."""
    horizon = d.shape[0]
    return d[-1] + running_weight * jnp.sum(d[:-1]) / max(horizon - 1, 1)


class PlanningSuite:
    """Everything needed to run MPC episodes with one trained model. Build once per
    (model, env params, CEM config): the jitted functions are created here, so they
    compile once and are reused.

    Works with both kinds of WorldModel:

      memoryless (`model.predictor`)   start = z_t;          imagine ẑ ← f(ẑ, a)
      belief     (`model.dynamics`)    start = (s_t, z_t);   imagine ẑ ← predict(s, ẑ, a), s ← update(s, ẑ, a)

    For a belief model the episode keeps filtering on the real frames: after every
    env step, s ← update(s, f(o), a), exactly as in training (filter_beliefs: s_{−1} = 0,
    a_{−1} = 0). Imagination inside the planner is the same open loop as
    belief_multistep, so the planner sees the drift that H1 measured.

    replan_every = k: MPC replans every k env steps and executes the first k actions of
    each plan open loop (k = 1 is ordinary MPC). Larger k leans harder on the model's
    multi-step accuracy, since nothing corrects it for k steps.
    """

    def __init__(self, model: Any, env_params: EnvParams, cem_cfg: CEMConfig, episode_len: int = 60,
                 replan_every: int = 1, distance_head: Any = None):
        if not 1 <= replan_every <= cem_cfg.horizon:
            raise ValueError(f"replan_every must be in [1, horizon = {cem_cfg.horizon}], got {replan_every}")
        self.belief = not hasattr(model, "predictor")
        self.rot_cg_iters = 0
        dyn = getattr(model, "dynamics", None)
        if hasattr(dyn, "rot_cg_iters"):  # P3: apply R(a) by conjugate gradients, not a batched LU (≈ 40× faster)
            self.rot_cg_iters = max(cg_iters_for(dyn.max_rotation_rate()), 8)
            dyn.rot_cg_iters = self.rot_cg_iters
            self.graphdef, self.state = nnx.split(model)
            dyn.rot_cg_iters = 0  # leave the caller's model as it was
        else:
            self.graphdef, self.state = nnx.split(model)
        self.env_params, self.cem_cfg, self.k = env_params, cem_cfg, replan_every
        self.n_plans = -(-episode_len // replan_every)  # ceil: T is rounded up to a multiple of k
        self.T = self.n_plans * replan_every
        graphdef, belief = self.graphdef, self.belief

        def encode(state, obs):
            return encode_uint8(nnx.merge(graphdef, state).encoder, obs)

        def filter_step(state, s, z, a):  # belief update on a real frame; identity for memoryless models
            if not belief:
                return s
            return nnx.merge(graphdef, state).dynamics.update(s, z, a)

        def init_belief(state):
            if not belief:
                return jnp.zeros(1)
            return nnx.merge(graphdef, state).dynamics.init(())

        def model_rollout(state, start, actions):  # (H, A) -> (H, D)
            m = nnx.merge(graphdef, state)
            if not belief:
                def body(z, a):
                    z = m.predictor(z, a)
                    return z, z
                return jax.lax.scan(body, start, actions)[1]

            def body(carry, a):
                s, z = carry
                z = m.dynamics.predict(s, z, a)
                s = m.dynamics.update(s, z, a)  # imagination: the prediction stands in for the frame
                return (s, z), z

            return jax.lax.scan(body, start, actions)[1]

        keyed = bool(env_params.key_pos)
        mazes = bool(env_params.maze_masks)

        def true_rollout(_model, p0, actions):  # (H, A) -> (H, 2); key layouts: p0 = (position, has_key)
            if mazes:  # procedural mazes: p0 = (position, this episode's walls)
                p_, w = p0

                def body_m(p, a):
                    p, _ = move(p, a, env_params, False, w)
                    return p, p

                return jax.lax.scan(body_m, p_, actions)[1]
            if keyed:
                def body_k(c, a):
                    p, k = c
                    p, _ = move(p, a, env_params, k)
                    return (p, k | picks_up_key(p, env_params)), p

                return jax.lax.scan(body_k, p0, actions)[1]

            def body(p, a):
                p, _ = move(p, a, env_params)
                return p, p

            return jax.lax.scan(body, p0, actions)[1]

        self.encode = jax.jit(encode)
        self.filter, self.init_belief = jax.jit(filter_step), jax.jit(init_belief)  # for step-by-step scripts
        self._encode, self._filter, self._init_belief = encode, filter_step, init_belief
        self.model_rollout, self.true_rollout = model_rollout, true_rollout
        self.head_graphdef = self.head_state = None
        modes = MODES
        if distance_head is not None:  # mode "distance": cost = learned step count d(φ(ẑ), φ(z_goal)) (§11)
            self.head_graphdef, self.head_state = nnx.split(distance_head)
            head_graphdef = self.head_graphdef

            layout_cond = getattr(distance_head, "layout_cond", False)

            def distance_cost(latents, actions, goal):
                h = nnx.merge(head_graphdef, goal["head"])
                emb = h(latents, goal["e"]) if layout_cond else h(latents)
                d = h.distance(emb, goal["phi"])  # (H,) d(ẑ_t → goal)
                return step_cost(d)

            self.distance_cost = distance_cost

            # Diagnostic "true_distance": true dynamics, learned cost. φ of true positions is looked up
            # (bilinearly) on a lattice of rendered, encoded frames, so no rendering inside the planner.
            from third_brain.env import EnvState, render
            from third_brain.probes.distance import step_lattice

            xs = step_lattice(env_params)[0]
            self._lattice_x0, self._lattice_c, G = float(xs[0]), float(xs[1] - xs[0]), len(xs)
            pos = np.stack(np.meshgrid(xs, xs, indexing="ij"), -1).reshape(-1, 2).astype(np.float32)  # (G², 2)
            frames = jax.vmap(lambda q: render(EnvState(agent_pos=q, agent_vel=jnp.zeros(2), goal_pos=jnp.zeros(2),
                                                        t=jnp.array(0)), env_params))(jnp.asarray(pos))
            self._lattice_frames = frames  # (G², 64, 64, 3) uint8; positions inside walls never get looked up

            def phi_grid(state, head_state):
                z = encode(state, frames)  # (G², D)
                return nnx.merge(head_graphdef, head_state)(z).reshape(G, G, -1)  # (G, G, m)

            x0, c = self._lattice_x0, self._lattice_c

            def lookup(grid, p):  # (G, G, m), (..., 2) -> (..., m), bilinear
                u = jnp.clip((p - x0) / c, 0, G - 1 - 1e-4)
                i, f = jnp.floor(u).astype(jnp.int32), u - jnp.floor(u)
                g00, g10 = grid[i[..., 0], i[..., 1]], grid[i[..., 0] + 1, i[..., 1]]
                g01, g11 = grid[i[..., 0], i[..., 1] + 1], grid[i[..., 0] + 1, i[..., 1] + 1]
                fx, fy = f[..., :1], f[..., 1:]
                return (1 - fx) * (1 - fy) * g00 + fx * (1 - fy) * g10 + (1 - fx) * fy * g01 + fx * fy * g11

            def lattice_cost(positions, actions, goal):
                return step_cost(nnx.merge(head_graphdef, goal["head"]).distance(lookup(goal["grid"], positions),
                                                                                goal["phi"]))

            self._phi_grid, self._lookup, self.lattice_cost = jax.jit(phi_grid), lookup, lattice_cost
            modes = (*MODES, "distance", "true_distance")
        self._run = {m: jax.jit(functools.partial(self._episodes, m), static_argnames="n") for m in modes}
        self._run_keys = {m: jax.jit(functools.partial(self._episodes_keys, m)) for m in modes}

    def set_state(self, model: Any) -> None:
        """Swap in another trained model with the same architecture (e.g. another seed) and
        reuse the compiled episode functions."""
        dyn = getattr(model, "dynamics", None)
        if self.rot_cg_iters and cg_iters_for(dyn.max_rotation_rate()) > self.rot_cg_iters:
            raise ValueError("this model's rotations need more CG iterations; build a new PlanningSuite for it")
        self.state = nnx.split(model)[1]

    def set_head(self, head: Any) -> None:
        """Swap in another distance head of the same architecture."""
        self.head_state = nnx.split(head)[1]

    def plan_inputs(self, mode: Mode, state, probe, env_state, s, z, z_goal, head_state=None):
        """(rollout_fn, cost_fn, model, start, goal) for one planning call."""
        start = (s, z) if self.belief else z
        if mode == "distance":
            h = nnx.merge(self.head_graphdef, head_state)
            if getattr(h, "layout_cond", False):  # layout from the current real frame (fixed within an episode)
                e = h.layout(render(env_state, self.env_params))
                return self.model_rollout, self.distance_cost, state, start, {"phi": h(z_goal, e), "head": head_state,
                                                                             "e": e}
            return self.model_rollout, self.distance_cost, state, start, {"phi": h(z_goal), "head": head_state}
        if mode == "true_distance":  # `probe` carries the φ lattice here (see run)
            goal = {"grid": probe["grid"], "phi": self._lookup(probe["grid"], env_state.goal_pos), "head": head_state}
            return self.true_rollout, self.lattice_cost, None, env_state.agent_pos, goal
        if mode == "latent":
            return self.model_rollout, latent_cost, state, start, {"z": z_goal}
        if mode == "probe":
            return self.model_rollout, probe_cost, state, start, {"probe": probe, "p": env_state.goal_pos}
        if self.env_params.maze_masks:
            start = (env_state.agent_pos, env_state.walls)
        elif self.env_params.key_pos:
            start = (env_state.agent_pos, env_state.has_key)
        else:
            start = env_state.agent_pos
        return self.true_rollout, true_cost, None, start, {"p": env_state.goal_pos}

    def _episode(self, mode: Mode, key, state, probe, head_state):
        k_reset, k_loop = jax.random.split(key)
        env_state, obs = reset(k_reset, self.env_params)
        z_goal = self._encode(state, goal_observation(env_state, self.env_params))
        z0 = self._encode(state, obs)
        s0 = self._filter(state, self._init_belief(state), z0, jnp.zeros(self.cem_cfg.action_dim))
        plan0 = jnp.zeros((self.cem_cfg.horizon, self.cem_cfg.action_dim))

        def act(carry, inp):  # one env step with a given action, then filter on the new frame
            env_state, s, z = carry
            a, k = inp
            env_state, obs, info = step(k, env_state, a, self.env_params)
            z = self._encode(state, obs)
            s = self._filter(state, s, z, a)
            return (env_state, s, z), (env_state.agent_pos, info["success"])

        def step_keys(k):  # k = 1 uses the key as is, so ordinary MPC matches M3's episodes exactly
            return k[None] if self.k == 1 else jax.random.split(k, self.k)

        def replan(carry, key):
            env_state, s, z, plan = carry
            k_plan, k_steps = jax.random.split(key)
            rf, cf, model, start, goal = self.plan_inputs(mode, state, probe, env_state, s, z, z_goal, head_state)
            actions, _ = cem_plan(k_plan, self.cem_cfg, rf, cf, model, start, goal, plan)  # (H, A)
            (env_state, s, z), out = jax.lax.scan(act, (env_state, s, z),
                                                  (actions[: self.k], step_keys(k_steps)))
            plan = jnp.concatenate([actions[self.k:], jnp.zeros_like(actions[: self.k])])  # warm start
            return (env_state, s, z, plan), out

        _, (pos, success) = jax.lax.scan(replan, (env_state, s0, z0, plan0), jax.random.split(k_loop, self.n_plans))
        pos = jnp.concatenate([env_state.agent_pos[None], pos.reshape(-1, 2)])  # (T+1, 2)
        return {
            "pos": pos,
            "goal": env_state.goal_pos,
            "success": success.reshape(-1),  # (T,)
            "start_dist": jnp.linalg.norm(env_state.agent_pos - env_state.goal_pos),
            "has_key": env_state.has_key, "goal_has_key": env_state.goal_has_key, "walls": env_state.walls,
        }

    def _episodes(self, mode: Mode, key, state, probe, head_state, n: int):
        return jax.vmap(lambda k: self._episode(mode, k, state, probe, head_state))(jax.random.split(key, n))

    def _episodes_keys(self, mode: Mode, keys, state, probe, head_state):
        return jax.vmap(lambda k: self._episode(mode, k, state, probe, head_state))(keys)

    def run_keys(self, mode: Mode, keys: jax.Array, probe: dict | None = None) -> dict:
        """Episodes for explicit per-episode keys: run_keys(m, jax.random.split(key, n)) == run(m, key, n).
        Lets a caller reproduce episodes generated in large groups while computing them in small batches."""
        if mode in ("distance", "true_distance") and self.head_state is None:
            raise ValueError(f"mode {mode!r} needs PlanningSuite(..., distance_head=head)")
        if mode in ("probe", "true_distance"):
            raise NotImplementedError("run_keys supports latent, true and distance modes")
        dummy = {"x_mean": jnp.zeros(1), "x_std": jnp.ones(1), "y_mean": jnp.zeros(2), "W": jnp.zeros((1, 2))}
        return self._run_keys[mode](keys, self.state, probe if probe is not None else dummy, self.head_state)

    def run(self, mode: Mode, key: jax.Array, n: int, probe: dict | None = None) -> dict:
        """n episodes of length T. Returns pos (n, T+1, 2), goal (n, 2), success (n, T), start_dist (n,)."""
        if mode == "probe" and probe is None:
            raise ValueError("mode 'probe' needs a probe (probe_to_pytree(fit_ridge(...)))")
        dummy = {"x_mean": jnp.zeros(1), "x_std": jnp.ones(1), "y_mean": jnp.zeros(2), "W": jnp.zeros((1, 2))}
        if mode in ("distance", "true_distance") and self.head_state is None:
            raise ValueError(f"mode {mode!r} needs PlanningSuite(..., distance_head=head)")
        if mode == "true_distance":
            if self.env_params.key_pos or self.env_params.maze_masks:
                raise NotImplementedError("true_distance looks φ up by position only; key layouts and procedural "
                                          "mazes change the frame beyond the position")
            probe = {"grid": self._phi_grid(self.state, self.head_state)}
        return self._run[mode](key, self.state, probe if probe is not None else dummy, self.head_state, n=n)


def summarise(out: dict, goal_radius: float) -> dict:
    """Per-episode outcomes: reached (ever within goal_radius), steps to reach, final distance."""
    import numpy as np

    success = np.asarray(out["success"])
    reached = success.any(1)
    first = np.where(reached, success.argmax(1) + 1, -1)
    final = np.linalg.norm(np.asarray(out["pos"])[:, -1] - np.asarray(out["goal"]), axis=1)
    return {"reached": reached, "steps_to_goal": first, "final_dist": final,
            "start_dist": np.asarray(out["start_dist"])}
