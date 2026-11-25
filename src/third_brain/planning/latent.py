"""Planning with the learned world model (M3): MPC with CEM in latent space.

Three planners, same CEM and same episodes, so differences can be attributed:

  latent   learned model, cost ‖ẑ − z_goal‖² with z_goal = f(goal image)   <- the method
  probe    learned model, cost ‖probe(ẑ) − p_goal‖²: the linear probe decodes predicted
           latents to positions. ORACLE: the probe was fitted on ground truth.
  true     true dynamics, cost ‖p − p_goal‖². ORACLE upper bound for this CEM setup.

Diagnostics for procedural mazes (theory-notes §14 / docs/long-horizon-failures.md §2), which swap
one component of "distance" (learned dynamics + learned step-distance head) for the truth:

  true_head    TRUE dynamics, LEARNED cost: the head's φ at true positions, looked up on a lattice of
               rendered, encoded frames of this episode's maze (built once per episode)
  probe_steps  LEARNED dynamics, TRUE cost: imagined latents decoded to positions by a linear probe,
               then the true step count to the goal (BFS on this episode's maze, once per episode). The probe
               is the patch soft-argmax probe (decode_patch_positions), fitted on ground truth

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
from third_brain.env.dynamics import move, overlaps_wall, picks_up_key
from third_brain.models import encode_uint8, pair_distance
from third_brain.models.predictors.recurrent import cg_iters_for
from third_brain.planning.cem import CEMConfig, cem_plan
from third_brain.planning.common import goal_cost

Mode = Literal["latent", "probe", "true", "distance", "true_distance", "true_head", "probe_steps"]
MODES: tuple[Mode, ...] = ("latent", "probe", "true")  # + "distance", "true_distance" when given a distance head


def probe_to_pytree(probe) -> dict[str, jax.Array]:
    """RidgeProbe (numpy, from probes.linear) -> jnp pytree usable inside jit."""
    return {k: jnp.asarray(getattr(probe, k), jnp.float32) for k in ("x_mean", "x_std", "y_mean", "W")}


def decode_positions(latents: jax.Array, probe: dict) -> jax.Array:
    """(..., D) -> (..., 2) with the linear probe."""
    return ((latents - probe["x_mean"]) / probe["x_std"]) @ probe["W"] + probe["y_mean"]


# ---------------------------------------------------------------- maze lattices (procedural diagnostics)
# Same lattice as probes.distance.step_lattice / bfs_steps (numpy, used for evaluation), in jnp so it
# can be built per episode inside jit from the episode's walls: cells at spacing c = step / m, one env
# step = up to m cells per axis (actions clip per axis, so the neighbourhood is a square).

def lattice_points(r: float, c: float) -> np.ndarray:
    xs = np.arange(r, 1 - r + 1e-9, c)
    return xs, np.stack(np.meshgrid(xs, xs, indexing="ij"), -1).astype(np.float32)  # (G,), (G, G, 2) [x, y]


def lattice_offsets(m: int) -> list[tuple[int, int]]:
    return [(dx, dy) for dx in range(-m, m + 1) for dy in range(-m, m + 1) if (dx, dy) != (0, 0)]


def maze_free(P: jax.Array, walls: jax.Array, r: float) -> jax.Array:
    """(G, G, 2), (W, 4) -> (G, G) bool: the agent's disc at the cell overlaps no wall."""
    return ~jax.vmap(jax.vmap(lambda p: overlaps_wall(p, walls, r)))(P)


def maze_moves(P: jax.Array, walls: jax.Array, r: float, c: float, offsets) -> jax.Array:
    """(O, G, G) bool: from each cell, can the agent make this one-step move (both ends free and
    the disc off the walls at ¼, ½, ¾ of the way), as probes.distance.step_lattice."""
    G = P.shape[0]
    free = maze_free(P, walls, r)
    out = []
    for dx, dy in offsets:  # static
        inb = np.zeros((G, G), bool)
        inb[max(0, -dx):G - max(0, dx), max(0, -dy):G - max(0, dy)] = True
        ok = free & jnp.roll(free, (-dx, -dy), (0, 1)) & inb
        for t in (0.25, 0.5, 0.75):
            ok &= maze_free(P + t * c * jnp.array([dx, dy], jnp.float32), walls, r)
        out.append(ok)
    return jnp.stack(out)


def maze_bfs(can: jax.Array, offsets, src: jax.Array) -> jax.Array:
    """Steps from the source cell (2,) int to every cell (G, G); inf where unreachable."""
    G = can.shape[1]
    dist = jnp.full((G, G), jnp.inf).at[src[0], src[1]].set(0.0)
    front = jnp.zeros((G, G), bool).at[src[0], src[1]].set(True)

    def body(c):
        dist, front, k = c
        new = jnp.zeros((G, G), bool)
        for o, (dx, dy) in enumerate(offsets):  # can[o] is False where the move leaves the lattice: roll is safe
            new |= jnp.roll(front & can[o], (dx, dy), (0, 1))
        new &= jnp.isinf(dist)
        return jnp.where(new, k + 1.0, dist), new, k + 1.0

    dist, _, _ = jax.lax.while_loop(lambda c: c[1].any(), body, (dist, front, jnp.array(0.0)))
    return dist


def fill_from_nearest(values: jax.Array, valid: jax.Array, P: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Give every invalid cell the value of the nearest valid cell. values (G, G, ...), valid (G, G).
    Returns (filled values, Euclidean distance to that valid cell (G, G))."""
    G = valid.shape[0]
    pf = P.reshape(-1, 2)
    d2 = jnp.sum((pf[:, None] - pf[None]) ** 2, -1) + jnp.where(valid.reshape(-1), 0.0, jnp.inf)[None]  # (G², G²)
    j = jnp.argmin(d2, axis=1)
    flat = values.reshape(G * G, *values.shape[2:])
    return flat[j].reshape(values.shape), jnp.sqrt(jnp.min(d2, axis=1)).reshape(G, G)


def bilinear(grid: jax.Array, x0: float, c: float, p: jax.Array) -> jax.Array:
    """(G, G, ...) lattice values at positions p (..., 2), bilinear; clipped to the lattice."""
    G = grid.shape[0]
    u = jnp.clip((p - x0) / c, 0, G - 1 - 1e-4)
    i, f = jnp.floor(u).astype(jnp.int32), u - jnp.floor(u)
    g00, g10 = grid[i[..., 0], i[..., 1]], grid[i[..., 0] + 1, i[..., 1]]
    g01, g11 = grid[i[..., 0], i[..., 1] + 1], grid[i[..., 0] + 1, i[..., 1] + 1]
    if grid.ndim == 2:
        fx, fy = f[..., 0], f[..., 1]
    else:
        fx, fy = f[..., :1], f[..., 1:]
    return (1 - fx) * (1 - fy) * g00 + fx * (1 - fy) * g10 + (1 - fx) * fy * g01 + fx * fy * g11


def decode_patch_positions(latents: jax.Array, probe: dict) -> jax.Array:
    """Patch soft-argmax probe for grid latents (..., P·D) -> (..., 2): a small per-patch MLP gives an
    "agent here" score and an offset within the patch; position = Σ_p softmax(score)_p (centre_p + offset_p).
    Fitted on ground truth (evaluation-only diagnostic), see scripts/grid_planning.fit_position_probe."""
    P, half = probe["centre"].shape[0], probe["half"]
    z = latents.reshape(*latents.shape[:-1], P, -1)
    o = jnp.tanh(z @ probe["h1"] + probe["b1"]) @ probe["h2"] + probe["b2"]  # (..., P, 3)
    w = jax.nn.softmax(o[..., 0], axis=-1)
    return jnp.einsum("...p,...pk->...k", w, probe["centre"] + half * jnp.tanh(o[..., 1:]))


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
        if mazes:  # procedural-maze diagnostics (module docstring)
            r, step_len = env_params.r_agent, env_params.v_max * env_params.dt
            self._bfs_m = 2  # as m4.true_steps (probes.distance.step_lattice default)
            bfs_c = step_len / self._bfs_m
            bfs_xs, bfs_P = lattice_points(r, bfs_c)
            bfs_off = lattice_offsets(self._bfs_m)
            bfs_P = jnp.asarray(bfs_P)

            def steps_field(env_state):  # (G, G) true steps to the goal, filled into walls (+ distance / step)
                can = maze_moves(bfs_P, env_state.walls, r, bfs_c, bfs_off)
                free = maze_free(bfs_P, env_state.walls, r)
                d_goal = jnp.sum((bfs_P - env_state.goal_pos) ** 2, -1) + jnp.where(free, 0.0, jnp.inf)
                src = jnp.stack(jnp.unravel_index(jnp.argmin(d_goal), d_goal.shape))
                dist = maze_bfs(can, bfs_off, src)
                filled, gap = fill_from_nearest(dist, jnp.isfinite(dist), bfs_P)
                return filled + gap / step_len

            x0b = float(bfs_xs[0])

            def steps_cost(latents, actions, goal):
                p = decode_patch_positions(latents, goal["probe"])  # (H, 2)
                return step_cost(bilinear(goal["field"], x0b, bfs_c, p))

            self._steps_field, self.steps_cost = steps_field, steps_cost
            modes = (*modes, "probe_steps")
            if distance_head is not None:
                phi_c = step_len  # φ lattice at one step: (1 − 2r) / step + 1 = 19² frames per episode
                phi_xs, phi_P = lattice_points(r, phi_c)
                phi_P = jnp.asarray(phi_P)
                G = len(phi_xs)
                x0p = float(phi_xs[0])

                def phi_field(state, head_state, env_state):  # (G, G, m) φ of this maze at every lattice cell
                    frames = jax.vmap(lambda q: render(env_state.replace(agent_pos=q, agent_vel=jnp.zeros(2)),
                                                       env_params))(phi_P.reshape(-1, 2))  # (G², S, S, 3)
                    z = jax.lax.map(lambda f: encode(state, f), frames, batch_size=64)  # (G², P·D)
                    phi = nnx.merge(head_graphdef, head_state)(z).reshape(G, G, -1)
                    return fill_from_nearest(phi, maze_free(phi_P, env_state.walls, r), phi_P)[0]

                def phi_cost(positions, actions, goal):
                    h = nnx.merge(head_graphdef, goal["head"])
                    return step_cost(h.distance(bilinear(goal["grid"], x0p, phi_c, positions), goal["phi"]))

                self._phi_field, self.phi_cost = phi_field, phi_cost
                modes = (*modes, "true_head")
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

    def plan_inputs(self, mode: Mode, state, probe, env_state, s, z, z_goal, head_state=None, extra=None):
        """(rollout_fn, cost_fn, model, start, goal) for one planning call. `extra`: per-episode
        precomputation (episode_setup)."""
        start = (s, z) if self.belief else z
        if mode == "true_head":
            phi_goal = nnx.merge(self.head_graphdef, head_state)(z_goal)
            return (self.true_rollout, self.phi_cost, None, (env_state.agent_pos, env_state.walls),
                    {"grid": extra["grid"], "phi": phi_goal, "head": head_state})
        if mode == "probe_steps":
            return self.model_rollout, self.steps_cost, state, start, {"probe": probe, "field": extra["field"]}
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

    def episode_setup(self, mode: Mode, state, head_state, env_state) -> dict:
        """Once per episode (walls and goal are fixed within an episode)."""
        if mode == "true_head":
            return {"grid": self._phi_field(state, head_state, env_state)}
        if mode == "probe_steps":
            return {"field": self._steps_field(env_state)}
        return {}

    def _episode(self, mode: Mode, key, state, probe, head_state):
        k_reset, k_loop = jax.random.split(key)
        env_state, obs = reset(k_reset, self.env_params)
        extra = self.episode_setup(mode, state, head_state, env_state)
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
            rf, cf, model, start, goal = self.plan_inputs(mode, state, probe, env_state, s, z, z_goal, head_state, extra)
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
        if mode in ("distance", "true_distance", "true_head") and self.head_state is None:
            raise ValueError(f"mode {mode!r} needs PlanningSuite(..., distance_head=head)")
        if mode in ("probe", "true_distance"):
            raise NotImplementedError("run_keys supports latent, true, distance, true_head and probe_steps modes")
        if mode == "probe_steps" and probe is None:
            raise ValueError("mode 'probe_steps' needs a patch position probe (see decode_patch_positions)")
        if mode not in self._run_keys:
            raise ValueError(f"mode {mode!r} is not available for these env params / this suite")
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
