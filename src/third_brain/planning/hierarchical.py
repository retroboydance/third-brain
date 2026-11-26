"""Two-level MPC on the patch grid (theory-notes §15).

Every top-level plan (each `hi_every` low-level plans):
    1. hi_space = "actions" (default): CEM over H_hi·Δ primitive actions (same correlated noise as the low
       level), encoded chunk by chunk into codes and rolled out by the top level (Δ env steps per jump).
       Every code then comes from a plausible action chunk. hi_space = "codes": CEM directly over H_hi
       codes c ∈ [−b, b]^m; measured 2026-11-26, random N(0, I) codes put 29–46% of decoded subgoals inside
       walls vs 4–17% for codes of real chunks (Hi-LeWM's support mismatch), so "codes" is kept only to
       reproduce the first runs. In code space the cost is
       learned step distance to the goal (step_cost on the head's d) + α · mean max(0, |c| − τ)
       (the norm penalty keeps codes where SIGReg put the real ones, so the planner can't pick codes
       that make the top model hallucinate: ID-WM's guard against exploitation).
    2. Subgoal = the predicted latent after jump `subgoal_index` + 1 (HWM: the first jump).
       If the goal is already within `near_goal` steps (head distance), the subgoal is the goal itself.
       conf_weight: the subgoal term is weighted by the top level's confidence in that jump,
       w_sub = 2 v_ref / (v_ref + v), v = predicted variance (mean of exp(log σ²)) over its `var_topk` most
       uncertain patches: 1 for a typical subgoal, → 2 if confident, → 0 if doubtful (the goal term takes over).
       Inverse-variance weighting, as in a Kalman update; both terms are in steps.
Every low-level plan (each `replan_every` env steps):
    3. CEM over primitive actions, rolled out by the grid world model; cost = step_cost(d to subgoal)
       + w_goal · step_cost(d to goal).
Both plans are warm-started from the previous ones (shifted).

Everything runs in JAX: lax.scan over top-level plans, inside it over low-level plans, inside it over
env steps; vmap over episodes. Same episodes as PlanningSuite.run_keys for the same keys.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import jax
import jax.numpy as jnp
from flax import nnx

from third_brain.env import EnvParams, goal_observation, reset, step
from third_brain.planning.cem import CEMConfig, cem_plan
from third_brain.planning.latent import step_cost


@dataclasses.dataclass(frozen=True)
class HierConfig:
    lo: CEMConfig = CEMConfig(horizon=16)  # primitive actions
    hi: CEMConfig = CEMConfig(horizon=4, action_dim=8, action_low=-3.0, action_high=3.0, init_std=1.0,
                              noise_corr=0.0)  # macro-action codes (N(0, I) after SIGReg)
    replan_every: int = 4  # env steps per low-level plan
    hi_every: int = 2  # low-level plans per top-level plan
    w_goal: float = 0.1  # weight on the final goal in the low-level cost
    code_tau: float = 2.0
    code_alpha: float = 1.0
    near_goal: float = 12.0  # head distance (steps) below which the subgoal is the goal (top level bypassed)
    subgoal_index: int = 0
    hi_space: str = "actions"  # "actions": search action chunks (hi CEM: action_dim 2, horizon H_hi·Δ); "codes": search codes
    conf_weight: bool = False
    var_ref: float = 1.0  # typical v on real action chunks (scripts/hier_planning.py estimates it)
    var_topk: int = 4
    # Tracking the top level's plan (hi_space "actions" only; all off = the original planner, bit for bit):
    warm_from_top: bool = False  # start each low-level plan from the top plan's actions for those steps
    track: float = 0.0  # λ: + λ · mean ‖a − a_top‖² in the low-level cost (follow the top level's timing)
    no_goal_pull: bool = False  # w_goal = 0 while the top level is active (it already decides the route)
    record: bool = False  # also return the imagined routes (top: every jump; low: every chosen plan), for GIFs


class HierSuite:
    """Two-level planner. wm: GridWorldModel (low level), top: TopLevel, head: grid distance head."""

    def __init__(self, wm: Any, top: Any, head: Any, env_params: EnvParams, cfg: HierConfig, episode_len: int = 100):
        if cfg.hi_space == "codes" and cfg.hi.action_dim != top.macro_dim:
            raise ValueError(f"cfg.hi.action_dim = {cfg.hi.action_dim} but the top level's codes have {top.macro_dim}")
        if cfg.hi_space == "actions" and (cfg.hi.action_dim != cfg.lo.action_dim or cfg.hi.horizon % top.stride):
            raise ValueError("hi_space 'actions': cfg.hi must plan primitive actions over a multiple of Δ steps")
        tracking = cfg.warm_from_top or cfg.track > 0 or cfg.no_goal_pull
        if tracking and cfg.hi_space != "actions":
            raise ValueError("warm_from_top / track / no_goal_pull need hi_space 'actions' (the top plan's actions)")
        if cfg.hi_space not in ("actions", "codes"):
            raise ValueError(f"hi_space must be 'actions' or 'codes', got {cfg.hi_space!r}")
        if not 1 <= cfg.replan_every <= cfg.lo.horizon:
            raise ValueError("replan_every must be in [1, lo.horizon]")
        self.cfg, self.env_params = cfg, env_params
        self.g_wm, self.s_wm = nnx.split(wm)
        self.g_top, self.s_top = nnx.split(top)
        self.g_head, self.s_head = nnx.split(head)
        env_steps_per_hi = cfg.replan_every * cfg.hi_every
        self.n_hi = -(-episode_len // env_steps_per_hi)  # ceil
        self.T = self.n_hi * env_steps_per_hi
        self.hi_shift = env_steps_per_hi // top.stride  # whole jumps elapsed between top-level plans (warm start)
        g_wm, g_top, g_head = self.g_wm, self.g_top, self.g_head
        stride, actions_space = top.stride, cfg.hi_space == "actions"
        if actions_space:  # warm start shifts by the actions actually executed (not truncated to whole jumps)
            self.hi_shift = min(env_steps_per_hi, cfg.hi.horizon)

        def to_codes(s_top, plan):  # hi plan -> codes (H_hi, m)
            if not actions_space:
                return plan
            return nnx.merge(g_top, s_top).encode(plan.reshape(-1, stride, plan.shape[-1]))

        def encode(s_wm, obs):  # uint8 (S, S, 3) -> (P, D)
            return nnx.merge(g_wm, s_wm).encoder(obs.astype(jnp.float32) / 255.0)

        def embed(s_head, zf):  # (..., P·D) -> (..., m)
            return nnx.merge(g_head, s_head)(zf)

        def lo_rollout(models, z, actions):  # (P, D), (H, A) -> (H, P·D)
            dyn = nnx.merge(g_wm, models["wm"]).dynamics

            def body(x, a):
                mu, _ = dyn(x, a)
                return mu, mu
            return jax.lax.scan(body, z, actions)[1].reshape(actions.shape[0], -1)

        def hi_rollout(models, z, plan):  # (P, D), codes (H_hi, m) or actions (H_hi·Δ, A) -> (H_hi, P·D)
            codes = to_codes(models["top"], plan)
            return nnx.merge(g_top, models["top"]).rollout(z, codes).reshape(codes.shape[0], -1)

        def lo_cost(latents, actions, goal):
            h = nnx.merge(g_head, goal["head"])
            e = h(latents)  # (H, m)
            if not tracking:  # static: the original cost
                return (goal["w_sub"] * step_cost(h.distance(e, goal["phi_sub"])) +
                        cfg.w_goal * step_cost(h.distance(e, goal["phi"])))
            return (goal["w_sub"] * step_cost(h.distance(e, goal["phi_sub"])) +
                    goal["w_goal"] * step_cost(h.distance(e, goal["phi"])) +
                    goal["w_track"] * jnp.mean((actions - goal["ref"]) ** 2))

        def hi_cost(latents, plan, goal):
            h = nnx.merge(g_head, goal["head"])
            pen = 0.0 if actions_space else jnp.mean(jnp.maximum(0.0, jnp.abs(plan) - cfg.code_tau))
            return step_cost(h.distance(h(latents), goal["phi"])) + cfg.code_alpha * pen

        def episode(key, s_wm, s_top, s_head):
            params = env_params
            k_reset, k_loop = jax.random.split(key)
            env_state, obs = reset(k_reset, params)
            z = encode(s_wm, obs)  # (P, D)
            phi_goal = embed(s_head, encode(s_wm, goal_observation(env_state, params)).reshape(-1))
            models = {"wm": s_wm, "top": s_top}
            k = cfg.replan_every

            def act(carry, inp):
                env_state, z = carry
                a, kk = inp
                env_state, obs, info = step(kk, env_state, a, params)
                return (env_state, encode(s_wm, obs)), (env_state.agent_pos, info["success"])

            def lo_block(carry, key):
                env_state, z, lo_plan, phi_sub, w_sub = carry[:5]
                if tracking:  # static
                    key, j = key  # (key, index of this low-level plan within the top-level plan)
                    top_plan, active = carry[5], carry[6]
                    padded = jnp.concatenate([top_plan, jnp.zeros((cfg.lo.horizon, top_plan.shape[-1]))])
                    ref = jax.lax.dynamic_slice(padded, (j * k, 0), (cfg.lo.horizon, top_plan.shape[-1]))  # (H_lo, A)
                k_plan, k_steps = jax.random.split(key)
                goal = {"phi_sub": phi_sub, "phi": phi_goal, "head": s_head, "w_sub": w_sub}
                init = lo_plan
                if tracking:
                    goal.update(ref=ref, w_track=jnp.where(active, cfg.track, 0.0),
                                w_goal=jnp.where(active & cfg.no_goal_pull, 0.0, cfg.w_goal))
                    if cfg.warm_from_top:
                        init = jnp.where(active, ref, lo_plan)
                actions, _ = cem_plan(k_plan, cfg.lo, lo_rollout, lo_cost, models, z, goal, init)  # (H_lo, A)
                z_plan = z
                (env_state, z), out = jax.lax.scan(act, (env_state, z), (actions[:k], jax.random.split(k_steps, k)))
                lo_plan_next = jnp.concatenate([actions[k:], jnp.zeros_like(actions[:k])])
                if cfg.record:  # static
                    out = (*out, lo_rollout(models, z_plan, actions))  # (H_lo, P·D): what it imagined when planning
                return (env_state, z, lo_plan_next, phi_sub, w_sub, *carry[5:]), out

            def hi_block(carry, key):
                env_state, z, lo_plan, hi_plan = carry
                k_hi, k_lo = jax.random.split(key)
                plan, _ = cem_plan(k_hi, cfg.hi, hi_rollout, hi_cost, models, z, {"phi": phi_goal, "head": s_head},
                                   hi_plan)  # codes (H_hi, m) or actions (H_hi·Δ, A)
                codes = to_codes(s_top, plan)  # (H_hi, m)
                traj = hi_rollout(models, z, plan)  # (H_hi, P·D)
                sub = traj[cfg.subgoal_index]
                top_m = nnx.merge(g_top, s_top)
                z_prev = z if cfg.subgoal_index == 0 else traj[cfg.subgoal_index - 1].reshape(z.shape)
                _, lv = top_m(z_prev, codes[cfg.subgoal_index])  # (P, D)
                v = jnp.mean(jax.lax.top_k(jnp.exp(lv).mean(-1), cfg.var_topk)[0])  # most uncertain patches
                d_now = nnx.merge(g_head, s_head).distance(embed(s_head, z.reshape(-1)), phi_goal)
                bypass = d_now < cfg.near_goal
                phi_sub = jnp.where(bypass, phi_goal, embed(s_head, sub))
                w_sub = (2 * cfg.var_ref / (cfg.var_ref + v)) if cfg.conf_weight else jnp.float32(1.0)
                w_sub = jnp.where(bypass, 1.0, w_sub)
                lo_keys = jax.random.split(k_lo, cfg.hi_every)
                if tracking:  # static: hand the top plan (and whether the top level is active) to the low level
                    lo_carry = (env_state, z, lo_plan, phi_sub, w_sub, plan, ~bypass)
                    lo_xs = (lo_keys, jnp.arange(cfg.hi_every))
                else:
                    lo_carry, lo_xs = (env_state, z, lo_plan, phi_sub, w_sub), lo_keys
                lo_res, lo_out = jax.lax.scan(lo_block, lo_carry, lo_xs)
                env_state, z, lo_plan = lo_res[:3]
                pos, succ = lo_out[0], lo_out[1]
                rec = (traj, lo_out[2]) if cfg.record else ()
                s = self.hi_shift
                hi_plan = jnp.concatenate([plan[s:], jnp.zeros_like(plan[:s])]) if s else plan
                return (env_state, z, lo_plan, hi_plan), (pos.reshape(-1, 2), succ.reshape(-1), sub, bypass, d_now, v,
                                                          w_sub, *rec)

            lo0 = jnp.zeros((cfg.lo.horizon, cfg.lo.action_dim))
            hi0 = jnp.zeros((cfg.hi.horizon, cfg.hi.action_dim))
            start_pos = env_state.agent_pos
            (_, _, _, _), outs = jax.lax.scan(hi_block, (env_state, z, lo0, hi0), jax.random.split(k_loop, self.n_hi))
            pos, succ, subs, bypass, d_now, sub_var, w_subs = outs[:7]
            extra = {"hi_route": outs[7], "lo_route": outs[8]} if cfg.record else {}  # (n_hi, H_hi, ·), (n_hi, hi_every, H_lo, ·)
            return {"pos": jnp.concatenate([start_pos[None], pos.reshape(-1, 2)]),  # (T+1, 2)
                    "goal": env_state.goal_pos, "success": succ.reshape(-1),  # (T,)
                    "start_dist": jnp.linalg.norm(start_pos - env_state.goal_pos), "walls": env_state.walls,
                    "subgoals": subs, "bypass": bypass, "head_dist": d_now,  # (n_hi, P·D), (n_hi,), (n_hi,)
                    "sub_var": sub_var, "w_sub": w_subs, **extra}  # (n_hi,), (n_hi,)

        self._episodes = jax.jit(lambda keys, a, b, c: jax.vmap(lambda kk: episode(kk, a, b, c))(keys))

    def run_keys(self, keys: jax.Array) -> dict:
        """Episodes for explicit keys (same episodes as PlanningSuite.run_keys with these keys)."""
        return self._episodes(keys, self.s_wm, self.s_top, self.s_head)
