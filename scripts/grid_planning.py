"""§13 step 3: plan on held-out procedural mazes with the grid world model and a step-distance cost.

    uv run python scripts/grid_planning.py <grid-wm run>                         # train the head, then plan
    uv run python scripts/grid_planning.py <grid-wm run> --head <earlier folder> # reuse its head, plan only
    uv run python scripts/grid_planning.py <grid-wm run> --horizons 16 32 64 --modes distance latent

Diagnostics (which component limits planning? docs/long-horizon-failures.md §2), with an earlier head:

    uv run python scripts/grid_planning.py <grid-wm run> --head <folder> --modes true_head probe_steps --no-oracle

  true_head    TRUE dynamics + the LEARNED head (φ of true positions, from rendered frames of the episode's maze)
  probe_steps  LEARNED dynamics + the TRUE step distance (imagined latents -> position by a patch probe fitted
               on training mazes -> BFS steps to the goal on the episode's maze). The probe's own error is
               reported (held-out real latents and imagined ones) so its noise can be told apart from the model's.

1. Distance head (theory-notes §11) on the frozen grid latents: φ = small transformer over the 64
   patch latents, mean-pooled, MLP; d = ‖φ(x) − φ(y)‖. Trained as avenue A: d ≤ 1 on observed steps
   (dual ascent on μ), random pairs within an episode pushed apart. No layout conditioning: the
   grid itself carries the walls (step 1).
2. Head check on held-out mazes: Spearman ρ between d and the true step count (BFS) for random
   pairs within an episode.
3. MPC with PlanningSuite, exactly as scripts/m4_planning.py (same episodes: seed 1, held-out
   bank maze_seed = 1, goals "any", T = 100, CEM 256 / 32 / 5, replan every --replan-every steps), with the
   grid model behind a thin adapter (.encoder -> flattened grid, .predictor -> μ of the dynamics).
   The true-dynamics oracle runs on the same episodes. Earlier best on these episodes (whole-frame
   models + layout heads): P0 0.41–0.45, P3 + innovation 0.45–0.49; oracle 0.74 / 0.82 / 0.84
   at H = 32 / 64 / 96.
"""

from __future__ import annotations

import dataclasses
import datetime
import json
import pathlib
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax
import orbax.checkpoint as ocp
import tyro
from flax import nnx

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import grid_world_model as gw  # noqa: E402
import m4_planning as m4  # noqa: E402
from third_brain.data import default_policy, rollout_batch  # noqa: E402
from third_brain.env import stage2  # noqa: E402
from third_brain.losses.distance import distance_loss_from_embeddings  # noqa: E402
from third_brain.models.distance import pair_distance  # noqa: E402
from third_brain.models.propagation import GridPropagationHead  # noqa: E402
from third_brain.models.patch import Block  # noqa: E402
from third_brain.planning import CEMConfig  # noqa: E402
from third_brain.planning.latent import PlanningSuite  # noqa: E402


@dataclasses.dataclass(frozen=True)
class Args:
    run: tyro.conf.Positional[pathlib.Path]  # scripts/grid_world_model.py output
    head: pathlib.Path | None = None  # earlier grid-planning folder: reuse its head
    # head training (as scripts/train_distance.py)
    head_steps: int = 3000
    batch_episodes: int = 8
    seq_len: int = 256  # long episodes: random pairs must span the maze (32 learned only local distances, §13)
    n_pairs: int = 1024
    head_remat: bool = True  # recompute head activations in the backward pass (GPU memory)
    imag_steps: int = 8  # also train on world-model imagination: K open-loop steps from a random start (0 = off)
    lr: float = 1e-3
    mu_init: float = 10.0
    mu_step: float = 100.0
    tol: float = 1e-3
    out_dim: int = 64
    head_width: int = 96
    head_depth: int = 2
    head_seed: int = 0
    head_arch: str = "transformer"  # or "mlp": an MLP on the flattened grid (much cheaper per step)
    head_hidden: int = 512  # mlp width
    prop_feat: int = 16  # head_arch="prop": features per patch
    prop_consist: float = 1.0  # head_arch="prop": weight pulling each frame's step costs to its maze's mean
    prop_locate: float = 1.0  # head_arch="prop": weight of the locator hint (the agent = what differs from the maze mean)
    prop_all: float = 0.0  # head_arch="prop": also push apart ALL patch pairs of each maze metric (walls -> costlier than any detour)
    prop_consist_log: bool = False  # head_arch="prop": consistency on log costs (relative), so it doesn't brake big wall costs
    imag_real_edges: bool = True  # the 'imagined ≈ real' edges (k-step imagination vs the real frame); off: only imagined steps
    cache_episodes: int = 0  # > 0: encode this many training episodes once and sample from them (no rendering per step)
    check_every: int = 0  # > 0: run the whole-maze head test every this many steps (logged)
    # Stitching (docs: theory-notes §11, QRL): episodes in groups of stitch_k per maze, "push apart" pairs drawn
    # across the walks of a maze, so the max-subject-to-≤1-per-step objective learns shortest paths through the
    # union of the walks, longer than any single walk travels. Needs cache_episodes (a multiple of stitch_k).
    stitch_k: int = 0  # 0 = off (pairs within one episode, as before)
    cache_refresh: int = 0  # > 0: rebuild the cache with fresh mazes every this many steps (maze diversity)
    head_data_rho: float | None = None  # head-data policy (OU); None = the world model's data policy
    head_data_sigma: float | None = None
    # planning (as scripts/m4_planning.py)
    horizons: tuple[int, ...] = (16, 32, 64)
    modes: tuple[str, ...] = ("distance",)  # also: latent, true_head, probe_steps (diagnostics)
    probe_episodes: int = 64  # probe_steps: training-maze episodes for the position probe
    probe_steps: int = 4000  # probe_steps: Adam steps for the patch position probe
    oracle: bool = True
    check_only: bool = False  # train / load the head, run the head checks, stop (no planning)
    episodes: int = 128
    chunk: int = 8  # episodes computed per batch (memory); the episodes themselves are generated in groups of 64
    group: int = 64  # as scripts/m4_planning.py's chunk: same group size = same episodes as the earlier runs
    replan_every: int = 1  # k > 1: execute k actions per plan (k× cheaper; leans on multi-step accuracy)
    episode_len: int = 100
    n_samples: int = 256
    n_elites: int = 32
    n_iters: int = 5
    seed: int = 1
    goal_mode: str = "any"
    maze_seed: int = 1
    goal_steps: tuple[int, int] | None = None  # stress set: only episodes whose shortest route is lo ≤ steps < hi
    out_root: pathlib.Path = pathlib.Path("experiments")


# ---------------------------------------------------------------- models

class GridDistanceHead(nnx.Module):
    """φ: flattened grid (..., P·D) -> (..., out_dim): tokens = linear(z_p) + position, transformer
    blocks, mean pool, 2-layer MLP. Symmetric ℓ2 distance (§11)."""

    asym = False
    layout_cond = False
    sequential = False  # planning: embed the H imagined grids one step at a time (memory: 21.5 GiB -> see decisions)

    def __init__(self, n_patches: int, latent_dim: int, out_dim: int = 64, width: int = 96, depth: int = 2,
                 heads: int = 4, *, rngs: nnx.Rngs):
        self.P, self.D, self.out_dim = n_patches, latent_dim, out_dim
        self.inp = nnx.Linear(latent_dim, width, rngs=rngs)
        self.pos = nnx.Param(0.02 * jax.random.normal(rngs.params(), (n_patches, width)))
        self.blocks = nnx.List([Block(width, heads, rngs=rngs) for _ in range(depth)])
        self.ln = nnx.LayerNorm(width, rngs=rngs)
        self.fc1 = nnx.Linear(width, 256, rngs=rngs)
        self.fc2 = nnx.Linear(256, out_dim, rngs=rngs)

    def __call__(self, z: jax.Array) -> jax.Array:
        if self.sequential and z.ndim >= 2:  # static: (H, ..., P·D) -> map over H
            return jax.lax.map(self._embed, z)
        return self._embed(z)

    def _embed(self, z: jax.Array) -> jax.Array:
        lead = z.shape[:-1]
        h = self.inp(z.reshape(-1, self.P, self.D)) + self.pos[...]  # (N, P, W)
        for blk in self.blocks:
            h = blk(h)
        h = self.ln(h).mean(1)  # (N, W)
        return self.fc2(nnx.gelu(self.fc1(h))).reshape(*lead, self.out_dim)

    def distance(self, ea: jax.Array, eb: jax.Array) -> jax.Array:
        return pair_distance(ea, eb)


class GridMLPHead(nnx.Module):
    """φ: flattened grid (..., P·D) -> (..., out_dim) by an MLP (GELU). Symmetric ℓ2 distance (§11)."""

    asym = False
    layout_cond = False
    sequential = False  # cheap enough to embed all H grids at once

    def __init__(self, in_dim: int, out_dim: int = 64, hidden: int = 512, depth: int = 2, *, rngs: nnx.Rngs):
        dims = (in_dim, *([hidden] * depth), out_dim)
        self.layers = nnx.List([nnx.Linear(a, b, rngs=rngs) for a, b in zip(dims[:-1], dims[1:])])
        self.out_dim = out_dim

    def __call__(self, z: jax.Array) -> jax.Array:
        h = z
        for i, lin in enumerate(self.layers):
            h = lin(h)
            if i < len(self.layers) - 1:
                h = nnx.gelu(h)
        return h

    def distance(self, ea: jax.Array, eb: jax.Array) -> jax.Array:
        return pair_distance(ea, eb)


def make_head(arch: str, P: int, D: int, out_dim: int, width: int, depth: int, hidden: int, seed: int = 0,
              prop_feat: int = 16):
    if arch == "prop":  # propagation head (theory-notes §16): learned shortest-path metric on the patch grid
        return GridPropagationHead(P, D, feat=prop_feat, hidden=width, rngs=nnx.Rngs(seed))
    if arch == "mlp":
        return GridMLPHead(P * D, out_dim, hidden, depth, rngs=nnx.Rngs(seed))
    return GridDistanceHead(P, D, out_dim, width, depth, rngs=nnx.Rngs(seed))


class FlatEncoder(nnx.Module):
    def __init__(self, enc):
        self.enc = enc

    def __call__(self, x):  # (..., 64, 64, 3) float -> (..., P·D)
        z = self.enc(x)
        return z.reshape(*z.shape[:-2], -1)


class GridAdapter(nnx.Module):
    """What PlanningSuite needs from a memoryless model: .encoder and .predictor(z, a)."""

    def __init__(self, wm):
        self.encoder = FlatEncoder(wm.encoder)
        self.dyn = wm.dynamics
        self.P, self.D = wm.encoder.n_patches, wm.encoder.latent_dim

    def predictor(self, z, a):
        mu, _ = self.dyn(z.reshape(*z.shape[:-1], self.P, self.D), a)
        return mu.reshape(z.shape)


def load_wm(run: pathlib.Path):
    cfg = json.loads((run / "config.json").read_text())
    defaults = {f.name: f.default for f in dataclasses.fields(gw.Args)}
    a = dataclasses.replace(gw.Args(), **{k: cfg.get(k, defaults[k]) for k in (*gw.MODEL_KEYS, "maze_layouts")})
    wm = gw.make_model(a)
    _, abstract = nnx.split(wm)
    nnx.update(wm, ocp.StandardCheckpointer().restore((run / "checkpoint").resolve(), abstract))
    return wm, a


# ---------------------------------------------------------------- head

def encode_cache(wm, params, args: Args):
    """Encode args.cache_episodes training episodes of seq_len steps once: z (E, T+1, P·D), actions (E, T, 2)."""
    policy = default_policy(params)
    enc = nnx.jit(lambda e, x: FlatEncoder(e)(x.astype(jnp.float32) / 255.0))
    zs, acts = [], []
    for i in range(0, args.cache_episodes, 8):
        obs, act, _ = rollout_batch(jax.random.key(20_000 + i), params, policy, args.seq_len, 8)
        zs.append(jnp.stack([enc(wm.encoder, obs[j]) for j in range(obs.shape[0])]))
        acts.append(act)
    print(f"cached {args.cache_episodes} episodes × {args.seq_len + 1} frames", flush=True)
    return jnp.concatenate(zs)[: args.cache_episodes], jnp.concatenate(acts)[: args.cache_episodes]


def rollout_in_maze(key, params, policy, T: int, walls):
    """One episode of the data policy in a given maze (walls (S, 4)): as data.rollout, with the layout fixed."""
    from third_brain.env import EnvState, render, step
    from third_brain.env.core import sample_free_position
    k_pos, k_goal, k_pol, k_loop = jax.random.split(key, 4)
    st = EnvState(agent_pos=sample_free_position(k_pos, params, walls=walls), agent_vel=jnp.zeros(2, jnp.float32),
                  goal_pos=sample_free_position(k_goal, params, walls=walls), t=jnp.array(0, jnp.int32), walls=walls)
    obs0 = render(st, params)

    def body(c, k):
        state, carry, obs = c
        k_act, k_step = jax.random.split(k)
        action, carry = policy.act(k_act, carry, obs, state)
        state, obs, _ = step(k_step, state, action, params)
        return (state, carry, obs), (obs, action)

    _, (obs, actions) = jax.lax.scan(body, (st, policy.init(k_pol), obs0), jax.random.split(k_loop, T))
    return jnp.concatenate([obs0[None], obs]), actions  # (T+1, S, S, 3), (T, 2)


def head_policy(params, args: Args):
    pol = default_policy(params)
    if args.head_data_rho is not None:
        pol = dataclasses.replace(pol, rho=args.head_data_rho)
    if args.head_data_sigma is not None:
        pol = dataclasses.replace(pol, sigma=args.head_data_sigma)
    return pol


def encode_cache_groups(wm, params, args: Args, seed: int = 0):
    """cache_episodes / stitch_k mazes × stitch_k walks each (episode e belongs to maze e // stitch_k)."""
    from third_brain.env.core import episode_walls
    K, G = args.stitch_k, args.cache_episodes // args.stitch_k
    policy = head_policy(params, args)
    gen = jax.jit(lambda kk, w: jax.vmap(lambda k: rollout_in_maze(k, params, policy, args.seq_len, w))(
        jax.random.split(kk, K)))
    enc = nnx.jit(lambda e, x: FlatEncoder(e)(x.astype(jnp.float32) / 255.0))
    zs, acts = [], []
    for g in range(G):
        kg = jax.random.fold_in(jax.random.key(40_000 + seed), g)
        walls = episode_walls(jax.random.fold_in(kg, 1), params)
        obs, act = gen(jax.random.fold_in(kg, 2), walls)  # (K, T+1, S, S, 3), (K, T, 2)
        zs.append(jnp.stack([enc(wm.encoder, obs[j]) for j in range(K)]))
        acts.append(act)
    print(f"cached {G} mazes × {K} walks × {args.seq_len + 1} frames (seed {seed})", flush=True)
    return jnp.concatenate(zs), jnp.concatenate(acts)


def train_head(wm, params, args: Args, log, p_check=None):
    P, D = wm.encoder.n_patches, wm.encoder.latent_dim
    head = make_head(args.head_arch, P, D, args.out_dim, args.head_width, args.head_depth, args.head_hidden, args.head_seed,
                     args.prop_feat)
    S_K = args.stitch_k
    if S_K:
        if args.cache_episodes <= 0 or args.cache_episodes % S_K or args.batch_episodes % S_K:
            raise SystemExit("stitch_k needs cache_episodes and batch_episodes that are multiples of it")
        cache = encode_cache_groups(wm, params, args, 0)
    else:
        cache = encode_cache(wm, params, args) if args.cache_episodes > 0 else (jnp.zeros((1, 1, 1)), jnp.zeros((1, 1, 2)))
    sched = optax.warmup_cosine_decay_schedule(0.0, args.lr, max(args.head_steps // 20, 1), args.head_steps, args.lr / 100)
    opt = nnx.Optimizer(head, optax.adam(sched), wrt=nnx.Param)
    policy = default_policy(params)
    B, T = args.batch_episodes, args.seq_len
    enc = FlatEncoder(wm.encoder)

    adapter = GridAdapter(wm)
    K = args.imag_steps

    @nnx.jit
    def step(head, opt, enc, adapter, mu, key, cache_z, cache_a):
        k_data, k_e, k_t, k_s, k_r = jax.random.split(key, 5)
        if args.cache_episodes > 0:  # static
            if S_K:  # static: B // K whole mazes, all K walks of each
                gsel = jax.random.randint(k_data, (B // S_K,), 0, cache_z.shape[0] // S_K)
                pick = (gsel[:, None] * S_K + jnp.arange(S_K)[None]).reshape(-1)  # (B,)
            else:
                pick = jax.random.randint(k_data, (B,), 0, cache_z.shape[0])
            z, act = cache_z[pick], cache_a[pick]  # (B, T+1, P·D), (B, T, 2)
        else:
            obs, act, _ = rollout_batch(k_data, params, policy, T, B)  # (B, T+1, 64, 64, 3), (B, T, 2)
            z = jax.lax.stop_gradient(enc(obs.astype(jnp.float32) / 255.0))  # (B, T+1, P·D): frozen
        z_t, z_next = z[:, :-1].reshape(B * T, -1), z[:, 1:].reshape(B * T, -1)
        flat = z.reshape(B * (T + 1), -1)
        if S_K:  # static: stitched pairs, two walks (possibly the same) of one maze
            e1 = jax.random.randint(k_e, (args.n_pairs,), 0, B)
            e2 = (e1 // S_K) * S_K + jax.random.randint(jax.random.fold_in(k_e, 1), (args.n_pairs,), 0, S_K)
            tt = jax.random.randint(k_t, (args.n_pairs, 2), 0, T + 1)
            idx = jnp.stack([e1 * (T + 1) + tt[:, 0], e2 * (T + 1) + tt[:, 1]], -1)
        else:
            ep = jax.random.randint(k_e, (args.n_pairs, 1), 0, B)  # pairs within an episode (one maze)
            idx = ep * (T + 1) + jax.random.randint(k_t, (args.n_pairs, 2), 0, T + 1)
        a_list, b_list = [z_t], [z_next]  # "at most one step apart"
        GS = S_K if S_K else 1  # episodes per maze in the batch
        g_e = [jnp.repeat(jnp.arange(B) // GS, T)]  # maze of each edge / pair (prop head: one metric per maze)
        if getattr(head, "asym", False):  # static: a directed head needs the reverse edges too (moves are reversible)
            a_list, b_list, g_e = [z_t, z_next], [z_next, z_t], g_e * 2
        pa, pb = [flat[idx[:, 0]]], [flat[idx[:, 1]]]  # "pushed apart"
        g_p = [idx[:, 0] // (T + 1) // GS]
        if K > 0:  # static: the world model's own imagination, as the planner will feed it
            s0 = jax.random.randint(k_s, (B,), 0, T - K + 1)  # (B,) start of each imagined segment
            zr = jax.vmap(lambda zz, s: jax.lax.dynamic_slice_in_dim(zz, s, K + 1))(z, s0)  # (B, K+1, P·D) real
            aa = jax.vmap(lambda x, s: jax.lax.dynamic_slice_in_dim(x, s, K))(act, s0)  # (B, K, 2)

            def imag(zc, a):
                zn = adapter.predictor(zc, a)
                return zn, zn

            _, zi = jax.lax.scan(imag, zr[:, 0], jnp.swapaxes(aa, 0, 1))  # (K, B, P·D)
            zi = jax.lax.stop_gradient(jnp.concatenate([zr[:, :1], jnp.swapaxes(zi, 0, 1)], 1))  # (B, K+1, P·D)
            a_list += [zi[:, :-1].reshape(B * K, -1), zi[:, 1:].reshape(B * K, -1)]  # imagined steps
            g_e += [jnp.repeat(jnp.arange(B) // GS, K)] * 2
            b_list += [zi[:, 1:].reshape(B * K, -1), zr[:, 1:].reshape(B * K, -1)]  # ... and imagined ≈ real
            if not args.imag_real_edges:  # static: drop "imagined ≈ real" (drifted imagination can cross a wall)
                a_list, b_list, g_e = a_list[:-1], b_list[:-1], g_e[:-1]
            r = jax.random.randint(k_r, (B, K + 1), 0, T + 1)  # random real frames of the same episode
            pa.append(zi.reshape(B * (K + 1), -1))
            pb.append(z[jnp.arange(B)[:, None], r].reshape(B * (K + 1), -1))
            g_p.append(jnp.repeat(jnp.arange(B) // GS, K + 1))
        e_a, e_b = jnp.concatenate(a_list), jnp.concatenate(b_list)
        p_a, p_b = jnp.concatenate(pa), jnp.concatenate(pb)

        emb = nnx.remat(lambda h, x: h(x)) if args.head_remat else (lambda h, x: h(x))

        def lossf(h):
            if not getattr(h, "maze_metric", False):  # static
                return distance_loss_from_embeddings(h.distance, emb(h, e_a), emb(h, e_b), emb(h, p_a), emb(h, p_b), mu)
            # prop head (§16): ONE metric per maze, so d is a quasimetric across all frames of that maze
            e_all = emb(h, flat)  # (B·(T+1), E) every real frame
            c = h.step_costs(e_all)  # (B·(T+1), 4, g, g)
            # locator hint, self-supervised: walls are static within a maze, so the patches whose latent differs
            # most from the maze's mean frame are where the agent is (latents only, no ground truth)
            zf = flat.reshape(B // GS, GS * (T + 1), h.P, -1)
            dev = jnp.linalg.norm(zf - zf.mean(1, keepdims=True), axis=-1).reshape(B * (T + 1), h.P)  # (N, P)
            target = jax.nn.softmax(dev / (0.1 * dev.max(-1, keepdims=True) + 1e-6), -1)
            locate = -jnp.mean(jnp.sum(target * jnp.log(h.locate(e_all) + 1e-9), -1))
            c = c.reshape(B // GS, GS * (T + 1), *c.shape[1:])
            c_maze = c.mean(1)  # (B/GS, 4, g, g)
            if args.prop_consist_log:  # static: relative wobble, so large (wall) costs aren't penalised for their size
                lc = jnp.log(c)
                consist = jnp.mean((lc - lc.mean(1, keepdims=True)) ** 2)
            else:
                consist = jnp.mean((c - c_maze[:, None]) ** 2)
            m = h.metric(c_maze)  # (B/GS, P, P)
            ge, gp = jnp.concatenate(g_e), jnp.concatenate(g_p)
            d_edge = h.distance_from_metric(m[ge], emb(h, e_a), emb(h, e_b))
            d_pair = h.distance_from_metric(m[gp], emb(h, p_a), emb(h, p_b))
            penalty = jnp.mean(jax.nn.relu(d_edge - 1.0) ** 2)
            # all-pairs push (§16): sampled pairs only raise a wall's cost until it equals the detour THEY need;
            # pushing every patch pair raises it until no route in the maze uses it. Observed crossings stay ≤ 1.
            m_all = jnp.mean(m)
            loss = (-jnp.mean(d_pair) - args.prop_all * m_all + mu * penalty + args.prop_consist * consist
                    + args.prop_locate * locate)
            return loss, {"penalty": penalty, "pair_d": jnp.mean(d_pair), "edge_max": jnp.max(d_edge),
                          "edge_q99": jnp.quantile(d_edge, 0.99), "consist": consist, "locate": locate, "m_all": m_all,
                          "cost_mean": jnp.mean(c_maze)}

        (loss, aux), grads = nnx.value_and_grad(lossf, has_aux=True)(head)
        opt.update(head, grads)
        return loss, aux

    mu = jnp.asarray(args.mu_init)
    key, t0 = jax.random.key(10_000 + args.head_seed), time.perf_counter()
    for i in range(args.head_steps):
        if S_K and args.cache_refresh and i > 0 and i % args.cache_refresh == 0:
            cache = encode_cache_groups(wm, params, args, i)
        loss, aux = step(head, opt, enc, adapter, mu, jax.random.fold_in(key, i), *cache)
        mu = jnp.maximum(mu + args.mu_step * (aux["penalty"] - args.tol), 0.0)  # dual ascent
        if i % 100 == 0 or i == args.head_steps - 1:
            row = {"kind": "head", "step": i, "loss": float(loss), "mu": float(mu),
                   **{k: float(v) for k, v in aux.items()}, "seconds": time.perf_counter() - t0}
            log(row)
            print(f"head step {i}: pair d {row['pair_d']:.1f}, edge q99 {row['edge_q99']:.2f}, μ {row['mu']:.1f} "
                  f"({row['seconds']:.0f}s)", flush=True)
        if args.check_every and p_check is not None and (i + 1) % args.check_every == 0:
            c = check_head_maze(wm, head, p_check)
            log({"kind": "head_maze_check", "step": i + 1, **c})
            print(f"  whole maze at step {i + 1}: ρ {c['head_rho_whole_maze']:.3f}, greedy {c['greedy_head']:.2f} "
                  f"(straight line {c['greedy_straight_line']:.2f})", flush=True)
    return head


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def fmt2(x) -> str:
    return "n/a" if x is None else f"{x:.2f}"


_head_dist = nnx.jit(lambda h, a, b: h.distance(jnp.asarray(a), jnp.asarray(b)))


def head_d(head, a, b) -> np.ndarray:
    """d(a → b) through the head's own distance (ℓ2 for the vector heads; the maze metric for the prop head,
    whose embeddings are locator logits + features, NOT a metric space: never take ℓ2 of them)."""
    return np.asarray(_head_dist(head, a, b))


def check_head(wm, head, params, n_ep: int = 32, per_ep: int = 16) -> dict:
    """ρ(d, true steps) on held-out mazes, pairs within an episode."""
    obs, _, gt = rollout_batch(jax.random.key(4242), params, default_policy(params), 64, n_ep)
    enc = nnx.jit(lambda e, x: FlatEncoder(e)(x.astype(jnp.float32) / 255.0))
    z = np.stack([np.asarray(enc(wm.encoder, obs[i])) for i in range(n_ep)])  # (n, T+1, P·D)
    rng = np.random.default_rng(0)
    i, j = rng.integers(0, obs.shape[1], (2, n_ep, per_ep))
    e = np.asarray(nnx.jit(lambda h, x: h(x))(head, jnp.asarray(z)))  # (n, T+1, m)
    ep = np.arange(n_ep)[:, None]
    d = head_d(head, e[ep, i], e[ep, j]).reshape(-1)
    pos = np.asarray(gt.agent_pos)
    walls = np.repeat(np.asarray(gt.walls[:, 0])[:, None], per_ep, 1).reshape(n_ep * per_ep, *gt.walls.shape[2:])
    steps = m4.true_steps(params, pos[ep, i].reshape(-1, 2), pos[ep, j].reshape(-1, 2), walls=walls)
    ok = np.isfinite(steps) & (steps >= 0)
    return {"head_rho_heldout": spearman(d[ok], steps[ok]), "head_pairs": int(ok.sum()),
            "head_d_per_true_step": float(np.median(d[ok & (steps > 0)] / steps[ok & (steps > 0)]))}


def check_head_imagined(wm, head, params, n: int = 24, T: int = 32) -> dict:
    """Does the head read imagined grids as well as real ones? Held-out random-walk episodes; goal =
    the real last frame; Spearman of d(· → goal) with the true step count, on real grids and on
    the world model's open-loop imagination of the same trajectory (true actions)."""
    obs, act, gt = rollout_batch(jax.random.key(99), params, default_policy(params), T, n)
    enc = nnx.jit(lambda e, x: FlatEncoder(e)(x.astype(jnp.float32) / 255.0))
    z = np.stack([np.asarray(enc(wm.encoder, obs[i])) for i in range(n)])  # (n, T+1, P·D)
    ad = GridAdapter(wm)
    pred = nnx.jit(lambda m, zz, aa: m.predictor(zz, aa))
    zi = [z[:, 0]]
    for k in range(T):
        zi.append(np.asarray(pred(ad, jnp.asarray(zi[-1]), act[:, k])))
    zi = np.stack(zi, 1)
    h = nnx.jit(lambda hh, x: hh(x))
    e_r, e_i = np.asarray(h(head, jnp.asarray(z))), np.asarray(h(head, jnp.asarray(zi)))
    d_r = head_d(head, e_r, e_r[:, -1:])
    d_i = head_d(head, e_i, e_r[:, -1:])
    pos, walls = np.asarray(gt.agent_pos), np.asarray(gt.walls[:, 0])
    steps = np.stack([m4.true_steps(params, pos[:, t], pos[:, -1], walls=walls) for t in range(T + 1)], 1)
    m = slice(1, T)
    return {"head_rho_real_traj": spearman(d_r[:, m].ravel(), steps[:, m].ravel()),
            "head_rho_imagined_traj": spearman(d_i[:, m].ravel(), steps[:, m].ravel())}


LONG_BINS = ((0, 4), (4, 8), (8, 12), (12, 16), (16, 20), (20, 24), (24, 28), (28, 32), (32, 40), (40, 48), (48, 64))


def check_head_long(wm, head, params, n_mazes: int = 6, seed: int = 500) -> dict:
    """Does the head's distance keep rising with the true route length? Every lattice position (spacing one
    step) of n_mazes held-out mazes against one goal each: mean head distance per true-steps bin, and Spearman ρ
    within 0–16 and 16+ steps. (2026-11-26: the within-episode head was flat beyond about 20 steps, ρ 0.14.)"""
    from scipy.stats import spearmanr
    from third_brain.env import goal_observation, render, reset
    from third_brain.env.dynamics import overlaps_wall
    enc = nnx.jit(lambda e, x: FlatEncoder(e)(x.astype(jnp.float32) / 255.0))
    emb = nnx.jit(lambda h, z: h(z))
    xs = np.arange(params.r_agent, 1 - params.r_agent + 1e-9, params.v_max * params.dt)
    Q = np.stack(np.meshgrid(xs, xs, indexing="ij"), -1).reshape(-1, 2).astype(np.float32)
    ds, ts = [], []
    for s in range(n_mazes):
        st, _ = reset(jax.random.key(seed + s), params)
        free = ~np.asarray(jax.vmap(lambda q: overlaps_wall(q, st.walls, params.r_agent))(jnp.asarray(Q)))
        frames = jax.vmap(lambda q: render(st.replace(agent_pos=q, agent_vel=jnp.zeros(2)), params))(jnp.asarray(Q[free]))
        e = emb(head, enc(wm.encoder, frames))
        eg = emb(head, enc(wm.encoder, goal_observation(st, params)[None]))[0]
        ds.append(np.asarray(head.distance(e, eg[None])))
        n = int(free.sum())
        ts.append(steps_to_go(params, Q[free][:, None, :], np.repeat(np.asarray(st.goal_pos)[None], n, 0),
                              np.repeat(np.asarray(st.walls)[None], n, 0))[:, 0])
    d, tt = np.concatenate(ds), np.concatenate(ts)
    out = {"long_bins": [f"{lo}-{hi}" for lo, hi in LONG_BINS], "long_head_d": [], "long_n": []}
    for lo, hi in LONG_BINS:
        m = (tt >= lo) & (tt < hi)
        out["long_head_d"].append(float(d[m].mean()) if m.any() else None)
        out["long_n"].append(int(m.sum()))
    near, far = tt < 16, tt >= 16
    out["long_rho_0_16"] = float(spearmanr(d[near], tt[near])[0])
    out["long_rho_16plus"] = float(spearmanr(d[far], tt[far])[0]) if far.sum() > 2 else None
    return out


def check_head_maze(wm, head, params, n_mazes: int = 3, goals: int = 4, starts: int = 10, seed: int = 0) -> dict:
    """The test that matters for planning: the whole maze. Agent on every free lattice cell of held-out
    mazes (real frames), Spearman of d(cell → goal) with BFS steps over all cells, and greedy descent on d
    from starts ≥ 8 steps away (budget 3× the shortest route) vs descending the straight-line distance."""
    from third_brain.env import EnvState, render, reset
    from third_brain.probes.distance import bfs_steps, greedy_descent, step_lattice

    emb = nnx.jit(lambda e, h, x: h(FlatEncoder(e)(x.astype(jnp.float32) / 255.0)))
    rng = np.random.default_rng(seed)
    rhos, ok_h, ok_e = [], [], []
    for m in range(n_mazes):
        st, _ = reset(jax.random.key(5000 + 100 * seed + m), params)
        act = tuple(tuple(map(float, r)) for r in np.asarray(st.walls) if r[0] > -5)
        lp = dataclasses.replace(params, walls=act, maze_segments=(), maze_masks=())
        xs, free, off, can = step_lattice(lp)
        cells = np.argwhere(free)
        pos = np.stack([xs[cells[:, 0]], xs[cells[:, 1]]], -1).astype(np.float32)
        frames = jax.vmap(lambda q: render(EnvState(agent_pos=q, agent_vel=jnp.zeros(2), goal_pos=jnp.zeros(2),
                                                    t=jnp.array(0), walls=st.walls), params))(jnp.asarray(pos))
        E = np.concatenate([np.asarray(emb(wm.encoder, head, frames[i:i + 256])) for i in range(0, len(frames), 256)])
        for _ in range(goals):
            gi = int(rng.integers(len(cells)))
            g = tuple(cells[gi])
            bfs = bfs_steps(free, off, can, g)
            d = np.full(free.shape, np.inf)
            d[tuple(cells.T)] = head_d(head, E, E[gi])
            eu = np.full(free.shape, np.inf)
            eu[tuple(cells.T)] = np.linalg.norm(pos - pos[gi], axis=-1)
            b = bfs[tuple(cells.T)]
            fin = np.isfinite(b)
            rhos.append(spearman(d[tuple(cells.T)][fin], b[fin]))
            for _ in range(starts):
                s0 = tuple(cells[rng.integers(len(cells))])
                if not np.isfinite(bfs[s0]) or bfs[s0] < 8:
                    continue
                ok_h.append(greedy_descent(d, free, off, can, s0, g, int(3 * bfs[s0])))
                ok_e.append(greedy_descent(eu, free, off, can, s0, g, int(3 * bfs[s0])))
    return {"head_rho_whole_maze": float(np.mean(rhos)), "greedy_head": float(np.mean(ok_h)),
            "greedy_straight_line": float(np.mean(ok_e)), "greedy_n": len(ok_h)}


# ---------------------------------------------------------------- planning cells

def fit_position_probe(wm, p_train, p_test, args: Args, T: int = 64, imag_k: int = 8) -> tuple[dict, dict]:
    """Patch soft-argmax probe, grid latents -> agent position (planning.latent.decode_patch_positions),
    fitted on training mazes (ground truth: an evaluation-only diagnostic, like m4's 'probe' oracle).
    A linear probe was too coarse on grid latents (held-out error 1.8 steps at best vs 0.06 for this one,
    2026-11-25). Reports the error in env steps on held-out real latents and on imagined ones (k
    open-loop steps with the true actions)."""
    import optax as ox

    from third_brain.planning.latent import decode_patch_positions

    enc = nnx.jit(lambda e, x: FlatEncoder(e)(x.astype(jnp.float32) / 255.0))

    def encoded(params, key, n):
        obs, act, gt = rollout_batch(key, params, default_policy(params), T, n)
        z = np.stack([np.asarray(enc(wm.encoder, obs[i])) for i in range(n)])  # (n, T+1, P·D)
        return z, np.asarray(act), np.asarray(gt.agent_pos)

    zs, ps = [], []
    for i in range(0, args.probe_episodes, 8):
        z, _, p = encoded(p_train, jax.random.key(30_000 + i), 8)
        zs.append(z.reshape(-1, z.shape[-1]))
        ps.append(p.reshape(-1, 2))
    Z, Y = jnp.asarray(np.concatenate(zs)), jnp.asarray(np.concatenate(ps))  # (N, P·D), (N, 2)
    P, D = wm.encoder.n_patches, wm.encoder.latent_dim
    g = int(round(P ** 0.5))
    rc = np.stack(np.meshgrid(np.arange(g), np.arange(g), indexing="ij"), -1).reshape(-1, 2)  # patch (row, col)
    centre = np.stack([(rc[:, 1] + 0.5) / g, 1 - (rc[:, 0] + 0.5) / g], -1).astype(np.float32)  # row 0 = top
    k1, k2 = jax.random.split(jax.random.key(args.head_seed + 7))
    probe = {"centre": jnp.asarray(centre), "half": jnp.float32(0.5 / g),
             "h1": 0.1 * jax.random.normal(k1, (D, 64)), "b1": jnp.zeros(64),
             "h2": 0.1 * jax.random.normal(k2, (64, 3)), "b2": jnp.zeros(3)}
    trainable = ("h1", "b1", "h2", "b2")
    opt = ox.adam(3e-3)
    th = {k: probe[k] for k in trainable}
    st = opt.init(th)

    @jax.jit
    def step(th, st, key):
        i = jax.random.choice(key, len(Z), (256,), replace=False)
        loss = lambda t: jnp.mean(jnp.sum((decode_patch_positions(Z[i], {**probe, **t}) - Y[i]) ** 2, -1))  # noqa: E731
        l, gr = jax.value_and_grad(loss)(th)
        u, st = opt.update(gr, st)
        return ox.apply_updates(th, u), st, l

    key = jax.random.key(args.head_seed + 8)
    for _ in range(args.probe_steps):
        key, k = jax.random.split(key)
        th, st, _ = step(th, st, k)
    probe = {**probe, **th}

    z, act, p = encoded(p_test, jax.random.key(31_000), 16)
    dec = jax.jit(lambda x: decode_patch_positions(x, probe))
    step_len = p_test.v_max * p_test.dt
    err = lambda a, b: float(np.linalg.norm(np.asarray(a) - b, axis=-1).mean() / step_len)  # noqa: E731
    stats = {"probe_err_real_steps": err(dec(jnp.asarray(z.reshape(-1, z.shape[-1]))), p.reshape(-1, 2))}
    ad, pred = GridAdapter(wm), nnx.jit(lambda m, zz, aa: m.predictor(zz, aa))
    starts = np.arange(0, T - imag_k, 8)
    zi = jnp.asarray(z[:, starts].reshape(-1, z.shape[-1]))
    for k in range(imag_k):
        zi = pred(ad, zi, jnp.asarray(act[:, starts + k].reshape(-1, 2)))
        if k + 1 in (1, imag_k):
            stats[f"probe_err_imagined_k{k + 1}_steps"] = err(dec(zi), p[:, starts + k + 1].reshape(-1, 2))
    return probe, stats


_FAR_KEYS: dict = {}


def steps_to_go(params, pos: np.ndarray, goals: np.ndarray, walls: np.ndarray) -> np.ndarray:
    """True maze steps from every visited position to the goal (BFS from the goal on the episode's lattice,
    as m4.true_steps; ground truth, evaluation only). pos (E, T+1, 2) -> (E, T+1)."""
    from third_brain.probes.distance import bfs_steps, nearest_cell, step_lattice
    out = np.zeros(pos.shape[:2])
    for e in range(pos.shape[0]):
        act = tuple(tuple(map(float, r)) for r in np.asarray(walls[e]) if r[0] > -5)
        lp = dataclasses.replace(params, walls=act, maze_segments=(), maze_masks=())
        key = ("maze", act)
        if key not in m4._LATTICES:
            m4._LATTICES[key] = step_lattice(lp)
        xs, free, offsets, can = m4._LATTICES[key]
        gi = np.argwhere(free)
        g0 = gi[np.argmin(((xs[gi] - goals[e]) ** 2).sum(-1))]  # nearest free cell to the goal
        d = bfs_steps(free, offsets, can, (int(g0[0]), int(g0[1])))
        ok = np.argwhere(np.isfinite(d))  # (K, 2) reachable cells
        cell = xs[ok]  # (K, 2) their positions [x, y]
        j = np.argmin(((pos[e][:, None, :] - cell[None]) ** 2).sum(-1), axis=1)  # nearest reachable cell
        out[e] = d[ok[j, 0], ok[j, 1]]
    return out


def progress_stats(params, o: dict) -> dict:
    """Progress along the route, per episode and on average: steps to go at the start, at the end and at best
    (closest the agent ever got), and the share of the route covered at best (1 − best / start)."""
    stg = steps_to_go(params, o["pos"], o["goal"], o["walls"])  # (E, T+1)
    start, final, best = stg[:, 0], stg[:, -1], stg.min(1)
    covered = np.clip(1 - best / np.maximum(start, 1), 0, 1)
    fin = lambda x: [float(v) if np.isfinite(v) else None for v in x]  # noqa: E731
    return {"steps_to_go_final_mean": float(np.nanmean(np.where(np.isfinite(final), final, np.nan))),
            "steps_to_go_best_mean": float(np.nanmean(np.where(np.isfinite(best), best, np.nan))),
            "route_covered_best_mean": float(np.nanmean(covered)),
            "steps_to_go_final": fin(final), "steps_to_go_best": fin(best)}


def wall_push_rate(pos: np.ndarray, walls: np.ndarray, success: np.ndarray, params) -> float:
    """Share of steps (before the goal is reached) on which the agent touches a wall and barely moves
    (< ¼ of a full step): pushing into a wall, e.g. cutting a corner. pos (E, T+1, 2), walls (E, S, 4),
    success (E, T). Ground truth: evaluation only."""
    from third_brain.env.dynamics import overlaps_wall
    step = params.v_max * params.dt
    moved = np.linalg.norm(pos[:, 1:] - pos[:, :-1], axis=-1)  # (E, T)
    touch = np.asarray(jax.vmap(jax.vmap(lambda p, w: overlaps_wall(p, w, params.r_agent + 0.005), in_axes=(0, None)))(
        jnp.asarray(pos[:, 1:]), jnp.asarray(walls)))  # (E, T)
    before = np.cumsum(success, axis=1) == 0  # steps before the first success
    return float(((moved < 0.25 * step) & touch & before).sum() / max(before.sum(), 1))


def episode_keys(args: Args, params=None) -> jax.Array:
    """The episode keys scripts/m4_planning.py uses (groups of `group`, each from fold_in(seed, start)).

    args.goal_steps = (lo, hi): instead, a stress set of episodes whose shortest route is lo ≤ steps < hi.
    Candidates are drawn in batches of 512 from a separate key stream and kept if their true step count
    (BFS, as in the evaluation) falls in range; ground truth only *selects* the test episodes. Needs the
    planner's env params (same reset), and is deterministic given (seed, goal_steps, params)."""
    gs = getattr(args, "goal_steps", None)
    if gs:
        if params is None:
            raise ValueError("goal_steps needs the env params")
        lo, hi = gs
        ck = (args.seed, lo, hi, args.episodes, hash(params))
        if ck not in _FAR_KEYS:
            from third_brain.env import reset
            reset_v = jax.jit(jax.vmap(lambda k: reset(jax.random.split(k)[0], params)[0]))
            base, got, n, i = jax.random.key(args.seed + 50_000), [], 0, 0
            while n < args.episodes:
                ks = jax.random.split(jax.random.fold_in(base, i), 512)
                i += 1
                st = reset_v(ks)
                steps = m4.true_steps(params, np.asarray(st.agent_pos), np.asarray(st.goal_pos), walls=np.asarray(st.walls))
                sel = np.where((steps >= lo) & (steps < hi))[0]
                got.append(ks[sel])
                n += len(sel)
                if i > 400:
                    raise SystemExit(f"only {n} episodes with {lo} ≤ steps < {hi} in {i * 512} candidates")
            _FAR_KEYS[ck] = jnp.concatenate(got)[: args.episodes]
            print(f"stress set: {args.episodes} episodes with {lo} ≤ true steps < {hi} ({i * 512} candidates drawn)",
                  flush=True)
        return _FAR_KEYS[ck]
    ks = [jax.random.split(jax.random.fold_in(jax.random.key(args.seed), i), min(args.group, args.episodes - i))
          for i in range(0, args.episodes, args.group)]
    return jnp.concatenate(ks)


def run_cell(suite, mode, args: Args, params, label: str = "", probe=None) -> dict:
    keys = episode_keys(args, params)
    chunks, t0 = [], time.perf_counter()
    for i in range(0, len(keys), args.chunk):
        o = suite.run_keys(mode, keys[i:i + args.chunk], probe if mode == "probe_steps" else None)
        chunks.append(jax.tree.map(np.asarray, o))
        done = min(i + args.chunk, len(keys))
        el = time.perf_counter() - t0
        print(f"  {label}: {done}/{len(keys)} episodes, {el / 60:.1f} min, about {el / done * (len(keys) - done) / 60:.0f} "
              f"min left (success so far {np.mean([c['success'].any(1).mean() for c in chunks]):.2f})", flush=True)
    o = {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
    s = m4.summarise(o, params.goal_radius)
    r = s["reached"]
    steps = m4.true_steps(params, o["pos"][:, 0], o["goal"], walls=o.get("walls"))
    by_steps = {f"{lo}-{hi}": float(r[(steps >= lo) & (steps < hi)].mean()) if ((steps >= lo) & (steps < hi)).any()
                else None for lo, hi in m4.STEP_BINS}
    push = wall_push_rate(o["pos"], o["walls"], o["success"], params) if params.maze_masks else None
    prog = progress_stats(params, o) if params.maze_masks else {}
    return {"success": float(r.mean()), "final_dist": float(s["final_dist"].mean()), "wall_push_rate": push, **prog,
            "success_by_true_steps": by_steps, "mean_true_steps": float(steps.mean()),
            "reached": r.astype(int).tolist(), "true_steps": np.asarray(steps).tolist()}  # per episode: paired tests


# ---------------------------------------------------------------- main

def main(args: Args) -> pathlib.Path:
    base = f"{datetime.date.today():%Y-%m-%d}-grid-planning"
    out, i = args.out_root / base, 2
    while out.exists():
        out, i = args.out_root / f"{base}-{i}", i + 1
    out.mkdir(parents=True)
    (out / "config.json").write_text(json.dumps({k: (str(v) if isinstance(v, pathlib.Path) else v)
                                                 for k, v in dataclasses.asdict(args).items()}, indent=2))
    log_f = (out / "metrics.jsonl").open("a")

    def log(row):
        log_f.write(json.dumps(row) + "\n")
        log_f.flush()

    wm, wa = load_wm(args.run)
    p_train = stage2(layout="procedural", maze_layouts=wa.maze_layouts, maze_seed=0)
    p_test = stage2(layout="procedural", maze_layouts=wa.maze_layouts, maze_seed=args.maze_seed)
    P, D = wm.encoder.n_patches, wm.encoder.latent_dim
    if args.head is None:
        head = train_head(wm, p_train, args, log, p_check=p_test)
        ckpt = ocp.StandardCheckpointer()
        ckpt.save((out / "head").resolve(), nnx.state(head))
        ckpt.wait_until_finished()
    else:
        hc = json.loads((args.head / "config.json").read_text())
        head = make_head(hc.get("head_arch", "transformer"), P, D, hc["out_dim"], hc["head_width"], hc["head_depth"],
                         hc.get("head_hidden", 512), 0, hc.get("prop_feat", 16))
        _, abstract = nnx.split(head)
        nnx.update(head, ocp.StandardCheckpointer().restore((args.head / "head").resolve(), abstract))
    hrow = {**check_head(wm, head, p_test), **check_head_imagined(wm, head, p_test), **check_head_maze(wm, head, p_test),
            **check_head_long(wm, head, p_test)}
    log({"kind": "head_check", **hrow})
    print(f"head on held-out mazes: ρ(d, true steps) = {hrow['head_rho_heldout']:.3f}; along trajectories: real grids "
          f"{hrow['head_rho_real_traj']:.3f}, imagined grids {hrow['head_rho_imagined_traj']:.3f}", flush=True)
    print(f"whole maze (real frames): ρ(d, BFS) = {hrow['head_rho_whole_maze']:.3f}; greedy descent from ≥ 8 steps "
          f"{hrow['greedy_head']:.2f} (straight line {hrow['greedy_straight_line']:.2f}, n = {hrow['greedy_n']})", flush=True)
    print("head d by true steps (held-out mazes): " + ", ".join(
        f"{b}: {v:.1f}" for b, v in zip(hrow["long_bins"], hrow["long_head_d"]) if v is not None) +
        f"; ρ within 0–16 {fmt2(hrow['long_rho_0_16'])}, 16+ {fmt2(hrow['long_rho_16plus'])}", flush=True)
    if args.check_only:
        (out / "README.md").write_text(
            "# Distance head check (held-out mazes)\n\n"
            f"Head: {'trained here' if args.head is None else f'from `{args.head}`'}"
            + (f"; stitched: {args.stitch_k} walks per maze, cache refreshed every {args.cache_refresh} steps, data OU "
               f"ρ {args.head_data_rho}, σ {args.head_data_sigma}" if args.stitch_k else "; pairs within one episode")
            + f".\n\nWhole maze ρ {hrow['head_rho_whole_maze']:.3f}, greedy {hrow['greedy_head']:.2f} (straight line "
            f"{hrow['greedy_straight_line']:.2f}).\n\n| true steps | " + " | ".join(hrow["long_bins"]) + " |\n|---|"
            + "---|" * len(hrow["long_bins"]) + "\n| head d | " + " | ".join(
                "–" if v is None else f"{v:.1f}" for v in hrow["long_head_d"]) + " |\n\n"
            f"Spearman ρ within 0–16 steps {fmt2(hrow['long_rho_0_16'])}, 16+ steps {fmt2(hrow['long_rho_16plus'])}.\n\n"
            "**Conclusion:** (to fill in)\n")
        return out
    unknown = set(args.modes) - {"distance", "latent", "true", "true_head", "probe_steps"}
    if unknown:
        raise SystemExit(f"unknown modes {sorted(unknown)}")
    probe, prow = None, {}
    if "probe_steps" in args.modes:
        probe, prow = fit_position_probe(wm, p_train, p_test, args)
        log({"kind": "probe_check", **prow})
        print(f"position probe: held-out error {prow['probe_err_real_steps']:.2f} steps on real latents, {prow['probe_err_imagined_k1_steps']:.2f} / {prow['probe_err_imagined_k8_steps']:.2f} on "
              "imagined (k = 1 / 8)", flush=True)

    plan_params = dataclasses.replace(p_test, goal_mode=args.goal_mode)
    head.sequential = isinstance(head, GridDistanceHead)
    adapter = GridAdapter(wm)
    rows = []
    for H in args.horizons:
        cem = CEMConfig(horizon=H, n_samples=args.n_samples, n_elites=args.n_elites, n_iters=args.n_iters)
        suite = PlanningSuite(adapter, plan_params, cem, episode_len=args.episode_len, replan_every=args.replan_every,
                              distance_head=head if {"distance", "true_head"} & set(args.modes) else None)
        for mode in ((*args.modes, "true") if args.oracle else args.modes):
            t0 = time.perf_counter()
            r = run_cell(suite, mode, args, plan_params, label=f"H={H} {mode}", probe=probe)
            row = {"kind": "plan", "model": "true" if mode == "true" else "grid", "mode": mode, "H": H, **r,
                   "dynamics": "true" if mode in ("true", "true_head") else "learned",
                   "cost": {"true": "straight line", "true_head": "learned head", "probe_steps": "true steps",
                            "distance": "learned head", "latent": "latent distance"}[mode],
                   "seconds": time.perf_counter() - t0}
            rows.append(row)
            log(row)
            print(f"H={H:3d} {mode:9s} success {r['success']:.3f}  final {r['final_dist']:.3f}  "
                  f"by true steps {r['success_by_true_steps']}  ({row['seconds']:.0f}s)", flush=True)
    log_f.close()
    write_readme(out, args, hrow, rows, prow)
    print(f"-> {out}")
    return out


def write_readme(out, args, hrow, rows, prow=None):
    bins = list(rows[0]["success_by_true_steps"]) if rows else []
    fmt = lambda v: "–" if v is None else f"{v:.2f}"  # noqa: E731
    table = "\n".join(f"| {r['H']} | {r['mode']} | {r['success']:.3f} | {r['final_dist']:.3f} | "
                      + " | ".join(fmt(r["success_by_true_steps"][b]) for b in bins) + " |" for r in rows)
    (out / "README.md").write_text(
        "# Planning on held-out mazes with the grid world model (§13 step 3)\n\n"
        f"World model: `{args.run}`. Head: {'trained here' if args.head is None else f'from `{args.head}`'}; "
        f"held-out ρ(d, true steps) = {hrow['head_rho_heldout']:.3f} ({hrow['head_pairs']} pairs).\n\n"
        f"Episodes as `scripts/m4_planning.py`: {args.episodes} held-out mazes (maze_seed {args.maze_seed}), seed "
        f"{args.seed}, goals '{args.goal_mode}', T = {args.episode_len}, CEM {args.n_samples}/{args.n_elites}/"
        f"{args.n_iters}, replan every {args.replan_every} step(s).\n\n**Hypothesis:** with walls in the latents and a step-distance cost "
        "on them, learned planning closes most of the gap to the true-dynamics oracle (earlier learned best "
        "0.45–0.49 vs oracle 0.74–0.84).\n\n| H | mode | success | final distance | " +
        " | ".join(f"true steps {b}" for b in bins) + " |\n|---|---|---|---|" + "---|" * len(bins) + "\n" + table +
        ("\n\nModes: distance = learned dynamics + learned head; true = true dynamics + straight line (oracle); "
         "true_head = true dynamics + learned head; probe_steps = learned dynamics + true step distance via a patch "
         "position probe." if {"true_head", "probe_steps"} & set(args.modes) else "") +
        (f"\n\nPosition probe (probe_steps, patch soft-argmax): held-out error "
         f"{prow['probe_err_real_steps']:.2f} steps on real latents, {prow['probe_err_imagined_k1_steps']:.2f} / "
         f"{prow['probe_err_imagined_k8_steps']:.2f} on imagined latents (k = 1 / 8)." if prow else "") +
        "\n\n**Conclusion:** (to fill in)\n")


if __name__ == "__main__":
    main(tyro.cli(Args))
