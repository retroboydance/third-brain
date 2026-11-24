"""§13 step 2: a world model on the local patch grid, trained and evaluated on procedural mazes.

    uv run python scripts/grid_world_model.py                       # radius-0 encoder (walls kept, step 1)
    uv run python scripts/grid_world_model.py --encoder-radius -1   # global encoder, for comparison
    uv run python scripts/grid_world_model.py --eval-only <run dir>

Training (self-supervised): episodes from the training maze bank (reflecting OU policy,
reflect_prob 0.1 as before); encode every frame to a grid z_t ∈ ℝ^{64 × 32}; open-loop K-step
rollouts ẑ_{t+k} = μ(ẑ_{t+k−1}, a_{t+k−1}) from every start; loss
(1 − λ) · mean_k MSE(ẑ_{t+k}, z_{t+k}) + λ · SIGReg per position + σ NLL (stop-gradient error).

Evaluation (held-out mazes; ground truth only here):
  error    open-loop latent error vs k, against "nothing moves" (ẑ_k = z_0)
  decode   each grid -> image by nearest real patch (same position) from a bank of training-maze
           latents; the agent = centroid of agent-coloured pixels. Done for real latents too
           (the decoder's own error floor).
  walls    imagined path crosses a wall of the held-out maze (centre-line crossing, or leaves the
           arena) per step, vs a wall-blind replay of the same actions (walls removed) and the
           real path (0 by construction); walls still right in the imagined grid at the last step.
  gif      imagination.gif: real episode | imagined (decoded) | both paths on the real maze.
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
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import optax  # noqa: E402
import orbax.checkpoint as ocp  # noqa: E402
import tyro  # noqa: E402
from flax import nnx  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import masked_patches as mp  # noqa: E402
from third_brain.data import default_policy, rollout_batch  # noqa: E402
from third_brain.env import EnvState, step as env_step  # noqa: E402
from third_brain.env.stages import OFF_ARENA  # noqa: E402
from third_brain.losses.masked import sigreg_per_position, sigreg_pooled  # noqa: E402
from third_brain.losses.sigreg import SIGRegConfig  # noqa: E402
from third_brain.models.patch import GridWorldModel, patchify  # noqa: E402


@dataclasses.dataclass(frozen=True)
class Args:
    steps: int = 20_000
    batch: int = 32  # episodes per step
    seq_len: int = 16  # T: frames per episode chunk = T + 1
    horizon: int = 4  # K: open-loop steps in the loss
    lr: float = 1e-3
    weight_decay: float = 0.05
    warmup: int = 1000
    grad_clip: float = 1.0
    lam: float = 0.05
    sigreg_on: str = "per_position"
    num_slices: int = 256
    sigreg_frames: int = 0  # SIGReg per position on this many random frames of the batch (0 = all)
    remat: bool = True  # recompute world-model activations in the backward pass (GPU memory: 7.8 GiB -> see decisions.md)
    latent_dim: int = 32
    patch: int = 8
    width: int = 128
    enc_depth: int = 4
    dyn_depth: int = 4
    heads: int = 4
    encoder_radius: int = 0
    dynamics: str = "free"  # "free" (P0-style: z + Δ) or "vp" (grid-P3: variance-preserving, selective forgetting; §14)
    reflect_prob: float = 0.1
    maze_layouts: int = 512
    seed: int = 0
    log_every: int = 100
    eval_every: int = 5000
    eval_episodes: int = 64
    eval_len: int = 32  # open-loop imagination length at evaluation
    bank_episodes: int = 32  # training-maze episodes for the decoder bank (× (eval_len + 1) frames)
    gif_episodes: int = 4
    out_root: pathlib.Path = pathlib.Path("experiments")
    eval_only: pathlib.Path | None = None


MODEL_KEYS = ("latent_dim", "patch", "width", "enc_depth", "dyn_depth", "heads", "encoder_radius", "dynamics")


def make_model(a: Args, seed: int = 0) -> GridWorldModel:
    return GridWorldModel(a.latent_dim, a.patch, a.width, a.enc_depth, a.dyn_depth, a.heads,
                          encoder_radius=a.encoder_radius, dynamics=a.dynamics, rngs=nnx.Rngs(seed))


def maze_params(a: Args, maze_seed: int):
    return mp.stage2(layout="procedural", maze_layouts=a.maze_layouts, maze_seed=maze_seed)


# ---------------------------------------------------------------- evaluation helpers

def wall_free_state(gt_walls):
    """States with these walls and the agent off the arena (for wall labels). (n, S, 4) -> batched EnvState."""
    return jax.vmap(lambda w: EnvState(agent_pos=jnp.full(2, -10.0), agent_vel=jnp.zeros(2), goal_pos=jnp.zeros(2),
                                       t=jnp.array(0), walls=w))(jnp.asarray(gt_walls))


def segments_cross(p, q, walls):
    """Does the step p -> q cross a wall's centre line? p, q (n, k, 2); walls (n, S, 4) rects
    (x0, y0, x1, y1). Returns (n, k) bool."""
    x0, y0, x1, y1 = (walls[..., i][:, None, :] for i in range(4))  # (n, 1, S)
    horiz = (x1 - x0) >= (y1 - y0)
    yc, xc = (y0 + y1) / 2, (x0 + x1) / 2
    a = np.where(horiz[..., None], np.stack([x0, yc], -1), np.stack([xc, y0], -1))  # (n, 1, S, 2)
    b = np.where(horiz[..., None], np.stack([x1, yc], -1), np.stack([xc, y1], -1))
    P, Q = p[:, :, None, :], q[:, :, None, :]  # (n, k, 1, 2)

    def orient(u, v, w):
        return (v[..., 0] - u[..., 0]) * (w[..., 1] - u[..., 1]) - (v[..., 1] - u[..., 1]) * (w[..., 0] - u[..., 0])

    d1, d2 = orient(a, b, P), orient(a, b, Q)
    d3, d4 = orient(P, Q, a), orient(P, Q, b)
    active = (walls[..., 0] > -5)[:, None, :]
    return ((d1 * d2 < 0) & (d3 * d4 < 0) & active).any(-1)


class Decoder:
    """Grid -> image by nearest bank patch at the same position; agent = agent-coloured centroid."""

    def __init__(self, z_bank, px_bank, w_bank, agent_colour, patch=8):
        self.zb = z_bank.transpose(1, 0, 2)  # (P, Nb, D)
        self.zb2 = (self.zb ** 2).sum(-1)  # (P, Nb)
        self.px, self.w, self.colour, self.patch = px_bank, w_bank, np.asarray(agent_colour), patch

    def nn(self, z):  # z (N, P, D) -> (N, P) bank index
        out = []
        for i in range(0, len(z), 256):
            d = self.zb2[None] - 2 * np.einsum("npd,pbd->npb", z[i:i + 256], self.zb)
            out.append(d.argmin(-1))
        return np.concatenate(out)

    def decode(self, z):
        idx = self.nn(z)
        P = np.arange(idx.shape[1])[None]
        return self.px[idx, P], self.w[idx, P]  # (N, P, p·p·3), (N, P)

    def agent(self, px):  # (N, P, p·p·3) -> (N, 2) arena coords, nan if no agent pixels
        g, s = 8, self.patch
        img = px.reshape(-1, g, g, s, s, 3).transpose(0, 1, 3, 2, 4, 5).reshape(-1, g * s, g * s, 3)
        m = np.abs(img - self.colour).max(-1) < 0.2  # (N, H, W)
        r_idx = np.arange(img.shape[1])[None, :, None]
        c_idx = np.arange(img.shape[2])[None, None, :]
        cnt = m.sum((1, 2))
        r = (m * r_idx).sum((1, 2)) / np.maximum(cnt, 1)
        c = (m * c_idx).sum((1, 2)) / np.maximum(cnt, 1)
        H = img.shape[1]
        pos = np.stack([(c + 0.5) / H, 1 - (r + 0.5) / H], -1)
        return np.where((cnt > 3)[:, None], pos, np.nan)


def collapse_ratios(zi, z, ks) -> dict:
    """LeHami-style collapse measures (Yalovetzky et al. 2026), imagined / real, on the motion part
    m_k = z_k − z_0 (walls cancel; what is left is what the agent changed). 1 = keeps the true geometry,
    < 1 contracts, > 1 drifts apart. zi, z (n, T+1, P, D)."""
    out = {}
    n = z.shape[0]
    for k in ks:
        mi = (zi[:, k] - zi[:, 0]).reshape(n, -1)  # (n, P·D)
        mr = (z[:, k] - z[:, 0]).reshape(n, -1)
        j = (np.arange(n) + 1) % n  # pairs of episodes
        di, dr = np.linalg.norm(mi - mi[j], axis=-1), np.linalg.norm(mr - mr[j], axis=-1)
        out[f"collapse_distance_k{k}"] = float(np.median(di / np.maximum(dr, 1e-6)))
        out[f"collapse_spread_k{k}"] = float(mi.var(0).sum() / max(mr.var(0).sum(), 1e-12))

        def eff_rank(x):
            sv = np.linalg.svd(x - x.mean(0), compute_uv=False) ** 2
            return float(sv.sum() ** 2 / max((sv ** 2).sum(), 1e-12))

        out[f"collapse_rank_k{k}"] = eff_rank(mi) / max(eff_rank(mr), 1e-12)
        out[f"collapse_motion_norm_k{k}"] = float(np.linalg.norm(mi, axis=-1).mean() / max(np.linalg.norm(mr, axis=-1).mean(), 1e-12))
        out[f"patch_norm_ratio_k{k}"] = float(np.linalg.norm(zi[:, k], axis=-1).mean() / np.linalg.norm(z[:, k], axis=-1).mean())
    return out


def quiet_nanmean(x) -> float:
    """nanmean that returns nan (no warning) when every value is missing, e.g. the agent lost in all frames."""
    x = np.asarray(x, float)
    return float(np.nanmean(x)) if np.isfinite(x).any() else float("nan")


def unpatch(p, g=8, s=8):
    return p.reshape(g, g, s, s, 3).transpose(0, 2, 1, 3, 4).reshape(g * s, g * s, 3)


def evaluate(model: GridWorldModel, a: Args, out: pathlib.Path | None = None, step: int = 0, gif: bool = False) -> dict:
    p_tr, p_te = maze_params(a, 0), maze_params(a, 1)
    pol = default_policy(p_tr)
    T = a.eval_len
    enc = nnx.jit(lambda m, x: m.encoder(x.astype(jnp.float32) / 255.0))

    def encode(obs):  # (n, T+1, S, S, 3) -> (n, T+1, P, D)
        f = obs.reshape(-1, *obs.shape[2:])
        z = np.concatenate([np.asarray(enc(model, f[i:i + 256])) for i in range(0, len(f), 256)])
        return z.reshape(*obs.shape[:2], *z.shape[1:])

    # decoder bank from training mazes
    ob, _, gb = rollout_batch(jax.random.key(777), p_tr, pol, T, a.bank_episodes)
    zb = encode(ob).reshape(-1, model.encoder.n_patches, a.latent_dim)
    pxb = np.asarray(patchify(jnp.asarray(ob, jnp.float32).reshape(-1, *ob.shape[2:]) / 255, a.patch))
    wb, _ = mp.labels(wall_free_state(jnp.asarray(gb.walls).reshape(-1, *gb.walls.shape[2:])), p_tr, a.patch)
    dec = Decoder(zb, pxb, wb, p_tr.agent_colour, a.patch)

    # held-out episodes
    obs, act, gt = rollout_batch(jax.random.key(778), p_te, pol, T, a.eval_episodes)
    z = encode(obs)  # (n, T+1, P, D)
    n = z.shape[0]
    dyn = nnx.jit(lambda m, zz, aa: m.dynamics(zz, aa)[0])
    imag = [z[:, 0]]
    for k in range(T):
        imag.append(np.asarray(dyn(model, jnp.asarray(imag[-1]), act[:, k])))
    zi = np.stack(imag, 1)  # (n, T+1, P, D)
    err = ((zi - z) ** 2).mean((-1, -2))  # (n, T+1)
    err_copy = ((z[:, :1] - z) ** 2).mean((-1, -2))
    walls = np.asarray(gt.walls[:, 0])  # (n, S, 4)
    true_pos = np.asarray(gt.agent_pos)  # (n, T+1, 2)
    px_i, w_i = dec.decode(zi.reshape(-1, *zi.shape[2:]))
    px_r, w_r = dec.decode(z.reshape(-1, *z.shape[2:]))
    pos_i = dec.agent(px_i).reshape(n, T + 1, 2)
    pos_r = dec.agent(px_r).reshape(n, T + 1, 2)
    w_true, _ = mp.labels(wall_free_state(jnp.asarray(gt.walls).reshape(-1, *gt.walls.shape[2:])), p_te, a.patch)
    w_true = w_true.reshape(n, T + 1, -1)
    # wall-blind replay of the same actions
    st0 = jax.vmap(lambda w, p: EnvState(agent_pos=p, agent_vel=jnp.zeros(2), goal_pos=jnp.zeros(2), t=jnp.array(0),
                                         walls=jnp.broadcast_to(jnp.asarray(OFF_ARENA, jnp.float32), w.shape)))(
        gt.walls[:, 0], gt.agent_pos[:, 0])

    def blind(s0, aa):
        def body(s, x):
            s2, _, _ = env_step(jax.random.key(0), s, x, p_te)
            return s2, s2.agent_pos
        return jax.lax.scan(body, s0, aa)[1]

    pos_b = np.concatenate([true_pos[:, :1], np.asarray(jax.vmap(blind)(st0, act))], 1)  # (n, T+1, 2)

    def crossings(pos):
        ok = np.isfinite(pos).all(-1)
        p, q = np.nan_to_num(pos[:, :-1]), np.nan_to_num(pos[:, 1:])
        c = segments_cross(p, q, walls) | (q < 0).any(-1) | (q > 1).any(-1)
        return np.where(ok[:, :-1] & ok[:, 1:], c, False), ok[:, :-1] & ok[:, 1:]

    ci, vi = crossings(pos_i)
    cb, _ = crossings(pos_b)
    ct, _ = crossings(true_pos)
    ks = [k for k in (1, 2, 4, 8, 16, 32, 64, 96) if k <= T]
    res = {"step": step}
    for k in ks:
        res[f"err_k{k}"] = float(err[:, k].mean())
        res[f"err_copy_k{k}"] = float(err_copy[:, k].mean())
        res[f"pos_err_imagined_k{k}"] = quiet_nanmean(np.linalg.norm(pos_i[:, k] - true_pos[:, k], axis=-1))
        res[f"agent_lost_k{k}"] = float(np.isnan(pos_i[:, k, 0]).mean())
    res.update(collapse_ratios(zi, z, ks))
    res["pos_err_decoded_real"] = float(np.nanmean(np.linalg.norm(pos_r - true_pos, axis=-1)))
    res["agent_lost_real"] = float(np.isnan(pos_r[..., 0]).mean())
    res["cross_rate_imagined"] = float(ci.sum() / max(vi.sum(), 1))
    res["cross_rate_wall_blind"] = float(cb.mean())
    res["cross_rate_true"] = float(ct.mean())
    res["episodes_crossing_imagined"] = float(ci.any(1).mean())
    res["episodes_crossing_wall_blind"] = float(cb.any(1).mean())
    for k in ks:
        res[f"displacement_k{k}"] = float(np.linalg.norm(true_pos[:, k] - true_pos[:, 0], axis=-1).mean())  # "nothing moves" position error
    res["walls_right_real"] = float((w_r.reshape(n, T + 1, -1) == w_true).mean())
    res[f"walls_right_imagined_k{T}"] = float((w_i.reshape(n, T + 1, -1)[:, T] == w_true[:, T]).mean())
    res["wall_majority"] = float(1 - w_true.mean())
    if gif and out is not None:
        make_gif(out, obs, px_i.reshape(n, T + 1, -1, px_i.shape[-1]), true_pos, pos_i, pos_b, a.gif_episodes)
        plot_eval(out, err, err_copy, pos_i, true_pos, ci, vi, cb)
    return res


def make_gif(out, obs, px_i, true_pos, pos_i, pos_b, n_ep):
    T = obs.shape[1] - 1
    fig, axes = plt.subplots(n_ep, 3, figsize=(7.2, 2.5 * n_ep + 0.5))
    titles = ["real", "imagined (open loop, decoded)", "paths: real (white), imagined (red),\nwall-blind (blue)"]

    def to_img(xy):  # arena -> pixel coords for plotting
        return xy[..., 0] * 64 - 0.5, (1 - xy[..., 1]) * 64 - 0.5

    def draw(k):
        for j in range(n_ep):
            ims = [obs[j, k] / 255.0, np.clip(unpatch(px_i[j, k]), 0, 1), obs[j, k] / 255.0]
            for c in range(3):
                ax = axes[j, c]
                ax.clear()
                ax.imshow(ims[c], interpolation="nearest")
                ax.set_xticks([]), ax.set_yticks([])
                if j == 0:
                    ax.set_title(titles[c], fontsize=8)
            ax = axes[j, 2]
            for path, col in ((true_pos[j, :k + 1], "white"), (pos_b[j, :k + 1], "#4a90e2"), (pos_i[j, :k + 1], "#e8112d")):
                x, y = to_img(path)
                ax.plot(x, y, "-", color=col, lw=1.6)
        fig.suptitle(f"Held-out mazes: imagined {k} steps ahead from frame 0 (true actions)", fontsize=9)

    fig.tight_layout(rect=(0, 0, 1, 0.96))
    frames = list(range(T + 1)) + [T] * 6
    FuncAnimation(fig, lambda f: draw(frames[f]), frames=len(frames)).save(out / "imagination.gif", writer=PillowWriter(fps=4))
    plt.close(fig)


def plot_eval(out, err, err_copy, pos_i, true_pos, ci, vi, cb):
    ks = np.arange(err.shape[1])
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    axes[0].plot(ks, err.mean(0), "o-", ms=3, label="world model (open loop)")
    axes[0].plot(ks, err_copy.mean(0), "k--", label='"nothing moves" (z_0)')
    axes[0].set_title("latent error vs steps ahead", fontsize=9)
    axes[0].legend(fontsize=7)
    pe = np.linalg.norm(pos_i - true_pos, axis=-1)
    axes[1].plot(ks, np.nanmean(pe, 0), "o-", ms=3, color="#e8112d")
    axes[1].set_title("imagined agent position error (arena units)", fontsize=9)
    rate_i = ci.sum(0) / np.maximum(vi.sum(0), 1)
    axes[2].plot(ks[1:], rate_i, "o-", ms=3, color="#e8112d", label="imagined")
    axes[2].plot(ks[1:], cb.mean(0), "o-", ms=3, color="#4a90e2", label="wall-blind replay")
    axes[2].set_title("steps that cross a wall", fontsize=9)
    axes[2].legend(fontsize=7)
    for ax in axes:
        ax.set_xlabel("steps ahead")
    fig.tight_layout()
    fig.savefig(out / "eval.png", dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------- training

def make_train_step(a: Args, params, policy):
    T, K, B = a.seq_len, a.horizon, a.batch
    S = T - K + 1
    sig_cfg = SIGRegConfig(num_slices=a.num_slices)

    def train_step(model, opt, key):
        k_data, k_sig, k_sub = jax.random.split(key, 3)
        obs, actions, _gt = rollout_batch(k_data, params, policy, T, B)  # gt discarded: SSL

        def loss_fn(m):
            x = obs.astype(jnp.float32) / 255.0
            z = (nnx.remat(lambda e, xx: e(xx))(m.encoder, x) if a.remat else m.encoder(x))  # (B, T+1, P, D)
            cur = z[:, :S]
            l_pred = l_sig_nll = 0.0
            first = None
            dyn = nnx.remat(lambda d, zz, aa: d(zz, aa)) if a.remat else (lambda d, zz, aa: d(zz, aa))
            for k in range(K):  # static
                mu, lv = dyn(m.dynamics, cur, actions[:, k:k + S])  # (B, S, P, D)
                sq = (mu - z[:, k + 1:k + 1 + S]) ** 2
                l_pred = l_pred + sq.mean()
                r = jax.lax.stop_gradient(sq)
                l_sig_nll = l_sig_nll + (0.5 * (lv + r * jnp.exp(-lv))).mean()
                first = sq.mean() if first is None else first
                cur = mu
            zf = z.reshape(-1, *z.shape[-2:])  # (B·(T+1), P, D)
            if 0 < a.sigreg_frames < zf.shape[0]:  # static: SIGReg on a random subset of frames (memory)
                zf = zf[jax.random.choice(k_sub, zf.shape[0], (a.sigreg_frames,), replace=False)]
            sig = sigreg_per_position if a.sigreg_on == "per_position" else sigreg_pooled
            l_sig = sig(k_sig, zf, sig_cfg)
            loss = (1 - a.lam) * l_pred / K + a.lam * l_sig + l_sig_nll / K
            copy = ((z[:, 1:] - z[:, :-1]) ** 2).mean()
            return loss, {"loss_without_sigma": (1 - a.lam) * l_pred / K + a.lam * l_sig, "pred": l_pred / K,
                          "pred_k1": first, "copy_k1": copy, "sigreg": l_sig, "sigma_nll": l_sig_nll / K}

        (_, mtr), grads = nnx.value_and_grad(loss_fn, has_aux=True)(model)
        opt.update(model, grads)
        return {**mtr, "grad_norm": optax.tree.norm(grads)}

    return nnx.jit(train_step)


def train(a: Args) -> pathlib.Path:
    loc = "global" if a.encoder_radius < 0 else f"local{a.encoder_radius}"
    dyn = "" if a.dynamics == "free" else f"-{a.dynamics}"
    base = f"{datetime.date.today():%Y-%m-%d}-grid-wm-{loc}{dyn}-{a.sigreg_on}-K{a.horizon}-s{a.seed}"
    out, i = a.out_root / base, 2
    while out.exists():
        out, i = a.out_root / f"{base}-{i}", i + 1
    out.mkdir(parents=True)
    (out / "config.json").write_text(json.dumps({k: (str(v) if isinstance(v, pathlib.Path) else v)
                                                 for k, v in dataclasses.asdict(a).items()}, indent=2))
    model = make_model(a, a.seed)
    warmup = min(a.warmup, max(a.steps // 10, 1))
    sched = optax.warmup_cosine_decay_schedule(0.0, a.lr, warmup, a.steps, end_value=a.lr / 100)
    opt = nnx.Optimizer(model, optax.chain(optax.clip_by_global_norm(a.grad_clip),
                                           optax.adamw(sched, weight_decay=a.weight_decay)), wrt=nnx.Param)
    params = maze_params(a, 0)
    policy = dataclasses.replace(default_policy(params), reflect_prob=a.reflect_prob)
    sig_cfg = SIGRegConfig(num_slices=a.num_slices)
    T, K, B = a.seq_len, a.horizon, a.batch
    S = T - K + 1

    train_step = make_train_step(a, params, policy)

    log = (out / "metrics.jsonl").open("a")

    def write(row):
        log.write(json.dumps(row) + "\n")
        log.flush()

    key, t0 = jax.random.key(a.seed + 1000), time.time()
    for s in range(1, a.steps + 1):
        key, k = jax.random.split(key)
        m = train_step(model, opt, k)
        if s % a.log_every == 0:
            row = {"kind": "train", "step": s, **{k_: float(v) for k_, v in m.items()}, "sec": time.time() - t0}
            write(row)
            print(f"step {s}: loss(no σ) {row['loss_without_sigma']:.4f} pred {row['pred']:.4f} "
                  f"(1-step {row['pred_k1']:.4f} vs nothing-moves {row['copy_k1']:.4f}) sigreg {row['sigreg']:.2f} "
                  f"({row['sec']:.0f}s)", flush=True)
        if s % a.eval_every == 0 or s == a.steps:
            last = s == a.steps
            if last:
                ckpt = ocp.StandardCheckpointer()
                ckpt.save((out / "checkpoint").resolve(), nnx.state(model))
                ckpt.wait_until_finished()
            ev = evaluate(model, a, out, s, gif=last)
            write({"kind": "eval", **ev})
            print(f"  eval: walls right (real) {ev['walls_right_real']:.3f} (majority {ev['wall_majority']:.3f}), "
                  f"pos err k=1/8/32 {ev['pos_err_imagined_k1']:.3f}/{ev['pos_err_imagined_k8']:.3f}/"
                  f"{ev.get('pos_err_imagined_k32', float('nan')):.3f}, wall crossings imagined "
                  f"{ev['cross_rate_imagined']:.3f} vs wall-blind {ev['cross_rate_wall_blind']:.3f}", flush=True)
    log.close()
    write_readme(out, a)
    print(f"-> {out}")
    return out


def write_readme(out, a):
    ev = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
    ev = [e for e in ev if e["kind"] == "eval"][-1]
    rows = "\n".join(f"| {k} | {v:.4f} |" for k, v in ev.items() if k not in ("kind", "step"))
    (out / "README.md").write_text(
        f"# Grid world model (§13 step 2): encoder radius {a.encoder_radius}, SIGReg {a.sigreg_on}, K = {a.horizon}\n\n"
        "**Hypothesis:** with walls kept in the local patch latents, imagined rollouts respect the walls of "
        "held-out mazes (few wall crossings, far below a wall-blind replay of the same actions).\n\n"
        "Held-out mazes; imagination open loop from frame 0 with the true actions; grids decoded by nearest "
        "training-maze patch; agent = agent-coloured centroid.\n\n| metric | value |\n|---|---|\n" + rows +
        "\n\n`imagination.gif`, `eval.png`.\n\n**Conclusion:** (to fill in)\n")


def eval_only(a: Args):
    run = a.eval_only
    cfg = json.loads((run / "config.json").read_text())
    defaults = {f.name: f.default for f in dataclasses.fields(Args)}
    a2 = dataclasses.replace(a, **{k: cfg.get(k, defaults[k]) for k in (*MODEL_KEYS, "maze_layouts")})
    model = make_model(a2)
    _, abstract = nnx.split(model)
    nnx.update(model, ocp.StandardCheckpointer().restore((run / "checkpoint").resolve(), abstract))
    ev = evaluate(model, a2, run, gif=True)
    (run / "eval.json").write_text(json.dumps(ev, indent=2))
    print(json.dumps(ev, indent=1))


if __name__ == "__main__":
    args = tyro.cli(Args)
    eval_only(args) if args.eval_only else train(args)
