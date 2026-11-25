"""Train the top level of the two-level grid world model (theory-notes §15) on a frozen grid world model.

    uv run python scripts/hier_train.py <grid-wm run>                    # Δ = 8, free top level
    uv run python scripts/hier_train.py <grid-wm run> --dynamics vp      # grid-P3-style top level
    uv run python scripts/hier_train.py <grid-wm run> --steps 200 --batch 4   # quick check

Data: the same random (OU) policy on the training mazes as the world model. The grid encoder is frozen
(its latents are the low level's state space, and the planner's distance head was trained on them).
Loss, from every start s of a T-frame chunk: K_hi open-loop jumps of Δ steps,

    ẑ_{j+1} = μ(ẑ_j, c_j),  c_j = A(a_{s+jΔ}, …, a_{s+(j+1)Δ−1}),   loss = (1−λ)·MSE + λ·SIGReg(c) + σ-NLL

SIGReg on the codes makes them N(0, I), so the planner can search a unit Gaussian.

Evaluation on held-out mazes (writes eval rows + README): open-loop error at j = 1..4 jumps vs
"nothing moves" and vs rolling the low level out j·Δ steps with the same actions (does one jump beat
Δ small steps? HWM's Fig. 6 question), agent position error through the patch probe, and SIGReg of the codes.
"""

from __future__ import annotations

import dataclasses
import datetime
import json
import pathlib
import sys
import time
import types

import jax
import jax.numpy as jnp
import numpy as np
import optax
import orbax.checkpoint as ocp
import tyro
from flax import nnx

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import grid_planning as gp  # noqa: E402
from third_brain.data import default_policy, rollout_batch  # noqa: E402
from third_brain.env import stage2  # noqa: E402
from third_brain.losses import SIGRegConfig  # noqa: E402
from third_brain.losses.masked import sigreg_pooled  # noqa: E402
from third_brain.models.hierarchy import TopLevel  # noqa: E402


@dataclasses.dataclass(frozen=True)
class Args:
    run: tyro.conf.Positional[pathlib.Path]  # scripts/grid_world_model.py output (frozen low level)
    stride: int = 8  # Δ: env steps per top-level jump
    k_hi: int = 3  # open-loop jumps in the loss
    macro_dim: int = 8
    dynamics: str = "free"  # "free" (z + Δ) or "vp" (grid-P3-style, §14)
    width: int = 128
    depth: int = 4
    heads: int = 4
    steps: int = 10_000
    batch: int = 16  # episodes per step
    extra: int = 8  # chunk length T = Δ·k_hi + extra: extra + 1 start positions per episode
    lr: float = 1e-3
    weight_decay: float = 0.05
    warmup: int = 500
    grad_clip: float = 1.0
    lam: float = 0.05  # SIGReg weight on the codes
    num_slices: int = 64
    # Data policy (OU, as the world model's data but more persistent by default: in mazes a random walk
    # rarely travels, and the top level needs chunks that do; at Δ = 8, ρ 0.9 / σ 0.6: 16% of chunks move
    # ≥ 4 steps, ρ 0.97 / σ 1.0: 36%; measured 2026-11-25). Choosing the data policy is still self-supervised.
    data_rho: float = 0.97
    data_sigma: float = 1.0
    reflect_prob: float = 0.1  # as the world model's training data: keeps pushes into walls
    remat: bool = True
    seed: int = 0
    log_every: int = 100
    eval_episodes: int = 32
    eval_jumps: int = 4
    probe_episodes: int = 48
    probe_steps: int = 3000
    out_root: pathlib.Path = pathlib.Path("experiments")


def make_top(a: Args, P: int, D: int, seed: int = 0) -> TopLevel:
    return TopLevel(D, P, 2, a.stride, a.macro_dim, a.width, a.depth, a.heads, a.dynamics, rngs=nnx.Rngs(seed))


def load_top(folder: pathlib.Path, P: int, D: int) -> tuple[TopLevel, dict]:
    cfg = json.loads((folder / "config.json").read_text())
    fields = {f.name for f in dataclasses.fields(Args)}
    a = Args(**{k: (pathlib.Path(v) if k in ("run", "out_root") else v) for k, v in cfg.items() if k in fields})
    top = make_top(a, P, D)
    _, abstract = nnx.split(top)
    nnx.update(top, ocp.StandardCheckpointer().restore((folder / "checkpoint").resolve(), abstract))
    return top, cfg


def chunk_index(a: Args, T: int):
    """Static gathers: actions[:, ia] (S, K, Δ) and z[:, iz] (S, K) for every start s."""
    S = T - a.stride * a.k_hi + 1
    s = np.arange(S)[:, None, None]
    j = np.arange(a.k_hi)[None, :, None]
    i = np.arange(a.stride)[None, None, :]
    ia = s + j * a.stride + i  # (S, K, Δ)
    iz = (np.arange(S)[:, None] + (np.arange(a.k_hi)[None] + 1) * a.stride)  # (S, K)
    return S, jnp.asarray(ia), jnp.asarray(iz)


def make_train_step(a: Args, params, policy):
    T = a.stride * a.k_hi + a.extra
    S, ia, iz = chunk_index(a, T)
    sig_cfg = SIGRegConfig(num_slices=a.num_slices)

    def train_step(top, opt, encoder, key):
        k_data, k_sig = jax.random.split(key)
        obs, actions, _gt = rollout_batch(k_data, params, policy, T, a.batch)  # gt discarded: SSL
        z = jax.lax.stop_gradient(encoder(obs.astype(jnp.float32) / 255.0))  # (B, T+1, P, D) frozen
        chunks = actions[:, ia]  # (B, S, K, Δ, A)
        targets = z[:, iz]  # (B, S, K, P, D)

        def loss_fn(m):
            c = m.encode(chunks)  # (B, S, K, m)
            dyn = nnx.remat(lambda t, zz, cc: t(zz, cc)) if a.remat else (lambda t, zz, cc: t(zz, cc))
            cur, l_pred, l_nll, first = z[:, :S], 0.0, 0.0, None
            for j in range(a.k_hi):  # static
                mu, lv = dyn(m, cur, c[:, :, j])
                sq = (mu - targets[:, :, j]) ** 2
                l_pred = l_pred + sq.mean()
                l_nll = l_nll + (0.5 * (lv + jax.lax.stop_gradient(sq) * jnp.exp(-lv))).mean()
                first = sq.mean() if first is None else first
                cur = mu
            l_sig = sigreg_pooled(k_sig, c.reshape(-1, c.shape[-1]), sig_cfg)
            loss = (1 - a.lam) * l_pred / a.k_hi + a.lam * l_sig + l_nll / a.k_hi
            copy = ((z[:, :S] - targets[:, :, 0]) ** 2).mean()
            return loss, {"pred": l_pred / a.k_hi, "pred_j1": first, "copy_j1": copy, "code_sigreg": l_sig,
                          "code_std": c.std(), "sigma_nll": l_nll / a.k_hi}

        (_, mtr), grads = nnx.value_and_grad(loss_fn, has_aux=True)(top)
        opt.update(top, grads)
        return {**mtr, "grad_norm": optax.tree.norm(grads)}

    return nnx.jit(train_step), T


def evaluate(top: TopLevel, wm, a: Args, p_train, p_test, key) -> dict:
    """Open-loop on held-out mazes from t = 0: j jumps vs j·Δ low-level steps vs nothing moves."""
    J, Dt = a.eval_jumps, a.stride
    T = J * Dt
    obs, actions, gt = rollout_batch(key, p_test, default_policy(p_test), T, a.eval_episodes)
    enc = nnx.jit(lambda e, x: e(x.astype(jnp.float32) / 255.0))
    z = jnp.stack([enc(wm.encoder, obs[i]) for i in range(obs.shape[0])])  # (E, T+1, P, D)
    pos = np.asarray(gt.agent_pos)  # (E, T+1, 2)
    codes = nnx.jit(lambda t, x: t.encode(x))(top, actions.reshape(a.eval_episodes, J, Dt, -1))  # (E, J, m)
    hi = nnx.jit(lambda t, zz, cc: jax.vmap(t.rollout)(zz, cc))(top, z[:, 0], codes)  # (E, J, P, D)

    def lo_roll(d, zz, aa):
        def body(x, u):
            mu, _ = d(x, u)
            return mu, mu
        return jax.lax.scan(body, zz, aa)[1]
    lo = nnx.jit(lambda d, zz, aa: jax.vmap(lambda x, u: lo_roll(d, x, u))(zz, aa))(wm.dynamics, z[:, 0], actions)
    lo = lo[:, Dt - 1::Dt]  # (E, J, P, D): the low level after j·Δ steps
    truth = z[:, Dt::Dt]  # (E, J, P, D)
    mse = lambda x: [float(v) for v in ((x - truth) ** 2).mean((0, 2, 3))]  # noqa: E731
    probe, pst = gp.fit_position_probe(wm, p_train, p_test, types.SimpleNamespace(
        probe_episodes=a.probe_episodes, probe_steps=a.probe_steps, head_seed=a.seed))
    from third_brain.planning.latent import decode_patch_positions
    dec = jax.jit(lambda x: decode_patch_positions(x.reshape(*x.shape[:-2], -1), probe))
    step = p_test.v_max * p_test.dt
    perr = lambda x: [float(v) for v in np.linalg.norm(np.asarray(dec(x)) - pos[:, Dt::Dt], axis=-1).mean(0) / step]  # noqa: E731
    still = np.linalg.norm(pos[:, :1] - pos[:, Dt::Dt], axis=-1).mean(0) / step
    sig = float(sigreg_pooled(jax.random.key(1), codes.reshape(-1, codes.shape[-1]), SIGRegConfig(num_slices=256)))
    null = float(sigreg_pooled(jax.random.key(1), jax.random.normal(jax.random.key(2), (codes.shape[0] * J,
                                                                                         codes.shape[-1])),
                               SIGRegConfig(num_slices=256)))
    return {"jumps": list(range(1, J + 1)), "latent_mse_top": mse(hi), "latent_mse_low": mse(lo),
            "latent_mse_still": mse(jnp.broadcast_to(z[:, :1], truth.shape)),
            "pos_err_steps_top": perr(hi), "pos_err_steps_low": perr(lo), "pos_moved_steps": [float(v) for v in still],
            "code_sigreg": sig, "code_sigreg_gaussian_same_n": null, "code_std": float(codes.std()), **pst}


def main(a: Args) -> pathlib.Path:
    base = f"{datetime.date.today():%Y-%m-%d}-hier-top-{a.dynamics}-d{a.stride}-s{a.seed}"
    out, i = a.out_root / base, 2
    while out.exists():
        out, i = a.out_root / f"{base}-{i}", i + 1
    out.mkdir(parents=True)
    (out / "config.json").write_text(json.dumps({k: (str(v) if isinstance(v, pathlib.Path) else v)
                                                 for k, v in dataclasses.asdict(a).items()}, indent=2))
    log = (out / "metrics.jsonl").open("a")

    def write(row):
        log.write(json.dumps(row) + "\n")
        log.flush()

    wm, wa = gp.load_wm(a.run)
    p_train = stage2(layout="procedural", maze_layouts=wa.maze_layouts, maze_seed=0)
    p_test = stage2(layout="procedural", maze_layouts=wa.maze_layouts, maze_seed=1)
    P, D = wm.encoder.n_patches, wm.encoder.latent_dim
    top = make_top(a, P, D, a.seed)
    warmup = min(a.warmup, max(a.steps // 10, 1))
    sched = optax.warmup_cosine_decay_schedule(0.0, a.lr, warmup, a.steps, end_value=a.lr / 100)
    opt = nnx.Optimizer(top, optax.chain(optax.clip_by_global_norm(a.grad_clip),
                                         optax.adamw(sched, weight_decay=a.weight_decay)), wrt=nnx.Param)
    policy = dataclasses.replace(default_policy(p_train), rho=a.data_rho, sigma=a.data_sigma,
                                 reflect_prob=a.reflect_prob)
    step_fn, T = make_train_step(a, p_train, policy)
    key, t0 = jax.random.key(a.seed + 2000), time.time()
    print(f"top level: Δ = {a.stride}, {a.k_hi} jumps, chunks of {T} steps, codes in ℝ^{a.macro_dim}, {a.dynamics}",
          flush=True)
    for s in range(1, a.steps + 1):
        key, k = jax.random.split(key)
        m = step_fn(top, opt, wm.encoder, k)
        if s % a.log_every == 0 or s == a.steps:
            row = {"kind": "train", "step": s, **{k_: float(v) for k_, v in m.items()}, "sec": time.time() - t0}
            write(row)
            print(f"step {s}: pred {row['pred']:.4f} (1 jump {row['pred_j1']:.4f} vs nothing moves {row['copy_j1']:.4f}) "
                  f"code SIGReg {row['code_sigreg']:.3f} std {row['code_std']:.2f} ({row['sec']:.0f}s)", flush=True)
    ckpt = ocp.StandardCheckpointer()
    ckpt.save((out / "checkpoint").resolve(), nnx.state(top))
    ckpt.wait_until_finished()
    ev = evaluate(top, wm, a, p_train, p_test, jax.random.key(4242))
    write({"kind": "eval", **ev})
    rows = "\n".join(f"| {j} ({j * a.stride} steps) | {ev['latent_mse_top'][j - 1]:.4f} | {ev['latent_mse_low'][j - 1]:.4f} | "
                     f"{ev['latent_mse_still'][j - 1]:.4f} | {ev['pos_err_steps_top'][j - 1]:.2f} | "
                     f"{ev['pos_err_steps_low'][j - 1]:.2f} | {ev['pos_moved_steps'][j - 1]:.2f} |" for j in ev["jumps"])
    (out / "README.md").write_text(
        f"# Top level of the two-level grid world model (theory-notes §15)\n\nLow level (frozen): `{a.run}`. Δ = "
        f"{a.stride}, {a.k_hi} open-loop jumps in the loss, codes in ℝ^{a.macro_dim} with SIGReg (λ = {a.lam}), "
        f"{a.dynamics} transition, {a.steps} steps × {a.batch} episodes; data OU ρ = {a.data_rho}, σ = {a.data_sigma}, "
        f"reflect {a.reflect_prob}.\n\n**Hypothesis:** one top-level jump predicts "
        "Δ steps ahead at least as well as Δ low-level steps (so long imagined rollouts get shorter), and the codes are "
        "N(0, I)-like.\n\nHeld-out mazes, open loop from t = 0, true actions:\n\n"
        "| jumps | latent MSE, top | latent MSE, low level j·Δ steps | nothing moves | agent pos err (steps), top | "
        "low | agent moved (steps) |\n|---|---|---|---|---|---|---|\n" + rows +
        f"\n\nCodes: SIGReg {ev['code_sigreg']:.3f} (Gaussian with the same n: {ev['code_sigreg_gaussian_same_n']:.3f}), "
        f"std {ev['code_std']:.2f}. Position probe error on real latents {ev['probe_err_real_steps']:.2f} steps.\n\n"
        "**Conclusion:** (to fill in)\n")
    log.close()
    print(json.dumps({k: (np.round(v, 4).tolist() if isinstance(v, list) else v) for k, v in ev.items()}, indent=None))
    print(f"-> {out}")
    return out


if __name__ == "__main__":
    main(tyro.cli(Args))
