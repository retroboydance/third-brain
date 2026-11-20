"""Look inside a trained encoder (M2). Run on a training run's folder:

    uv run python scripts/viz/inspect_encoder.py experiments/2026-11-20-m2-stage1

Writes into that folder:
  training.png   losses and evaluation metrics over training
  latent_map.png what the latent space looks like:
                 (a) the learned map: a grid of agent positions, pushed through encoder + linear
                     probe. A straight grid means position is linear in z.
                 (b, c) the latents of that grid in their top-2 PCA directions, coloured by x and by y
                 (d) ‖z‖/√D on the eval set vs the N(0, I) prediction (theory-notes §1)
                 (e) covariance eigenvalues vs 1 (isotropy)
  neurons.png    each of 16 latent dimensions as a function of agent position: what does it encode?
  distance.png   latent distance ‖z(p) − z(q)‖² vs physical distance ‖p − q‖. The planner's cost is a
                 latent distance, so it only "sees" the goal where this curve still rises.
"""

from __future__ import annotations

import json
import math
import pathlib
import sys

import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from third_brain.data import OUPolicy, load_or_make_eval_set  # noqa: E402
from third_brain.env import EnvState, make_params, render  # noqa: E402
from third_brain.probes import encode_all, fit_ridge  # noqa: E402
from third_brain.train import load_checkpoint, load_config  # noqa: E402

GRID = 25


def grid_frames(params):
    """Frames with the agent at a GRID × GRID lattice of positions. Returns (G², 64, 64, 3), (G², 2)."""
    lo, hi = params.r_agent, 1 - params.r_agent
    xs = np.linspace(lo, hi, GRID)
    pos = np.stack(np.meshgrid(xs, xs), -1).reshape(-1, 2)  # (G², 2), x fastest
    st = lambda p: EnvState(agent_pos=p, agent_vel=jnp.zeros(2), goal_pos=jnp.zeros(2), t=jnp.array(0))  # noqa: E731
    frames = jax.vmap(lambda p: render(st(p), params))(jnp.asarray(pos, jnp.float32))
    return np.asarray(frames), pos


def training_plot(run: pathlib.Path):
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    tr = [r for r in rows if r["split"] == "train"]
    ev = [r for r in rows if r["split"] == "eval"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    s = [r["step"] for r in tr]
    axes[0].semilogy(s, [r["pred"] for r in tr], label="L_pred")
    axes[0].semilogy(s, [r["sigreg"] for r in tr], label="SIGReg (train batch)")
    axes[0].axhline(ev[0]["sigreg_null"], color="k", ls=":", lw=1, label="Gaussian null ≈ 1.05")
    axes[0].set_title("training losses")
    axes[0].legend(fontsize=8)
    se = [r["step"] for r in ev]
    axes[1].plot(se, [r["pos_r2_x"] for r in ev], "o-", label="position x")
    axes[1].plot(se, [r["pos_r2_y"] for r in ev], "o-", label="position y")
    axes[1].plot(se, [r["vel_r2_pair"] for r in ev], "s-", label="velocity, from 2 frames")
    axes[1].plot(se, [r["vel_r2_single"] for r in ev], "^-", label="velocity, from 1 frame (should be ≈ 0)")
    axes[1].axhline(0.9, color="k", ls=":", lw=1)
    axes[1].set_ylim(-0.2, 1.02)
    axes[1].set_title("linear-probe R² on held-out episodes")
    axes[1].legend(fontsize=8)
    axes[2].semilogy(se, [r["sigreg"] for r in ev], "o-", label="SIGReg (random directions)")
    axes[2].semilogy(se, [r["axis_ep"] for r in ev], "s-", label="EP per coordinate")
    axes[2].axhline(ev[0]["sigreg_null"], color="k", ls=":", lw=1, label="Gaussian null")
    axes[2].axhline(2 * ev[0]["sigreg_null"], color="r", ls=":", lw=1, label="M2 threshold (2 × null)")
    axes[2].set_title("Gaussianity of eval latents")
    axes[2].legend(fontsize=8)
    for ax in axes:
        ax.set_xlabel("step")
    fig.tight_layout()
    fig.savefig(run / "training.png", dpi=100)
    plt.close(fig)


def latent_plots(run: pathlib.Path):
    cfg = load_config(run)
    model = load_checkpoint(cfg, run / "checkpoint")
    params = make_params(cfg.data.stage, n_dots=cfg.data.n_dots)
    obs, _, gt = load_or_make_eval_set(params, OUPolicy(r_agent=params.r_agent), cfg.data.eval_seed,
                                       cfg.data.eval_episodes)
    z_eval = encode_all(model.encoder, obs).reshape(-1, cfg.model.latent_dim)
    pos_eval = np.asarray(gt.agent_pos).reshape(-1, 2)
    probe = fit_ridge(z_eval, pos_eval)
    frames, pos = grid_frames(params)
    z_grid = encode_all(model.encoder, frames[None])[0]  # (G², D)
    pred = probe.predict(z_grid).reshape(GRID, GRID, 2)

    fig, axes = plt.subplots(1, 5, figsize=(21, 4.3))
    ax = axes[0]
    tg = pos.reshape(GRID, GRID, 2)
    for i in range(GRID):
        ax.plot(tg[i, :, 0], tg[i, :, 1], color="#ccc", lw=0.6)
        ax.plot(tg[:, i, 0], tg[:, i, 1], color="#ccc", lw=0.6)
        ax.plot(pred[i, :, 0], pred[i, :, 1], color="#1f5fa8", lw=0.9)
        ax.plot(pred[:, i, 0], pred[:, i, 1], color="#1f5fa8", lw=0.9)
    err = np.linalg.norm(pred.reshape(-1, 2) - pos, axis=1)
    ax.set_title(f"(a) learned map: grid → encoder → linear probe\nmean error {err.mean():.3f} "
                 f"({err.mean() * 64:.1f} px); grey = truth", fontsize=9)
    ax.set_aspect("equal")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    zc = z_grid - z_grid.mean(0)
    _, _, Vt = np.linalg.svd(zc, full_matrices=False)
    pc = zc @ Vt[:2].T
    for j, (name, col) in enumerate([("x", pos[:, 0]), ("y", pos[:, 1])]):
        a = axes[1 + j]
        sc = a.scatter(pc[:, 0], pc[:, 1], c=col, cmap="viridis", s=8)
        a.set_title(f"({'bc'[j]}) grid latents, top-2 PCA, colour = {name}", fontsize=9)
        plt.colorbar(sc, ax=a, fraction=0.046)
        a.set_xticks([])
        a.set_yticks([])

    D = cfg.model.latent_dim
    r = np.linalg.norm(z_eval, axis=1) / np.sqrt(D)
    axes[3].hist(r, bins=80, density=True, color="#999", label="eval latents")
    m = math.sqrt(2) * math.exp(math.lgamma((D + 1) / 2) - math.lgamma(D / 2))
    sd = math.sqrt(D - m * m)
    xs = np.linspace(r.min(), r.max(), 300) * np.sqrt(D)
    axes[3].plot(xs / np.sqrt(D), np.sqrt(D) * np.exp(-(xs - m) ** 2 / (2 * sd * sd)) / (sd * np.sqrt(2 * np.pi)),
                 "k", lw=1.5, label="N(0, I) (χ, normal approx.)")
    axes[3].set_title(f"(d) ‖z‖/√D: {r.mean():.3f} ± {r.std():.3f} (N(0,I): 1 ± {sd / np.sqrt(D):.3f})", fontsize=9)
    axes[3].legend(fontsize=8)
    eig = np.sort(np.linalg.eigvalsh(np.cov(z_eval, rowvar=False)))[::-1]
    axes[4].semilogy(np.arange(1, D + 1), eig, "o-", ms=3)
    axes[4].axhline(1, color="k", ls=":")
    axes[4].set_title("(e) covariance eigenvalues (N(0, I): all ≈ 1)", fontsize=9)
    axes[4].set_xlabel("rank")
    fig.suptitle(f"{run.name}: the latent space", fontsize=11)
    fig.tight_layout()
    fig.savefig(run / "latent_map.png", dpi=100)
    plt.close(fig)

    dz = ((z_grid[:, None] - z_grid[None]) ** 2).sum(-1).ravel()
    dp = np.linalg.norm(pos[:, None] - pos[None], axis=-1).ravel()
    bins = np.linspace(0, 1.3, 27)
    mid, mean, sd = [], [], []
    for lo_, hi_ in zip(bins[:-1], bins[1:]):
        msk = (dp > lo_) & (dp <= hi_)
        if msk.sum() > 20:
            mid.append((lo_ + hi_) / 2)
            mean.append(dz[msk].mean())
            sd.append(dz[msk].std())
    mid, mean, sd = map(np.array, (mid, mean, sd))
    fig, ax = plt.subplots(figsize=(7, 4))
    sub = np.random.default_rng(0).choice(len(dz), 20000, replace=False)
    ax.scatter(dp[sub], dz[sub], s=1, alpha=0.15, color="#999")
    ax.plot(mid, mean, "o-", color="#c8102e", label="mean per distance bin")
    ax.fill_between(mid, mean - sd, mean + sd, color="#c8102e", alpha=0.15)
    ax.axhline(2 * D, color="k", ls=":", label=f"2D = {2 * D}: two independent N(0, I) samples")
    ax.axvline(2 * params.r_agent, color="#1f5fa8", ls="--", lw=1, label="agent diameter (discs stop overlapping)")
    ax.set_xlabel("physical distance ‖p − q‖")
    ax.set_ylabel("latent distance ‖z(p) − z(q)‖²")
    ax.set_title("Does latent distance track physical distance? (planning cost = latent distance)", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(run / "distance.png", dpi=100)
    plt.close(fig)

    order = np.argsort(-np.var(z_grid, axis=0))[:16]
    fig, axes = plt.subplots(2, 8, figsize=(18, 4.8))
    for k, ax in zip(order, axes.ravel()):
        img = z_grid[:, k].reshape(GRID, GRID)
        ax.imshow(img, origin="lower", extent=(0, 1, 0, 1), cmap="RdBu_r", vmin=-3, vmax=3)
        ax.set_title(f"z[{k}]", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("16 highest-variance latent dimensions as a function of agent position (red +, blue −; range ±3)",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(run / "neurons.png", dpi=100)
    plt.close(fig)


def main(run: pathlib.Path) -> None:
    training_plot(run)
    latent_plots(run)
    print(f"wrote training.png, latent_map.png, neurons.png, distance.png in {run}")


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]))
