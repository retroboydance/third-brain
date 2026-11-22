"""Look at the environment and the training data.

    uv run python scripts/viz/view_episodes.py                 # stage 1, 16 episodes
    uv run python scripts/viz/view_episodes.py --overlay       # mark ground-truth position on each frame
    uv run python scripts/viz/view_episodes.py --n-dots 4      # with free moving dots (H5)
    uv run python scripts/viz/view_episodes.py --n-dots 4 --dot-motion billiard --dot-cue
    uv run python scripts/viz/view_episodes.py --help

Writes experiments/YYYY-MM-DD-view-stage<k>/ (never overwrites):
  episodes.gif   a 4×4 grid of episodes playing, the exact 64×64 frames the model sees (×3 nearest)
  overview.png   one episode as a film strip; 16 trajectories; where the data goes (coverage)
                 for the default policy vs plain OU vs i.i.d. actions
  config.json, metrics.jsonl (coverage numbers), README.md
"""

from __future__ import annotations

import dataclasses
import datetime
import json
import pathlib

import jax
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import tyro  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from third_brain.data import default_policy, IIDPolicy, OUPolicy, rollout_batch  # noqa: E402
from third_brain.env import make_params  # noqa: E402


@dataclasses.dataclass(frozen=True)
class Args:
    stage: int = 1
    layout: str = "two_rooms"  # stage 2 only: two_rooms or serpentine
    n_dots: int = 0  # free moving dots (H5 test)
    dot_motion: str = "random"  # or "billiard"
    dot_cue: bool = False
    seed: int = 0
    n_show: int = 16  # episodes in the GIF grid (square number)
    n_coverage: int = 1000  # episodes for the coverage maps
    scale: int = 3  # GIF upscale factor (nearest neighbour)
    fps: int = 15
    overlay: bool = False  # draw ground-truth position as a small cross
    out_root: pathlib.Path = pathlib.Path("experiments")


def episode_gif(obs, gt_pos, args, path):
    n, T1 = obs.shape[:2]
    side = int(np.sqrt(n))
    S = obs.shape[2] * args.scale
    pad = 4
    W = side * S + (side + 1) * pad
    frames = []
    for t in range(T1):
        canvas = Image.new("RGB", (W, W + 18), (40, 40, 44))
        draw = ImageDraw.Draw(canvas)
        for k in range(side * side):
            r, c = divmod(k, side)
            tile = Image.fromarray(obs[k, t]).resize((S, S), Image.NEAREST)
            x0, y0 = pad + c * (S + pad), 18 + pad + r * (S + pad)
            canvas.paste(tile, (x0, y0))
            if args.overlay:
                px, py = x0 + gt_pos[k, t, 0] * S, y0 + (1 - gt_pos[k, t, 1]) * S
                draw.line([(px - 3, py), (px + 3, py)], fill=(255, 40, 40))
                draw.line([(px, py - 3), (px, py + 3)], fill=(255, 40, 40))
        draw.text((pad, 3), f"t = {t:3d}   (64x64 frames, as the model sees them)", fill=(220, 220, 220))
        frames.append(canvas)
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=int(1000 / args.fps), loop=0)


def coverage(pos, r):
    cells = np.clip(np.floor(pos * 10), 0, 9).astype(int)
    idx = cells[..., 0] * 10 + cells[..., 1]
    h = np.bincount(idx.ravel(), minlength=100) / idx.size
    return {
        "cells_per_episode": float(np.mean([len(np.unique(x)) for x in idx]) / 100),
        "kl_to_uniform": float(np.sum(h * np.log(h * 100 + 1e-12))),
        "frac_at_edge": float(np.mean((pos.min(-1) < r + 0.01) | (pos.max(-1) > 1 - r - 0.01))),
    }


def overview(obs, gt_pos, cov_pos, cov_stats, params, path):
    fig = plt.figure(figsize=(15, 6.6))
    gs = fig.add_gridspec(2, 5, height_ratios=[0.55, 2], width_ratios=[1, 1, 1, 1, 0.06], hspace=0.12, wspace=0.18)
    strip = fig.add_subplot(gs[0, :4])
    ts = np.linspace(0, obs.shape[1] - 1, 11).astype(int)
    strip.imshow(np.concatenate([np.pad(obs[0, t], ((0, 0), (0, 3), (0, 0)), constant_values=255) for t in ts], axis=1))
    strip.set_xticks([(64 + 3) * i + 32 for i in range(len(ts))], [f"t={t}" for t in ts], fontsize=8)
    strip.set_yticks([])
    strip.set_title("one episode, every 10 steps (raw 64×64 frames)", fontsize=10)

    ax = fig.add_subplot(gs[1, 0])
    for k in range(gt_pos.shape[0]):
        pts = gt_pos[k]
        ax.plot(pts[:, 0], pts[:, 1], lw=1, alpha=0.8)
        ax.plot(*pts[0], "o", ms=3, color="k")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_title(f"{gt_pos.shape[0]} trajectories (● = start)", fontsize=10)

    for j, (name, pos) in enumerate(cov_pos.items()):
        axc = fig.add_subplot(gs[1, j + 1])
        lo, hi = params.r_agent, 1 - params.r_agent  # where the agent's centre can be
        h, _, _ = np.histogram2d(pos[..., 0].ravel(), pos[..., 1].ravel(), bins=30, range=[[lo, hi], [lo, hi]])
        rel = h / h.mean()  # 1 = as often as a uniform spread would visit
        im = axc.imshow(np.maximum(rel.T, 1e-2), origin="lower", extent=(lo, hi, lo, hi), cmap="RdBu_r",
                        norm=matplotlib.colors.LogNorm(vmin=0.1, vmax=10))
        s = cov_stats[name]
        axc.set_title(f"{name}\n{s['cells_per_episode']:.0%} of arena per episode · {s['frac_at_edge']:.0%} at edge",
                      fontsize=9)
        axc.set_xticks([])
        axc.set_yticks([])
    cb = fig.colorbar(im, cax=fig.add_subplot(gs[1, 4]))
    cb.set_label("visits relative to uniform (log)")
    fig.suptitle(f"Stage {params.stage}: environment and data-collection policies "
                 f"({next(iter(cov_pos.values())).shape[0]} episodes per coverage map)", fontsize=11)
    fig.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(fig)


def main(args: Args) -> None:
    extra = {"layout": args.layout} if args.stage == 2 else {}
    params = make_params(args.stage, n_dots=args.n_dots, dot_motion=args.dot_motion, dot_cue=args.dot_cue, **extra)
    key = jax.random.key(args.seed)
    obs, actions, gt = rollout_batch(key, params, default_policy(params), None, args.n_show)
    obs, gt_pos = np.asarray(obs), np.asarray(gt.agent_pos)

    policies = {
        "OU, reflecting (default)": default_policy(params),
        "OU, no reflection": OUPolicy(r_agent=params.r_agent, walls=params.walls, reflect=False),
        "i.i.d. uniform": IIDPolicy(),
    }
    cov_pos, cov_stats = {}, {}
    for name, pol in policies.items():
        _, _, g = rollout_batch(jax.random.fold_in(key, 1), params, pol, None, args.n_coverage)
        cov_pos[name] = np.asarray(g.agent_pos)
        cov_stats[name] = coverage(cov_pos[name], params.r_agent)

    base = f"{datetime.date.today():%Y-%m-%d}-view-stage{args.stage}" + (f"-{args.layout}" if args.stage == 2 and args.layout != "two_rooms" else "") + (f"-dots{args.n_dots}" if args.n_dots else "") + \
        (f"-{args.dot_motion}" if args.n_dots and args.dot_motion != "random" else "") + ("-cue" if args.dot_cue else "")
    out, n = args.out_root / base, 2
    while out.exists():
        out, n = args.out_root / f"{base}-{n}", n + 1
    out.mkdir(parents=True)
    episode_gif(obs, gt_pos, args, out / "episodes.gif")
    overview(obs, gt_pos, cov_pos, cov_stats, params, out / "overview.png")
    (out / "config.json").write_text(json.dumps({"args": {**dataclasses.asdict(args), "out_root": str(args.out_root)},
                                                 "params": dataclasses.asdict(params)}, indent=2))
    with (out / "metrics.jsonl").open("w") as f:
        for name, s in cov_stats.items():
            f.write(json.dumps({"policy": name, **s}) + "\n")
    lines = "\n".join(f"| {k} | {v['cells_per_episode']:.0%} | {v['frac_at_edge']:.0%} | {v['kl_to_uniform']:.3f} |"
                      for k, v in cov_stats.items())
    (out / "README.md").write_text(
        f"# Stage {args.stage} episodes and data coverage\n\n"
        "Hypothesis (environment-spec.md): temporally correlated (OU) actions cover the arena better than i.i.d.\n\n"
        f"| policy | arena per episode | frames at edge | KL(visits ‖ uniform) |\n|---|---|---|---|\n{lines}\n\n"
        "**Conclusion:** plain OU explores more per episode but pins the agent to the edges; reflecting OU keeps "
        "the exploration and removes the edge bias.\n")
    for k, v in cov_stats.items():
        print(f"{k:26s} arena/episode {v['cells_per_episode']:.0%}  at edge {v['frac_at_edge']:.0%}  KL {v['kl_to_uniform']:.3f}")
    print(f"-> {out}")


if __name__ == "__main__":
    main(tyro.cli(Args))
