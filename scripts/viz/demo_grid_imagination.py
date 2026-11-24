"""GIF: two grid world models imagining the same held-out episodes, side by side.

    uv run python scripts/viz/demo_grid_imagination.py <run A> <run B> --names "grid-P0" "grid-P3"

Each row: one held-out episode (the evaluation episodes of scripts/grid_world_model.py). Columns: the
real frames, each model's open-loop imagination from frame 0 with the true actions (grids decoded by
the nearest training-maze patch, as in the evaluation), and the paths on the real maze (real white,
model A red, model B orange). Writes <out>/imagination_compare.gif and README.md.
"""

from __future__ import annotations

import dataclasses
import datetime
import json
import pathlib
import sys

import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import orbax.checkpoint as ocp  # noqa: E402
import tyro  # noqa: E402
from flax import nnx  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import grid_world_model as gw  # noqa: E402
from third_brain.data import default_policy, rollout_batch  # noqa: E402
from third_brain.models.patch import patchify  # noqa: E402


@dataclasses.dataclass(frozen=True)
class Args:
    runs: tyro.conf.Positional[tuple[pathlib.Path, ...]]
    names: tuple[str, ...] | None = None
    episodes: tuple[int, ...] = (0, 1, 2, 3)  # which evaluation episodes
    steps: int = 32
    fps: int = 4
    out_root: pathlib.Path = pathlib.Path("experiments")


def load(run: pathlib.Path):
    cfg = json.loads((run / "config.json").read_text())
    defaults = {f.name: f.default for f in dataclasses.fields(gw.Args)}
    a = dataclasses.replace(gw.Args(), **{k: cfg.get(k, defaults[k]) for k in (*gw.MODEL_KEYS, "maze_layouts")})
    m = gw.make_model(a)
    _, abstract = nnx.split(m)
    nnx.update(m, ocp.StandardCheckpointer().restore((run / "checkpoint").resolve(), abstract))
    return m, a


def main(args: Args) -> pathlib.Path:
    names = args.names or tuple(r.name for r in args.runs)
    base = f"{datetime.date.today():%Y-%m-%d}-demo-grid-imagination"
    out, i = args.out_root / base, 2
    while out.exists():
        out, i = args.out_root / f"{base}-{i}", i + 1
    out.mkdir(parents=True)
    models = [load(r) for r in args.runs]
    a0 = models[0][1]
    p_tr, p_te = gw.maze_params(a0, 0), gw.maze_params(a0, 1)
    pol = default_policy(p_tr)
    T = args.steps
    obs, act, gt = rollout_batch(jax.random.key(778), p_te, pol, T, 64)  # the evaluation episodes
    sel = np.array(args.episodes)
    obs, act, true_pos = np.asarray(obs)[sel], jnp.asarray(act)[sel], np.asarray(gt.agent_pos)[sel]
    ob, _, gb = rollout_batch(jax.random.key(777), p_tr, pol, T, a0.bank_episodes)  # decoder bank (as the evaluation)
    pxb = np.asarray(patchify(jnp.asarray(ob, jnp.float32).reshape(-1, *ob.shape[2:]) / 255, a0.patch))
    wb, _ = gw.mp.labels(gw.wall_free_state(jnp.asarray(gb.walls).reshape(-1, *gb.walls.shape[2:])), p_tr, a0.patch)
    imgs, paths = [], []
    for m, a in models:
        enc = nnx.jit(lambda mm, x: mm.encoder(x.astype(jnp.float32) / 255.0))
        f = ob.reshape(-1, *ob.shape[2:])
        zb = np.concatenate([np.asarray(enc(m, f[j:j + 256])) for j in range(0, len(f), 256)])
        dec = gw.Decoder(zb, pxb, wb, p_tr.agent_colour, a.patch)
        z0 = np.asarray(enc(m, jnp.asarray(obs[:, 0])))  # (n, P, D)
        dyn = nnx.jit(lambda mm, zz, aa: mm.dynamics(zz, aa)[0])
        zi = [z0]
        for k in range(T):
            zi.append(np.asarray(dyn(m, jnp.asarray(zi[-1]), act[:, k])))
        zi = np.stack(zi, 1)  # (n, T+1, P, D)
        px, _ = dec.decode(zi.reshape(-1, *zi.shape[2:]))
        imgs.append(px.reshape(len(sel), T + 1, *px.shape[1:]))
        paths.append(dec.agent(px).reshape(len(sel), T + 1, 2))
    n = len(sel)
    cols = ["real", *[f"imagined: {nm}" for nm in names], "paths on the real maze"]
    fig, axes = plt.subplots(n, len(cols), figsize=(2.4 * len(cols), 2.5 * n + 0.6))
    path_cols = ["#e8112d", "#f28e2b", "#2a7f3e"]

    def to_img(xy):
        return xy[..., 0] * 64 - 0.5, (1 - xy[..., 1]) * 64 - 0.5

    def draw(k):
        for j in range(n):
            panels = [obs[j, k] / 255.0, *[np.clip(gw.unpatch(im[j, k]), 0, 1) for im in imgs], obs[j, k] / 255.0]
            for c, im in enumerate(panels):
                ax = axes[j, c]
                ax.clear()
                ax.imshow(im, interpolation="nearest")
                ax.set_xticks([]), ax.set_yticks([])
                if j == 0:
                    ax.set_title(cols[c], fontsize=8)
            ax = axes[j, -1]
            x, y = to_img(true_pos[j, :k + 1])
            ax.plot(x, y, "-", color="white", lw=1.8)
            for pth, col in zip(paths, path_cols):
                x, y = to_img(pth[j, :k + 1])
                ax.plot(x, y, "-", color=col, lw=1.5)
        fig.suptitle(f"Held-out mazes: {k} steps imagined from frame 0 (true actions) · white = real path, "
                     + ", ".join(f"{c} = {nm}" for c, nm in zip(("red", "orange", "green"), names)), fontsize=8)

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    frames = list(range(T + 1)) + [T] * 6
    FuncAnimation(fig, lambda f: draw(frames[f]), frames=len(frames)).save(out / "imagination_compare.gif",
                                                                          writer=PillowWriter(fps=args.fps))
    plt.close(fig)
    errs = {nm: [float(np.nanmean(np.linalg.norm(p[:, k] - true_pos[:, k], axis=-1))) for k in (8, 16, 32) if k <= T]
            for nm, p in zip(names, paths)}
    (out / "README.md").write_text(
        f"# Imagination side by side: {', '.join(names)}\n\nRuns: {', '.join(f'`{r}`' for r in args.runs)}. Held-out "
        f"evaluation episodes {list(args.episodes)} (key 778), {T} steps open loop from frame 0 with the true actions, "
        "decoded by the nearest training-maze patch.\n\nMean position error in these episodes at k = 8 / 16 / 32: "
        + "; ".join(f"{nm} " + " / ".join(f"{e:.3f}" for e in v) for nm, v in errs.items()) + ".\n\n`imagination_compare.gif`.\n")
    print(errs)
    print(f"-> {out}")
    return out


if __name__ == "__main__":
    main(tyro.cli(Args))
