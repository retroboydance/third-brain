"""GIF: what a masked-patch model imagines under the hidden patches, as the masking dial turns.

    uv run python scripts/viz/demo_masked.py <run> [<run> ...] [--names global local]

For 4 held-out mazes, the hidden fraction sweeps from 5% to 90% (the same noise field, so the
hidden region grows smoothly). Columns: what the model sees | each model's imagination | the
real maze. Imagination: the predictor's latent μ for each hidden patch, shown as the patch from
the training mazes whose true latent at that position is nearest to μ (1-NN decoder: no linear
assumption, and every patch shown is a real one). Red boxes mark imagined patches; the % under
each panel is how many hidden patches got the wall/no-wall right.

Also writes final.png: that accuracy against the hidden fraction over 256 held-out frames, with
two baselines (copy the nearest visible patch; always "no wall"), and README.md.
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
import masked_patches as mp  # noqa: E402
from third_brain.data.masks import hidden_mask  # noqa: E402
from third_brain.models.patch import patchify  # noqa: E402


@dataclasses.dataclass(frozen=True)
class Args:
    runs: tyro.conf.Positional[tuple[pathlib.Path, ...]]
    names: tuple[str, ...] | None = None
    n_mazes: int = 4
    n_bank: int = 768  # training-maze frames for the nearest-neighbour decoder
    n_eval: int = 256  # held-out frames for final.png
    fps: int = 3
    out_root: pathlib.Path = pathlib.Path("experiments")


RATIOS_GIF = np.round(np.linspace(0.05, 0.9, 18), 3)
RATIOS_CURVE = np.round(np.linspace(0.1, 0.9, 9), 2)


def load(run: pathlib.Path):
    cfg = json.loads((run / "config.json").read_text())
    defaults = {f.name: f.default for f in dataclasses.fields(mp.Args)}
    a = mp.Args(**{k: cfg.get(k, defaults[k]) for k in (*mp.MODEL_KEYS, "mask_scale", "maze_layouts")})
    model = mp.make_model(a)
    _, abstract = nnx.split(model)
    nnx.update(model, ocp.StandardCheckpointer().restore((run / "checkpoint").resolve(), abstract))
    return model, a


def unpatch(p: np.ndarray, g: int = 8, s: int = 8) -> np.ndarray:
    return p.reshape(g, g, s, s, 3).transpose(0, 2, 1, 3, 4).reshape(g * s, g * s, 3)


def nearest_visible_copy(wall, vis, g=8):
    return mp.nearest_visible_copy(wall, vis, g)


def main(args: Args) -> pathlib.Path:
    names = args.names or tuple(r.name for r in args.runs)
    base = f"{datetime.date.today():%Y-%m-%d}-demo-masked"
    out, i = args.out_root / base, 2
    while out.exists():
        out, i = args.out_root / f"{base}-{i}", i + 1
    out.mkdir(parents=True)
    models = [load(r) for r in args.runs]
    a0 = models[0][1]
    p_tr, p_te = mp.maze_params(a0, 0), mp.maze_params(a0, 1)
    s_bank = mp.sample_states(jax.random.key(21), p_tr, args.n_bank)
    x_bank = mp.render_batch(s_bank, p_tr)
    w_bank, _ = mp.labels(s_bank, p_tr, 8)
    px_bank = np.asarray(patchify(jnp.asarray(x_bank, jnp.float32) / 255, 8))  # (Nb, P, 192)
    s_te = mp.sample_states(jax.random.key(22), p_te, args.n_eval)
    x_te = mp.render_batch(s_te, p_te)
    w_te, _ = mp.labels(s_te, p_te, 8)
    px_te = np.asarray(patchify(jnp.asarray(x_te, jnp.float32) / 255, 8))  # (N, P, 192)
    fields = jax.random.split(jax.random.key(23), args.n_eval)

    def masks(ratio):  # (N, P) visible; nested in the ratio for each frame
        return ~np.asarray(jax.vmap(lambda k: hidden_mask(k, 8, ratio, a0.mask_scale))(fields))

    results = {}
    for (model, a), name in zip(models, names):
        enc = nnx.jit(lambda m, x: m.encoder(x.astype(jnp.float32) / 255.0))
        pred = nnx.jit(lambda m, x, v: m.predictor(m.encoder(x.astype(jnp.float32) / 255.0, v), v)[0])
        z_bank = np.concatenate([np.asarray(enc(model, x_bank[i:i + 128])) for i in range(0, len(x_bank), 128)])  # (Nb, P, D)

        def imagine(x, vis):
            mu = np.concatenate([np.asarray(pred(model, x[i:i + 128], jnp.asarray(vis[i:i + 128])))
                                 for i in range(0, len(x), 128)])  # (N, P, D)
            zb = z_bank.transpose(1, 0, 2)  # (P, Nb, D)
            d = (zb ** 2).sum(-1)[None] - 2 * np.einsum("npd,pbd->npb", mu, zb)  # (N, P, Nb), up to ‖μ‖²
            nn = d.argmin(-1)  # (N, P): nearest training frame, same position
            P = np.arange(64)[None]
            return px_bank[nn, P], w_bank[nn, P]  # (N, P, 192), (N, P)

        gif, curve = [], []
        for r in RATIOS_GIF:
            vis = masks(r)[: args.n_mazes]
            px, wl = imagine(x_te[: args.n_mazes], vis)
            img = np.where(vis[..., None], px_te[: args.n_mazes], px)
            acc = [float((wl[j] == w_te[j])[~vis[j]].mean()) for j in range(args.n_mazes)]
            gif.append(dict(img=img, vis=vis, acc=acc))
        for r in RATIOS_CURVE:
            vis = masks(r)
            _, wl = imagine(x_te, vis)
            hid = ~vis
            curve.append(dict(ratio=float(r), imagined=float((wl == w_te)[hid].mean()),
                              copy=float((nearest_visible_copy(w_te, vis) == w_te)[hid].mean()),
                              majority=float(1 - w_te[hid].mean())))
        results[name] = dict(gif=gif, curve=curve)
        print(name, [(c["ratio"], round(c["imagined"], 3), round(c["copy"], 3)) for c in curve], flush=True)

    # ---- GIF
    cols = ["what the model sees", *[f"imagined: {n}" for n in names], "real maze"]
    n = args.n_mazes
    fig, axes = plt.subplots(n, len(cols), figsize=(2.3 * len(cols), 2.45 * n + 0.6))
    frames = list(range(len(RATIOS_GIF))) + [len(RATIOS_GIF) - 1] * args.fps * 2

    def draw(f):
        k = frames[f]
        vis = results[names[0]]["gif"][k]["vis"]
        for j in range(n):
            hid = ~vis[j].reshape(8, 8)
            shade = np.kron(hid, np.ones((8, 8)))[..., None]
            seen = unpatch(px_te[j]) * (1 - shade) + 0.45 * shade
            panels = [seen, *[unpatch(results[nm]["gif"][k]["img"][j]) for nm in names], unpatch(px_te[j])]
            for c, im in enumerate(panels):
                ax = axes[j, c]
                ax.clear()
                ax.imshow(np.clip(im, 0, 1), interpolation="nearest")
                ax.set_xticks([]), ax.set_yticks([])
                if 0 < c <= len(names):
                    for yy, xx in zip(*np.nonzero(hid)):
                        ax.add_patch(plt.Rectangle((xx * 8 - 0.5, yy * 8 - 0.5), 8, 8, fill=False, ec="#c8102e", lw=0.6))
                    ax.set_xlabel(f"walls right: {results[names[c - 1]]['gif'][k]['acc'][j]:.0%}", fontsize=8)
                if j == 0:
                    ax.set_title(cols[c], fontsize=9)
        fig.suptitle(f"Held-out mazes: {RATIOS_GIF[k]:.0%} of patches hidden", fontsize=11)

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    FuncAnimation(fig, draw, frames=len(frames)).save(out / "imagination.gif", writer=PillowWriter(fps=args.fps))
    plt.close(fig)

    # ---- curve
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for nm, col in zip(names, ("#c8102e", "#1f5fa8", "#2a7f3e", "#8a3ab9")):
        c = results[nm]["curve"]
        ax.plot([e["ratio"] for e in c], [e["imagined"] for e in c], "o-", color=col, lw=2, label=f"imagined: {nm}")
    c = results[names[0]]["curve"]
    ax.plot([e["ratio"] for e in c], [e["copy"] for e in c], "k--", label="copy nearest visible patch")
    ax.plot([e["ratio"] for e in c], [e["majority"] for e in c], "k:", label='always "no wall"')
    ax.set_xlabel("fraction of patches hidden")
    ax.set_ylabel("hidden patches: wall / no wall right")
    ax.set_title(f"{args.n_eval} held-out mazes (1-NN decoder)", fontsize=9)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "final.png", dpi=110)
    plt.close(fig)

    rows = "\n".join(f"| {e['ratio']:.0%} | " + " | ".join(f"{results[nm]['curve'][i]['imagined']:.3f}" for nm in names)
                     + f" | {e['copy']:.3f} | {e['majority']:.3f} |" for i, e in enumerate(c))
    (out / "README.md").write_text(
        "# Demo: what masked-patch models imagine under hidden patches\n\n"
        f"Runs: {', '.join(f'`{r}` ({nm})' for r, nm in zip(args.runs, names))}.\n\n"
        "Imagined patch = the training-maze patch (same position) whose true latent is nearest the predicted μ. "
        "Accuracy = wall / no-wall right on hidden patches, held-out mazes.\n\n"
        "| hidden | " + " | ".join(names) + " | copy nearest visible | always no wall |\n|---|" + "---|" * (len(names) + 2)
        + "\n" + rows + "\n\n`imagination.gif`, `final.png`.\n")
    print(f"-> {out}")
    return out


if __name__ == "__main__":
    main(tyro.cli(Args))
