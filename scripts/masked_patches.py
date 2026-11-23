"""Masked-patch JEPA, step 1: on procedural mazes (theory-notes §13). No dynamics yet.

    uv run python scripts/masked_patches.py                                   # per-position SIGReg (default)
    uv run python scripts/masked_patches.py --sigreg-on pooled                # the comparison
    uv run python scripts/masked_patches.py --mask-ratio 0.1 0.3              # the masking dial (fraction hidden)
    uv run python scripts/masked_patches.py --mask-scale 0                    # independent random patches, not blobs
    uv run python scripts/masked_patches.py --eval-only <run dir> --eval-ratios 0.1 0.3 0.5 0.7 0.9

Trains on single frames from the training maze bank (agent at a random free position).
Evaluates on held-out mazes (maze_seed = 1), at step 0 (random-init baseline) and every
`eval_every` steps. Ground truth (wall pixels, agent position) is used for probes only.

  wall      ridge probe, patch latent -> "patch contains wall" (fit on training mazes, shared
            over positions), accuracy on held-out mazes. Raw pixels decode this trivially;
            the question is whether training *keeps* it (the whole-frame encoder didn't).
  agent     ridge probe, patch latent -> "agent in this patch"; the frame's argmax patch.
  inpaint   hide patches (ratio from --eval-ratios), predict their latents (μ), read walls off
            μ with the wall probe. The real test of maze knowledge: the hidden pixels never
            reach the model. Baselines: majority, and copying the nearest visible patch's
            label (local continuity); ceiling: the probe on the true latents of those patches.
  sigma     calibration (mean σ² vs mean squared error on hidden patches); σ² on wall vs
            empty hidden patches; rank correlation of σ² with the error, patch by patch.
"""

from __future__ import annotations

import dataclasses
import datetime
import json
import pathlib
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

from third_brain.data.masks import batch_visible  # noqa: E402
from third_brain.env import render, reset, stage2  # noqa: E402
from third_brain.losses.masked import masked_losses  # noqa: E402
from third_brain.losses.sigreg import SIGRegConfig  # noqa: E402
from third_brain.models.patch import MaskedJEPA, patchify  # noqa: E402
from third_brain.probes import fit_ridge  # noqa: E402


@dataclasses.dataclass(frozen=True)
class Args:
    steps: int = 20_000
    batch: int = 128
    lr: float = 1e-3
    weight_decay: float = 0.05
    warmup: int = 1000
    grad_clip: float = 1.0
    lam: float = 0.05  # LeJEPA default
    sigreg_on: str = "per_position"  # or "pooled"
    num_slices: int = 256
    mask_ratio: tuple[float, float] = (0.25, 0.6)  # the dial: fraction of patches hidden, drawn per frame from this range
    mask_scale: float = 1.0  # blob size in patches (0 = independent random patches)
    latent_dim: int = 32
    patch: int = 8
    width: int = 128
    depth: int = 4
    pred_depth: int = 3
    heads: int = 4
    encoder_radius: int = -1  # -1 global attention; r ≥ 0 local (0: a latent sees only its own patch)
    maze_layouts: int = 512
    seed: int = 0
    log_every: int = 100
    eval_every: int = 2000
    eval_ratios: tuple[float, ...] = (0.25, 0.5, 0.75)
    n_probe_train: int = 1024  # frames from the training bank to fit the probes
    n_probe_test: int = 512  # frames from held-out mazes
    out_root: pathlib.Path = pathlib.Path("experiments")
    eval_only: pathlib.Path | None = None  # a trained run: re-evaluate (e.g. other --eval-ratios), write eval.json there


MODEL_KEYS = ("latent_dim", "patch", "width", "depth", "pred_depth", "heads", "encoder_radius")


def make_model(a: Args, seed: int = 0) -> MaskedJEPA:
    return MaskedJEPA(a.latent_dim, a.patch, a.width, a.depth, a.pred_depth, a.heads, encoder_radius=a.encoder_radius,
                      rngs=nnx.Rngs(seed))


def maze_params(a: Args, maze_seed: int):
    return stage2(layout="procedural", maze_layouts=a.maze_layouts, maze_seed=maze_seed)


def sample_states(key, params, n):
    return jax.vmap(lambda k: reset(k, params)[0])(jax.random.split(key, n))


def render_batch(states, params):
    return jax.vmap(lambda s: render(s, params))(states)  # (N, 64, 64, 3) uint8


# ---------------------------------------------------------------- ground truth (evaluation only)

def labels(states, params, patch: int):
    """Per-patch wall label (N, P) bool and agent patch index (N,), from geometry and a render
    with the agent moved off the arena."""
    off = states.replace(agent_pos=jnp.full_like(states.agent_pos, -10.0))
    img = np.asarray(render_batch(off, params)).astype(np.int16)  # (N, S, S, 3)
    wall = np.asarray(params.wall_colour) * 255
    is_wall = (np.abs(img - wall).max(-1) <= 12).astype(np.float32)[..., None]  # (N, S, S, 1)
    count = np.asarray(patchify(jnp.asarray(is_wall), patch)).sum(-1)  # (N, P)
    g = params.image_size // patch
    p = np.asarray(states.agent_pos)  # (N, 2), y up
    col = np.clip((p[:, 0] * g).astype(int), 0, g - 1)
    row = np.clip(((1 - p[:, 1]) * g).astype(int), 0, g - 1)
    return count >= 4, row * g + col


def nearest_visible_copy(wall: np.ndarray, visible: np.ndarray, g: int) -> np.ndarray:
    """Baseline: each hidden patch takes the wall label of the nearest visible patch. (N, P)."""
    rc = np.stack(np.divmod(np.arange(g * g), g), -1)  # (P, 2)
    dist = np.sqrt(((rc[:, None] - rc[None]) ** 2).sum(-1))  # (P, P)
    d = np.where(visible[:, None, :], dist[None], np.inf)  # (N, P, P): from p to visible q
    q = d.argmin(-1)  # (N, P)
    return np.take_along_axis(wall, q, 1)


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


# ---------------------------------------------------------------- evaluation

def evaluate(model: MaskedJEPA, a: Args, ratios, key_seed: int = 123, keep_examples: bool = False) -> dict:
    p_tr, p_te = maze_params(a, 0), maze_params(a, 1)
    s_tr = sample_states(jax.random.key(key_seed), p_tr, a.n_probe_train)
    s_te = sample_states(jax.random.key(key_seed + 1), p_te, a.n_probe_test)
    x_tr, x_te = render_batch(s_tr, p_tr), render_batch(s_te, p_te)
    w_tr, ag_tr = labels(s_tr, p_tr, a.patch)
    w_te, ag_te = labels(s_te, p_te, a.patch)
    g = p_tr.image_size // a.patch

    enc = nnx.jit(lambda m, x: m.encoder(x.astype(jnp.float32) / 255.0))
    pred = nnx.jit(lambda m, x, v: m.predictor(m.encoder(x.astype(jnp.float32) / 255.0, v), v))

    def encode(x):
        return np.concatenate([np.asarray(enc(model, x[i:i + 256])) for i in range(0, len(x), 256)])  # (N, P, D)

    z_tr, z_te = encode(x_tr), encode(x_te)
    D = z_tr.shape[-1]
    out = {}
    # wall probe (latents) and pixel baseline
    wp = fit_ridge(z_tr.reshape(-1, D), w_tr.reshape(-1, 1).astype(float))
    wall_hat = wp.predict(z_te.reshape(-1, D)).reshape(w_te.shape)  # (N, P)
    out["wall_acc"] = float(((wall_hat > 0.5) == w_te).mean())
    out["wall_majority"] = float(max(w_te.mean(), 1 - w_te.mean()))
    px_tr = np.asarray(patchify(jnp.asarray(x_tr, jnp.float32) / 255, a.patch))
    px_te = np.asarray(patchify(jnp.asarray(x_te, jnp.float32) / 255, a.patch))
    pp = fit_ridge(px_tr.reshape(-1, px_tr.shape[-1]), w_tr.reshape(-1, 1).astype(float))
    out["wall_acc_pixels"] = float(((pp.predict(px_te.reshape(-1, px_te.shape[-1])).reshape(w_te.shape) > 0.5) == w_te).mean())
    # agent probe
    onehot = np.zeros(w_tr.shape)
    onehot[np.arange(len(ag_tr)), ag_tr] = 1
    ap = fit_ridge(z_tr.reshape(-1, D), onehot.reshape(-1, 1))
    out["agent_acc"] = float((ap.predict(z_te.reshape(-1, D)).reshape(w_te.shape).argmax(1) == ag_te).mean())
    out["agent_chance"] = 1.0 / (g * g)
    # target-latent spread: per-position std, averaged (SIGReg aims for 1)
    out["z_std_per_position"] = float(z_te.std(0).mean())
    out["z_std_pooled"] = float(z_te.reshape(-1, D).std(0).mean())
    # inpainting at each mask ratio
    examples = None
    for r in ratios:
        vis = np.asarray(batch_visible(jax.random.key(key_seed + 7), len(x_te), g, r, r, a.mask_scale))  # (N, P)
        mus, lvs = [], []
        for i in range(0, len(x_te), 256):
            mu, lv = pred(model, x_te[i:i + 256], jnp.asarray(vis[i:i + 256]))
            mus.append(np.asarray(mu)), lvs.append(np.asarray(lv))
        mu, lv = np.concatenate(mus), np.concatenate(lvs)  # (N, P, D)
        hid = ~vis
        inp = wp.predict(mu.reshape(-1, D)).reshape(w_te.shape)  # (N, P)
        copy = nearest_visible_copy(w_te, vis, g)
        err2 = ((mu - z_te) ** 2).mean(-1)  # (N, P)
        var = np.exp(lv).mean(-1)  # (N, P)
        tag = f"r{r:g}"
        out[f"inpaint_wall_acc_{tag}"] = float(((inp > 0.5) == w_te)[hid].mean())
        out[f"inpaint_copy_baseline_{tag}"] = float((copy == w_te)[hid].mean())
        out[f"inpaint_majority_{tag}"] = float(max(w_te[hid].mean(), 1 - w_te[hid].mean()))
        out[f"inpaint_ceiling_{tag}"] = float(((wall_hat > 0.5) == w_te)[hid].mean())
        out[f"inpaint_mse_{tag}"] = float(err2[hid].mean())
        out[f"sigma2_mean_{tag}"] = float(var[hid].mean())
        out[f"sigma2_wall_{tag}"] = float(var[hid & w_te].mean())
        out[f"sigma2_empty_{tag}"] = float(var[hid & ~w_te].mean())
        out[f"sigma_err_spearman_{tag}"] = spearman(var[hid], err2[hid])
        if keep_examples and examples is None:
            examples = dict(x=np.asarray(x_te[:6]), vis=vis[:6], wall=w_te[:6], wall_true_probe=wall_hat[:6],
                            inpaint=np.where(vis[:6], wall_hat[:6], inp[:6]), var=np.where(vis[:6], np.nan, var[:6]),
                            ratio=r)
    if keep_examples:
        out["_examples"] = examples
    return out


def plot_examples(ex: dict, g: int, path: pathlib.Path):
    n = len(ex["x"])
    fig, axes = plt.subplots(5, n, figsize=(1.9 * n, 9.4))
    rows = ["frame, hidden patches greyed", "true wall patches (ground truth)", "walls read from the TRUE latents", "walls read from PREDICTED latents\n(hidden patches only predicted)", "predictor σ² (hidden patches)"]
    for j in range(n):
        img = ex["x"][j].astype(float) / 255
        hid = ~ex["vis"][j].reshape(g, g)
        shade = np.kron(hid, np.ones((img.shape[0] // g, img.shape[0] // g)))[..., None]
        axes[0, j].imshow(img * (1 - 0.75 * shade) + 0.4 * shade)
        axes[1, j].imshow(ex["wall"][j].reshape(g, g), vmin=0, vmax=1, cmap="gray_r")
        axes[2, j].imshow(ex["wall_true_probe"][j].reshape(g, g), vmin=0, vmax=1, cmap="gray_r")
        axes[3, j].imshow(ex["inpaint"][j].reshape(g, g), vmin=0, vmax=1, cmap="gray_r")
        for yy, xx in zip(*np.nonzero(hid)):
            axes[3, j].add_patch(plt.Rectangle((xx - 0.5, yy - 0.5), 1, 1, fill=False, ec="#c8102e", lw=0.8))
        axes[4, j].imshow(ex["var"][j].reshape(g, g), cmap="magma")
        for i in range(5):
            axes[i, j].set_xticks([]), axes[i, j].set_yticks([])
    for i, t in enumerate(rows):
        axes[i, 0].set_ylabel(t, fontsize=7)
    fig.suptitle(f"Held-out mazes, {ex['ratio']:.0%} of patches hidden (red boxes: predicted)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------- training

def train(a: Args) -> pathlib.Path:
    loc = "" if a.encoder_radius < 0 else f"-local{a.encoder_radius}"
    tag = f"{a.sigreg_on}{loc}-r{a.mask_ratio[0]:g}-{a.mask_ratio[1]:g}-sc{a.mask_scale:g}-s{a.seed}"
    base = f"{datetime.date.today():%Y-%m-%d}-masked-patches-{tag}"
    out, i = a.out_root / base, 2
    while out.exists():
        out, i = a.out_root / f"{base}-{i}", i + 1
    out.mkdir(parents=True)
    (out / "config.json").write_text(json.dumps({k: (str(v) if isinstance(v, pathlib.Path) else v)
                                                 for k, v in dataclasses.asdict(a).items()}, indent=2))
    model = make_model(a, a.seed)
    warmup = min(a.warmup, max(a.steps // 10, 1))  # short runs: warm up for 10% of the run
    sched = optax.warmup_cosine_decay_schedule(0.0, a.lr, warmup, a.steps, end_value=a.lr / 100)
    opt = nnx.Optimizer(model, optax.chain(optax.clip_by_global_norm(a.grad_clip),
                                           optax.adamw(sched, weight_decay=a.weight_decay)), wrt=nnx.Param)
    params = maze_params(a, 0)
    g = params.image_size // a.patch
    sig_cfg = SIGRegConfig(num_slices=a.num_slices)

    @nnx.jit
    def step(model, opt, key):
        k_s, k_m, k_sig = jax.random.split(key, 3)
        x = render_batch(sample_states(k_s, params, a.batch), params).astype(jnp.float32) / 255.0  # (B, 64, 64, 3)
        vis = batch_visible(k_m, a.batch, g, a.mask_ratio[0], a.mask_ratio[1], a.mask_scale)  # (B, P)
        (_, m), grads = nnx.value_and_grad(
            lambda mdl: masked_losses(mdl, k_sig, x, vis, a.lam, a.sigreg_on, sig_cfg), has_aux=True)(model)
        opt.update(model, grads)
        return {**m, "grad_norm": optax.tree.norm(grads)}

    log = (out / "metrics.jsonl").open("a")

    def write(row):
        log.write(json.dumps(row) + "\n")
        log.flush()

    ev = evaluate(model, a, a.eval_ratios)
    write({"kind": "eval", "step": 0, **ev})
    print(f"step 0 (random init): wall {ev['wall_acc']:.3f}, agent {ev['agent_acc']:.3f}, "
          f"inpaint@{a.eval_ratios[0]:g} {ev[f'inpaint_wall_acc_r{a.eval_ratios[0]:g}']:.3f}", flush=True)
    key, t0 = jax.random.key(a.seed + 1000), time.time()
    for s in range(1, a.steps + 1):
        key, k = jax.random.split(key)
        m = step(model, opt, k)
        if s % a.log_every == 0:
            row = {"kind": "train", "step": s, **{k_: float(v) for k_, v in m.items()}, "sec": time.time() - t0}
            write(row)
            print(f"step {s}: loss {row['loss']:.4f} pred {row['pred']:.4f} sigreg {row['sigreg']:.3f} "
                  f"σ-bias {row['sigma_bias']:+.3f} ({row['sec']:.0f}s)", flush=True)
        if s % a.eval_every == 0 or s == a.steps:
            ev = evaluate(model, a, a.eval_ratios, keep_examples=(s == a.steps))
            examples = ev.pop("_examples", None)
            write({"kind": "eval", "step": s, **ev})
            r0 = f"r{a.eval_ratios[0]:g}"
            print(f"  eval: wall {ev['wall_acc']:.3f} (majority {ev['wall_majority']:.3f}), agent {ev['agent_acc']:.3f}, "
                  f"inpaint {ev[f'inpaint_wall_acc_{r0}']:.3f} (copy {ev[f'inpaint_copy_baseline_{r0}']:.3f}, "
                  f"ceiling {ev[f'inpaint_ceiling_{r0}']:.3f})", flush=True)
    log.close()
    ckpt = ocp.StandardCheckpointer()
    ckpt.save((out / "checkpoint").resolve(), nnx.state(model))
    ckpt.wait_until_finished()
    if examples is not None:
        plot_examples(examples, g, out / "inpainting.png")
    plot_curves(out)
    write_readme(out, a)
    print(f"-> {out}")
    return out


def plot_curves(out: pathlib.Path):
    rows = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
    tr = [r for r in rows if r["kind"] == "train"]
    ev = [r for r in rows if r["kind"] == "eval"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    st = [r["step"] for r in tr]
    for k in ("pred", "sigreg", "sigma_nll"):
        axes[0].plot(st, [r[k] for r in tr], label=k)
    axes[0].set_yscale("symlog", linthresh=0.1)
    axes[0].set_title("training losses", fontsize=9)
    axes[0].legend(fontsize=7)
    es = [r["step"] for r in ev]
    axes[1].plot(es, [r["wall_acc"] for r in ev], "o-", label="walls from latents")
    axes[1].plot(es, [r["agent_acc"] for r in ev], "o-", label="agent patch from latents")
    axes[1].plot(es, [r["wall_majority"] for r in ev], "k:", label="wall majority")
    axes[1].set_title("held-out mazes: what the latents keep", fontsize=9)
    axes[1].legend(fontsize=7)
    ratios = sorted({k.split("_r")[-1] for k in ev[-1] if k.startswith("inpaint_wall_acc_")}, key=float)
    for r in ratios:
        line, = axes[2].plot(es, [e[f"inpaint_wall_acc_r{r}"] for e in ev], "o-", label=f"predicted, {float(r):.0%} hidden")
        axes[2].plot(es, [e[f"inpaint_copy_baseline_r{r}"] for e in ev], ":", color=line.get_color(), label="copy nearest visible")
    axes[2].set_title("walls in HIDDEN patches (inpainting)", fontsize=9)
    axes[2].legend(fontsize=6)
    for ax in axes[1:]:
        ax.set_xlabel("step")
    fig.tight_layout()
    fig.savefig(out / "curves.png", dpi=110)
    plt.close(fig)


def write_readme(out: pathlib.Path, a: Args):
    rows = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
    ev = [r for r in rows if r["kind"] == "eval"]
    first, last = ev[0], ev[-1]
    lines = ["| metric | random init (step 0) | trained |", "|---|---|---|"]
    for k in [k for k in last if k not in ("kind", "step")]:
        lines.append(f"| {k} | {first.get(k, float('nan')):.3f} | {last[k]:.3f} |")
    (out / "README.md").write_text(
        f"# Masked-patch JEPA, step 1:, SIGReg {a.sigreg_on}, mask ratio {a.mask_ratio}, scale {a.mask_scale}\n\n"
        "**Hypothesis (§13):** predicting hidden patch latents forces the patch latents to carry the maze "
        "(walls), on mazes never seen in training, while keeping the agent.\n\n"
        "Held-out mazes (maze_seed = 1). Probes fit on training mazes. Inpainting: walls read (with the wall probe) "
        "from the *predicted* latents of hidden patches; `copy` = nearest visible patch's label; `ceiling` = the "
        "probe on the true latents of the same patches.\n\n" + "\n".join(lines) +
        "\n\nPlots: `curves.png`, `inpainting.png`.\n\n**Conclusion:** (to fill in)\n")


def eval_only(a: Args):
    run = a.eval_only
    cfg = json.loads((run / "config.json").read_text())
    defaults = {f.name: f.default for f in dataclasses.fields(Args)}  # keys added later: missing = default
    a2 = dataclasses.replace(a, **{k: cfg.get(k, defaults[k]) for k in (*MODEL_KEYS, "mask_scale", "maze_layouts")})
    model = make_model(a2)
    graphdef, abstract = nnx.split(model)
    nnx.update(model, ocp.StandardCheckpointer().restore((run / "checkpoint").resolve(), abstract))
    ev = evaluate(model, a2, a.eval_ratios)
    (run / f"eval-{'-'.join(f'{r:g}' for r in a.eval_ratios)}.json").write_text(json.dumps(ev, indent=2))
    for r in a.eval_ratios:
        t = f"r{r:g}"
        print(f"{r:.0%} hidden: inpaint {ev[f'inpaint_wall_acc_{t}']:.3f} (copy {ev[f'inpaint_copy_baseline_{t}']:.3f}, "
              f"majority {ev[f'inpaint_majority_{t}']:.3f}, ceiling {ev[f'inpaint_ceiling_{t}']:.3f}), "
              f"σ² wall/empty {ev[f'sigma2_wall_{t}']:.3f}/{ev[f'sigma2_empty_{t}']:.3f}")


if __name__ == "__main__":
    args = tyro.cli(Args)
    eval_only(args) if args.eval_only else train(args)
