"""Avenue A: learn a step-counting distance d(z, z') = ‖φ(z) − φ(z')‖ on frozen encoder
latents, for every trained world model in a folder (theory-notes §11).

    uv run python scripts/train_distance.py experiments/2026-11-21-m4-variants-stage2
    uv run python scripts/train_distance.py <variants dir> --models mlp --steps 500    # quick look
    uv run python scripts/train_distance.py --help

Training uses only frames and their order (self-supervised, like the world model):
fresh random-policy rollouts each step, transitions (z_t, z_{t+1}) held to d ≤ 1,
random pairs of frames pushed apart (losses/distance.py). The encoder is frozen:
only the cost changes, the world model doesn't (§11 option a).

Evaluation (ground truth, evaluation only): on a lattice of agent positions, the
true minimum number of steps (probes/distance.py, BFS) vs
  learned   d(φ(z(p)), φ(z(goal)))
  latent    ‖z(p) − z(goal)‖ (the current latent planning cost)
  straight  Chebyshev distance / step (the probe/oracle cost: ignores walls)
scored by Spearman ρ, mean relative error (learned only, it's in steps) and greedy
descent success from the other room.

Writes experiments/YYYY-MM-DD-distance-heads[-stage<k>]/<run>/ with checkpoint/,
config.json, metrics.jsonl, eval.json, and at the top level cost_maps.png + README.md.
"""

from __future__ import annotations

import dataclasses
import datetime
import json
import pathlib
import re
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

from third_brain.data import default_policy, rollout_batch  # noqa: E402
from third_brain.env import EnvState, render, reset  # noqa: E402
from third_brain.losses import distance_loss, distance_loss_from_embeddings  # noqa: E402
from third_brain.models import DistanceHead, LayoutDistanceHead, encode_uint8  # noqa: E402
from third_brain.probes import encode_all  # noqa: E402
from third_brain.probes.distance import bfs_steps, greedy_descent, step_lattice  # noqa: E402
from third_brain.train import env_params, load_checkpoint, load_config  # noqa: E402

RUN_RE = re.compile(r"^\d{4}-\d{2}-\d{2}-(?P<model>.+)-s(?P<seed>\d+)$")


@dataclasses.dataclass(frozen=True)
class Args:
    variants: tyro.conf.Positional[pathlib.Path]  # folder of trained runs (YYYY-MM-DD-<model>-s<seed>)
    models: tuple[str, ...] = ("none", "mlp", "invariant-innov")
    steps: int = 3000
    batch_episodes: int = 32
    seq_len: int = 32  # transitions per episode per step
    n_pairs: int = 2048  # random pairs per step
    lr: float = 1e-3
    mu_init: float = 10.0  # penalty multiplier (Lagrange multiplier), adapted by dual ascent
    mu_step: float = 100.0  # μ ← max(0, μ + mu_step · (penalty − tol))
    tol: float = 1e-3  # allowed mean squared edge excess (≈ 3% excess on a typical violating edge)
    out_dim: int = 64
    hidden: int = 256
    asym: bool = False  # quasimetric head (theory-notes §12): ‖Δφ‖ + max relu(Δψ)
    layout: bool = False  # procedural mazes: condition the head on the layout read from a real frame
    cap: float = 0.0  # saturate the pair term at ≈ cap steps (0: off; use e.g. 150 with irreversible steps)
    seed: int = 0
    n_goals: int = 24  # evaluation goals (other room on stage 2)
    n_starts: int = 40  # greedy-descent starts per goal
    log_every: int = 100
    out_root: pathlib.Path = pathlib.Path("experiments")
    eval_only: pathlib.Path | None = None
    eval_maze_seeds: tuple[int, ...] = (0, 1)  # procedural mazes: evaluate on training (0) and held-out (1) layouts
    eval_layouts: int = 8  # layouts per bank  # re-evaluate the heads saved in this folder (no training) into a new folder


def find_runs(folder: pathlib.Path, models) -> list[tuple[str, int, pathlib.Path]]:
    out = []
    for d in sorted(folder.iterdir()):
        m = RUN_RE.match(d.name)
        if m and m["model"] in models and (d / "checkpoint").exists():
            out.append((m["model"], int(m["seed"]), d))
    if not out:
        raise SystemExit(f"no trained runs for {models} in {folder}")
    return out


def train_head(encoder, latent_dim: int, params, args: Args, log) -> tuple[DistanceHead, dict]:
    if args.layout:
        head = LayoutDistanceHead(latent_dim, args.out_dim, args.hidden, rngs=nnx.Rngs(args.seed))
    else:
        head = DistanceHead(latent_dim, args.out_dim, args.hidden, asym=args.asym, rngs=nnx.Rngs(args.seed))
    sched = optax.warmup_cosine_decay_schedule(0.0, args.lr, max(args.steps // 20, 1), args.steps, args.lr / 100)
    opt = nnx.Optimizer(head, optax.adam(sched), wrt=nnx.Param)
    policy = default_policy(params)
    B, T = args.batch_episodes, args.seq_len

    @nnx.jit
    def train_step(head, opt, encoder, mu, key):
        k_data, k_pairs = jax.random.split(key)
        obs, _, _ = rollout_batch(k_data, params, policy, T, B)  # (B, T+1, 64, 64, 3)
        z = jax.lax.stop_gradient(encode_uint8(encoder, obs))  # (B, T+1, D): frozen encoder
        z_t, z_next = z[:, :-1].reshape(B * T, -1), z[:, 1:].reshape(B * T, -1)
        flat = z.reshape(B * (T + 1), -1)
        if params.maze_masks:  # procedural mazes: pairs only within an episode (different mazes aren't connected)
            k_e, k_t = jax.random.split(k_pairs)
            ep = jax.random.randint(k_e, (args.n_pairs, 1), 0, B)
            idx = ep * (T + 1) + jax.random.randint(k_t, (args.n_pairs, 2), 0, T + 1)
        else:
            idx = jax.random.randint(k_pairs, (args.n_pairs, 2), 0, flat.shape[0])
        cap = args.cap if args.cap > 0 else None
        if args.layout:  # layout from one random real frame of each episode, shared by all its states
            k_f = jax.random.fold_in(k_pairs, 9)
            fi = jax.random.randint(k_f, (B,), 0, T + 1)
            frames = obs[jnp.arange(B), fi]  # (B, 64, 64, 3)
            e_of = jnp.repeat(jnp.arange(B), T)  # (B·T,) episode of each transition
            ep_pair = idx[:, 0] // (T + 1)  # (P,) episode of each pair (both ends: same episode)

            def lossf(h):
                e = h.layout(frames)  # (B, layout_dim)
                return distance_loss_from_embeddings(h.distance, h(z_t, e[e_of]), h(z_next, e[e_of]),
                                                     h(flat[idx[:, 0]], e[ep_pair]), h(flat[idx[:, 1]], e[ep_pair]), mu, cap)

            grad_fn = nnx.value_and_grad(lossf, has_aux=True)
        else:
            grad_fn = nnx.value_and_grad(lambda h: distance_loss(h, z_t, z_next, flat[idx[:, 0]], flat[idx[:, 1]], mu, cap),
                                         has_aux=True)
        (loss, aux), grads = grad_fn(head)
        opt.update(head, grads)
        return loss, aux

    mu = jnp.asarray(args.mu_init)
    key = jax.random.key(10_000 + args.seed)  # disjoint from the eval-set seed
    t0 = time.perf_counter()
    for i in range(args.steps):
        loss, aux = train_step(head, opt, encoder, mu, jax.random.fold_in(key, i))
        mu = jnp.maximum(mu + args.mu_step * (aux["penalty"] - args.tol), 0.0)  # dual ascent: up while violated, down when slack
        if i % args.log_every == 0 or i == args.steps - 1:
            row = {"step": i, "loss": float(loss), "mu": float(mu), **{k: float(v) for k, v in aux.items()},
                   "seconds": time.perf_counter() - t0}
            log(row)
    return head, {"mu": float(mu)}


def lattice_frames(params, xs, free):
    cells = np.argwhere(free)  # (N, 2) indices [x, y]
    pos = np.stack([xs[cells[:, 0]], xs[cells[:, 1]]], -1).astype(np.float32)

    def frame(p):
        st = EnvState(agent_pos=p, agent_vel=jnp.zeros(2), goal_pos=jnp.zeros(2), t=jnp.array(0))
        return render(st, params)

    return cells, pos, np.asarray(jax.vmap(frame)(jnp.asarray(pos)))


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def evaluate_keyed(encoder, head, params, args: Args) -> tuple[dict, dict]:
    """Key / gate layouts: directed ground truth over (position, has_key). Two tasks: right → left
    (needs the key and the door; the gate looks like a shortcut but is one-way) and left → right
    (the gate is a real shortcut)."""
    from third_brain.probes.distance import greedy_directed, steps_to, transition_lattice

    lat = transition_lattice(params)
    S, pos = lat["states"], lat["pos"]

    def frame(p, k):
        st = EnvState(agent_pos=p, agent_vel=jnp.zeros(2), goal_pos=jnp.zeros(2), t=jnp.array(0), has_key=k)
        return render(st, params)

    frames = np.asarray(jax.vmap(frame)(jnp.asarray(pos), jnp.asarray(S[:, 0] == 1)))
    z = encode_all(encoder, frames[None])[0]  # (N, D)
    e = np.asarray(jax.jit(head)(jnp.asarray(z)))
    dist = jax.jit(jax.vmap(head.distance, in_axes=(0, None)))
    rng = np.random.default_rng(args.seed)
    step = params.v_max * params.dt
    G = len(lat["xs"])
    off_key = np.linalg.norm(pos - np.asarray(params.key_pos), axis=-1) > params.r_agent + params.key_radius + 0.01
    tasks = {"r2l": (np.where((S[:, 0] == 0) & (pos[:, 0] > 0.55))[0], np.where((S[:, 0] == 1) & (pos[:, 0] < 0.45))[0]),
             # without the key, a goal touching the key is unreachable (touching it takes it): leave those out
             "l2r": (np.where((S[:, 0] == 0) & (pos[:, 0] < 0.45))[0],
                     np.where((S[:, 0] == 0) & (pos[:, 0] > 0.55) & off_key)[0])}
    scores = {k: {f"{m}_{t}": [] for t in tasks for m in ("rho", "success")} for k in ("learned", "latent", "straight")}
    example = None
    for t, (starts_all, goals_all) in tasks.items():
        for gi, g in enumerate(rng.choice(goals_all, args.n_goals // 2, replace=False)):
            true = steps_to(lat, g)
            costs = {"learned": np.asarray(dist(jnp.asarray(e), jnp.asarray(e[g]))),
                     "latent": ((z - z[g]) ** 2).sum(-1), "straight": np.abs(pos - pos[g]).max(-1) / step}
            starts = rng.choice(starts_all, args.n_starts, replace=False)
            ok = np.isfinite(true[starts_all])
            for name, c in costs.items():
                scores[name][f"rho_{t}"].append(spearman(c[starts_all][ok], true[starts_all][ok]))
                scores[name][f"success_{t}"].append(float(np.mean([greedy_directed(c, lat, s, g, 6 * G) for s in starts])))
            if t == "r2l" and gi == 0:
                layer0 = np.where(S[:, 0] == 0)[0]
                example = {"cells": S[layer0, 1:], "G": G, "goal": S[g, 1:], "true": true[layer0],
                           **{k: v[layer0] for k, v in costs.items()}}
    summary = {}
    for name, sc in scores.items():
        summary[name] = {k: float(np.nanmean(v)) for k, v in sc.items()}
        summary[name]["rho"] = (summary[name]["rho_r2l"] + summary[name]["rho_l2r"]) / 2
        summary[name]["success"] = (summary[name]["success_r2l"] + summary[name]["success_l2r"]) / 2
        summary[name]["rel"] = None
    return summary, example


def evaluate_procedural(encoder, head, cfg, args: Args) -> tuple[dict, dict]:
    """Procedural mazes: costs vs true steps on several layouts from the training bank and from a
    held-out bank (mazes never seen in training)."""
    import dataclasses as dc

    out, example = {}, None
    rng = np.random.default_rng(args.seed)
    for ms in args.eval_maze_seeds:
        params = env_params(dc.replace(cfg, data=dc.replace(cfg.data, maze_seed=ms)))
        states = jax.vmap(lambda k: reset(k, params)[0])(jax.random.split(jax.random.key(500 + ms), args.eval_layouts))
        sc = {k: {"rho": [], "success": []} for k in ("learned", "latent", "straight")}
        for li in range(args.eval_layouts):
            w = np.asarray(states.walls[li])
            act = tuple(tuple(map(float, r)) for r in w if r[0] > -5)
            lp = dc.replace(params, walls=act, maze_segments=(), maze_masks=())
            xs, free, offsets, can = step_lattice(lp)
            cells = np.argwhere(free)
            pos = np.stack([xs[cells[:, 0]], xs[cells[:, 1]]], -1).astype(np.float32)

            def frame(q):
                return render(EnvState(agent_pos=q, agent_vel=jnp.zeros(2), goal_pos=jnp.zeros(2), t=jnp.array(0),
                                       walls=jnp.asarray(w)), params)

            lat_frames = np.asarray(jax.vmap(frame)(jnp.asarray(pos)))
            z = encode_all(encoder, lat_frames[None])[0]
            if getattr(head, "layout_cond", False):  # layout from one real frame of this maze (agent anywhere)
                e = head.layout(jnp.asarray(lat_frames[rng.integers(len(lat_frames))]))
                phi = np.asarray(jax.jit(head)(jnp.asarray(z), e))
            else:
                phi = np.asarray(jax.jit(head)(jnp.asarray(z)))
            G = len(xs)
            for g in rng.choice(len(cells), max(args.n_goals // args.eval_layouts, 2), replace=False):
                true = bfs_steps(free, offsets, can, tuple(cells[g]))[tuple(cells.T)]
                costs = {"learned": np.asarray(jax.vmap(head.distance, in_axes=(0, None))(jnp.asarray(phi), jnp.asarray(phi[g]))),
                         "latent": ((z - z[g]) ** 2).sum(-1), "straight": np.abs(pos - pos[g]).max(-1) / (params.v_max * params.dt)}
                ok = np.isfinite(true) & (true > 0)
                starts = rng.choice(np.where(ok)[0], min(args.n_starts, int(ok.sum())), replace=False)
                for name, c in costs.items():
                    sc[name]["rho"].append(spearman(c[ok], true[ok]))
                    grid = np.full((G, G), np.inf)
                    grid[tuple(cells.T)] = c
                    sc[name]["success"].append(float(np.mean([greedy_descent(grid, free, offsets, can, tuple(cells[s0]),
                                                                             tuple(cells[g]), max_steps=4 * G) for s0 in starts])))
                if example is None and ms != 0:
                    example = {"cells": cells, "G": G, "goal": cells[g], "true": true, **costs}
        tag = "train" if ms == 0 else f"heldout{ms}"
        for name, v in sc.items():
            out.setdefault(name, {})[f"rho_{tag}"] = float(np.mean(v["rho"]))
            out[name][f"success_{tag}"] = float(np.mean(v["success"]))
    for name in out:  # headline numbers: held-out layouts
        held = [k for k in out[name] if "heldout" in k]
        out[name]["rho"] = np.mean([out[name][k] for k in held if k.startswith("rho")]) if held else out[name]["rho_train"]
        out[name]["success"] = np.mean([out[name][k] for k in held if k.startswith("success")]) if held else out[name]["success_train"]
        out[name]["rho"], out[name]["success"], out[name]["rel"] = float(out[name]["rho"]), float(out[name]["success"]), None
    return out, example


def evaluate_costs(encoder, head, params, args: Args, cfg=None) -> tuple[dict, dict]:
    """Learned vs latent vs straight-line costs against true step counts on the lattice."""
    if params.maze_masks:
        return evaluate_procedural(encoder, head, cfg, args)
    if params.key_pos:
        return evaluate_keyed(encoder, head, params, args)
    xs, free, offsets, can = step_lattice(params)
    cells, pos, frames = lattice_frames(params, xs, free)
    z = encode_all(encoder, frames[None])[0]  # (N, D)
    phi = np.asarray(jax.jit(head)(jnp.asarray(z))) if head is not None else None
    rng = np.random.default_rng(args.seed)
    two_rooms = params.stage == 2
    right = np.where(pos[:, 0] > 0.5)[0] if two_rooms else np.arange(len(pos))
    left = np.where(pos[:, 0] < 0.5)[0] if two_rooms else np.arange(len(pos))
    goals = rng.choice(right, args.n_goals, replace=False)
    step = params.v_max * params.dt
    G = len(xs)
    scores = {k: {"rho": [], "success": [], "rel": []} for k in ("learned", "latent", "straight")}
    example = None
    for gi, g in enumerate(goals):
        true = bfs_steps(free, offsets, can, tuple(cells[g]))[tuple(cells.T)]  # (N,)
        costs = {
            "latent": ((z - z[g]) ** 2).sum(-1),
            "straight": np.abs(pos - pos[g]).max(-1) / step,
        }
        if phi is not None:
            costs["learned"] = np.sqrt(((phi - phi[g]) ** 2).sum(-1))
        starts = rng.choice(left, args.n_starts, replace=False)
        for name, c in costs.items():
            ok = np.isfinite(true) & (true > 0)
            scores[name]["rho"].append(spearman(c[left][ok[left]], true[left][ok[left]]))
            if name == "learned":
                scores[name]["rel"].append(float(np.mean(np.abs(c[ok] - true[ok]) / true[ok])))
            grid = np.full((G, G), np.inf)
            grid[tuple(cells.T)] = c
            succ = [greedy_descent(grid, free, offsets, can, tuple(cells[s]), tuple(cells[g]), max_steps=4 * G)
                    for s in starts]
            scores[name]["success"].append(float(np.mean(succ)))
        if gi == 0:
            example = {"cells": cells, "G": G, "goal": cells[g], "true": true, **costs}
    summary = {name: {k: (float(np.mean(v)) if v else None) for k, v in sc.items()} for name, sc in scores.items()
               if sc["rho"]}
    return summary, example


def plot_maps(examples: dict, path: pathlib.Path):
    names = list(examples)
    panels = ["true", "straight", "latent", "learned"]
    titles = {"true": "true steps (BFS)", "straight": "straight line (probe cost)", "latent": "‖z − z_goal‖² (latent cost)",
              "learned": "learned d (§11)"}
    fig, axes = plt.subplots(len(names), len(panels), figsize=(3.4 * len(panels), 3.2 * len(names)), squeeze=False)
    for i, name in enumerate(names):
        ex = examples[name]
        for j, p in enumerate(panels):
            ax = axes[i, j]
            img = np.full((ex["G"], ex["G"]), np.nan)
            if p in ex:
                img[tuple(ex["cells"].T)] = ex[p]
            ax.imshow(img.T, origin="lower", cmap="viridis")
            ax.plot(*ex["goal"], "r*", ms=12)
            ax.set_xticks([]), ax.set_yticks([])
            ax.set_title(titles[p] if i == 0 else "", fontsize=9)
            if j == 0:
                ax.set_ylabel(name, fontsize=9)
    fig.suptitle("cost to ★ over agent positions (one goal; colour = cost)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def maze_table(rows) -> str:
    if not rows or "success_train" not in rows[0]["learned"]:
        return ""
    lines = [f"| {r['model']} | {r['seed']} | " + " | ".join(
        f"{r[c]['rho_train']:.2f} / {r[c]['success_train']:.2f} | {r[c]['rho_heldout1']:.2f} / {r[c]['success_heldout1']:.2f}"
        for c in ("straight", "latent", "learned")) + " |" for r in rows if "rho_heldout1" in r["learned"]]
    return ("Procedural mazes, ρ / greedy on training layouts | held-out layouts:\n\n| model | seed | straight (train) | "
            "straight (held out) | latent (train) | latent (held out) | learned (train) | learned (held out) |\n"
            "|---|---|---|---|---|---|---|---|\n" + "\n".join(lines) + "\n\n")


def keyed_table(rows) -> str:
    """Key / gate layouts: greedy success per direction (right → left needs the key and the door)."""
    if not rows or "success_r2l" not in rows[0]["learned"]:
        return ""
    lines = [f"| {r['model']} | {r['seed']} | " + " | ".join(f"{r[c]['success_r2l']:.2f} / {r[c]['success_l2r']:.2f}"
                                                         for c in ("straight", "latent", "learned")) + " |" for r in rows]
    return ("Greedy descent by direction, right → left (needs key and door; the one-way gate is a false shortcut) / "
            "left → right (the gate is a real shortcut):\n\n| model | seed | straight | latent | learned |\n"
            "|---|---|---|---|---|\n" + "\n".join(lines) + "\n\n")


def main(args: Args) -> pathlib.Path:
    runs = find_runs(args.variants, args.models)
    data_cfg = load_config(runs[0][2]).data
    stage = data_cfg.stage
    base = f"{datetime.date.today():%Y-%m-%d}-distance-heads" + (f"-stage{stage}" if stage != 1 else "") + \
        (f"-{data_cfg.layout}" if stage == 2 and data_cfg.layout != "two_rooms" else "") + \
        (f"-reflect{data_cfg.reflect_prob:g}" if data_cfg.reflect_prob != 1.0 else "") + ("-asym" if args.asym else "") + \
        ("-layout" if args.layout else "")
    out, n = args.out_root / base, 2
    while out.exists():
        out, n = args.out_root / f"{base}-{n}", n + 1
    out.mkdir(parents=True)
    (out / "config.json").write_text(json.dumps({k: str(v) if isinstance(v, pathlib.Path) else v
                                                 for k, v in dataclasses.asdict(args).items()}, indent=2))
    print(f"devices: {jax.devices()}  ->  {out}")
    rows, examples = [], {}
    for model_name, seed, run in runs:
        cfg = load_config(run)
        encoder = load_checkpoint(cfg, run / "checkpoint").encoder
        params = env_params(cfg)
        d = out / run.name
        d.mkdir()
        (d / "config.json").write_text(json.dumps({"model_run": str(run), "latent_dim": cfg.model.latent_dim}))
        log_f = (d / "metrics.jsonl").open("w")

        def log(row):
            log_f.write(json.dumps(row) + "\n")
            log_f.flush()
            print(f"  {run.name} step {row['step']:5d}  pair d {row['pair_d']:6.2f}  edge max {row['edge_max']:.2f} "
                  f"(q99 {row['edge_q99']:.2f})  μ {row['mu']:.0f}", flush=True)

        if args.eval_only is not None:
            sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
            from m4_planning import load_distance_head

            head, extra = load_distance_head(args.eval_only, run.name, cfg.model.latent_dim), {"reevaluated": str(args.eval_only)}
            log_f.close()
        else:
            head, extra = train_head(encoder, cfg.model.latent_dim, params, args, log)
            log_f.close()
            ckpt = ocp.StandardCheckpointer()
            ckpt.save((d / "checkpoint").resolve(), nnx.state(head))
            ckpt.wait_until_finished()
        summary, example = evaluate_costs(encoder, head, params, args, cfg)
        (d / "eval.json").write_text(json.dumps(summary, indent=2))
        rows.append({"model": model_name, "seed": seed, "run": run.name, **extra, **summary})
        examples.setdefault(f"{model_name} s{seed}", example)
        print(f"  {run.name}: " + "  ".join(f"{k} ρ {v['rho']:.2f} greedy {v['success']:.2f}" for k, v in summary.items()))
    with (out / "summary.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    plot_maps({k: v for k, v in list(examples.items())[:3]}, out / "cost_maps.png")

    def fmt(r, k, f):
        v = r[k][f]
        return "–" if v is None else f"{v:.2f}"

    table = "\n".join(f"| {r['model']} | {r['seed']} | {fmt(r, 'straight', 'rho')} / {fmt(r, 'straight', 'success')} | "
                      f"{fmt(r, 'latent', 'rho')} / {fmt(r, 'latent', 'success')} | "
                      f"{fmt(r, 'learned', 'rho')} / {fmt(r, 'learned', 'success')} | {fmt(r, 'learned', 'rel')} |"
                      for r in rows)
    (out / "README.md").write_text(
        f"# Avenue A: learned step-counting distance (theory-notes §11)\n\n"
        f"Frozen encoders from `{args.variants}`; head: MLP {args.hidden}×2 → {args.out_dim}, ℓ2. "
        f"{args.steps} steps, {args.batch_episodes} × {args.seq_len} transitions and {args.n_pairs} random pairs per "
        f"step, dual ascent μ₀ = {args.mu_init}, η = {args.mu_step}, tolerance {args.tol}; "
        f"{'asymmetric (quasimetric, §12)' if args.asym else 'symmetric'}, cap {args.cap or 'off'}.\n\n"
        "**Hypothesis:** the learned d tracks the true step count, detours included (ρ near 1, greedy descent from the "
        "other room near 100%), where the straight-line and latent costs don't.\n\n"
        f"Evaluation: {args.n_goals} goals" + (" in the right room, starts in the left" if stage == 2 else "") +
        f", {args.n_starts} starts each; truth = BFS steps on a lattice of agent positions.\n\n"
        "| model | seed | straight line ρ / greedy | latent ρ / greedy | learned ρ / greedy | learned rel. error |\n"
        "|---|---|---|---|---|---|\n" + table + "\n\n" + keyed_table(rows) + maze_table(rows) + "`cost_maps.png`.\n\n**Conclusion:** (to fill in)\n")
    print(f"-> {out}")
    return out


if __name__ == "__main__":
    main(tyro.cli(Args))
