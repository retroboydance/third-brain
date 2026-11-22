"""Measure ghosting (imagined motion through walls) for every trained world model in folders.

    uv run python scripts/ghosting.py experiments/2026-11-22-m4-variants-stage2-serpentine
    uv run python scripts/ghosting.py <variants A> <variants B> --n 256

See probes/ghosting.py. Writes experiments/YYYY-MM-DD-ghosting/ with summary.jsonl and README.md.
"""

from __future__ import annotations

import dataclasses
import datetime
import json
import pathlib
import re

import jax
import numpy as np
import tyro

from third_brain.data import default_policy, load_or_make_eval_set
from third_brain.probes import encode_all, fit_ridge
from third_brain.probes.ghosting import ghost_rate
from third_brain.train import env_params, load_checkpoint, load_config

RUN_RE = re.compile(r"^\d{4}-\d{2}-\d{2}-(?P<model>.+)-s(?P<seed>\d+)$")


@dataclasses.dataclass(frozen=True)
class Args:
    variants: tyro.conf.Positional[tuple[pathlib.Path, ...]]
    models: tuple[str, ...] = ("none", "mlp", "invariant-innov")
    n: int = 256
    K: int = 32
    seed: int = 0
    out_root: pathlib.Path = pathlib.Path("experiments")


def main(args: Args) -> pathlib.Path:
    base = f"{datetime.date.today():%Y-%m-%d}-ghosting"
    out, i = args.out_root / base, 2
    while out.exists():
        out, i = args.out_root / f"{base}-{i}", i + 1
    out.mkdir(parents=True)
    rows = []
    for folder in args.variants:
        for d in sorted(folder.iterdir()):
            m = RUN_RE.match(d.name)
            if not (m and m["model"] in args.models and (d / "checkpoint").exists()):
                continue
            cfg = load_config(d)
            model = load_checkpoint(cfg, d / "checkpoint")
            params = env_params(cfg)
            obs, _, gt = load_or_make_eval_set(params, default_policy(params), cfg.data.eval_seed, cfg.data.eval_episodes)
            probe = fit_ridge(encode_all(model.encoder, obs).reshape(-1, cfg.model.latent_dim),
                              np.asarray(gt.agent_pos).reshape(-1, 2))
            g = ghost_rate(model, params, probe, jax.random.key(1000 + args.seed), n=args.n, K=args.K)
            row = {"folder": str(folder), "model": m["model"], "seed": int(m["seed"]),
                   "reflect_prob": cfg.data.reflect_prob, "pred_horizon": cfg.loss.pred_horizon, **g}
            rows.append(row)
            print(f"{folder.name} {d.name}: ghost {[round(x, 3) for x in g['ghost_rate']]} at k = {g['ghost_k']}  "
                  f"pos err {[round(x, 1) for x in g['pos_error_px']]} px", flush=True)
    with (out / "summary.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    ks = rows[0]["ghost_k"]
    groups: dict = {}
    for r in rows:
        groups.setdefault((r["folder"], r["model"]), []).append(r)
    lines = [f"| {pathlib.Path(fo).name} | {mo} | {len(rs)} | "
             + " | ".join(f"{np.mean([r['ghost_rate'][j] for r in rs]):.3f}" for j in range(len(ks)))
             + f" | {np.mean([r['floor'][-1] for r in rs]):.3f} | {np.mean([r['pos_error_px'][-1] for r in rs]):.1f} |"
             for (fo, mo), rs in groups.items()]
    (out / "README.md").write_text(
        "# Ghosting: does imagination respect walls?\n\nEpisodes that keep pushing into walls (reflect_prob 0; "
        f"agent pinned in {rows[0]['pinned_share']:.0%} of steps), 4 filtered frames, then {args.K} imagined steps; "
        "decoded positions (linear probe) vs true. Ghost rate = decoded position in a different corridor than the "
        f"true one. {args.n} episodes per model.\n\n| world models | model | seeds | "
        + " | ".join(f"ghost @ {k}" for k in ks) + f" | floor (real latents) | pos. error @ {ks[-1]} (px) |\n|---|---|---|"
        + "---|" * (len(ks) + 2) + "\n" + "\n".join(lines) + "\n\n**Conclusion:** (to fill in)\n")
    print(f"-> {out}")
    return out


if __name__ == "__main__":
    main(tyro.cli(Args))
