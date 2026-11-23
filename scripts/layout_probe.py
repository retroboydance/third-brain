"""Does an encoder represent the maze layout? (procedural mazes; evaluation only)

    uv run python scripts/layout_probe.py <run dir> [<run dir> ...]

For each trained run: render frames of training-bank layouts and held-out layouts with the
agent at random free positions, encode, and fit a ridge probe from z to the 40 wall bits
(present / absent) on training layouts; report bit accuracy on held-out layouts against
always guessing each bit's majority, plus agent-position R² on the same frames. Writes
experiments/YYYY-MM-DD-layout-probe/README.md and summary.jsonl.
"""

from __future__ import annotations

import dataclasses
import datetime
import json
import pathlib

import jax
import jax.numpy as jnp
import numpy as np
import tyro

from third_brain.env import EnvState, render, reset
from third_brain.env.core import sample_free_position
from third_brain.probes import encode_all, fit_ridge
from third_brain.probes.linear import r2_score
from third_brain.train import env_params, load_checkpoint, load_config


@dataclasses.dataclass(frozen=True)
class Args:
    runs: tyro.conf.Positional[tuple[pathlib.Path, ...]]
    n_train: int = 300  # layouts from the training bank
    n_test: int = 100  # layouts from a held-out bank
    per_layout: int = 4  # agent positions per layout
    out_root: pathlib.Path = pathlib.Path("experiments")


def frames_and_bits(params, n_layouts, per_layout, seed):
    states = jax.vmap(lambda k: reset(k, params)[0])(jax.random.split(jax.random.key(seed), n_layouts))
    walls = states.walls  # (L, S, 4)
    bits = np.asarray(walls[:, :, 0] > -5)  # (L, S) segment present
    keys = jax.random.split(jax.random.key(seed + 1), n_layouts * per_layout).reshape(n_layouts, per_layout)

    def frame(w, k):
        p = sample_free_position(k, params, walls=w)
        return render(EnvState(agent_pos=p, agent_vel=jnp.zeros(2), goal_pos=jnp.zeros(2), t=jnp.array(0), walls=w), params), p

    f, pos = jax.vmap(lambda w, ks: jax.vmap(lambda k: frame(w, k))(ks))(walls, keys)  # (L, P, 64, 64, 3), (L, P, 2)
    return np.asarray(f), np.repeat(bits, per_layout, 0).reshape(n_layouts, per_layout, -1), np.asarray(pos)


def main(args: Args) -> pathlib.Path:
    base = f"{datetime.date.today():%Y-%m-%d}-layout-probe"
    out, i = args.out_root / base, 2
    while out.exists():
        out, i = args.out_root / f"{base}-{i}", i + 1
    out.mkdir(parents=True)
    rows = []
    for run in args.runs:
        cfg = load_config(run)
        enc = load_checkpoint(cfg, run / "checkpoint").encoder
        p_train = env_params(cfg)
        p_test = env_params(dataclasses.replace(cfg, data=dataclasses.replace(cfg.data, maze_seed=1)))
        ftr, btr, ptr = frames_and_bits(p_train, args.n_train, args.per_layout, 1)
        fte, bte, pte = frames_and_bits(p_test, args.n_test, args.per_layout, 2)
        D = cfg.model.latent_dim
        ztr = encode_all(enc, ftr).reshape(-1, D)
        zte = encode_all(enc, fte).reshape(-1, D)
        Btr, Bte = btr.reshape(-1, btr.shape[-1]).astype(float), bte.reshape(-1, bte.shape[-1]).astype(float)
        probe = fit_ridge(ztr, Btr)
        acc = ((probe.predict(zte) > 0.5) == (Bte > 0.5)).mean()
        majority = np.where(Btr.mean(0) > 0.5, 1.0, 0.0)
        base_acc = (majority[None] == Bte).mean()
        pos_probe = fit_ridge(ztr, ptr.reshape(-1, 2))
        pos_r2 = float(np.mean(r2_score(pte.reshape(-1, 2), pos_probe.predict(zte))))
        row = {"run": str(run), "sigreg_on": cfg.loss.sigreg_on, "lam": cfg.loss.lam, "dynamics": cfg.model.dynamics,
               "wall_bit_accuracy": float(acc), "majority_baseline": float(base_acc), "agent_pos_r2": pos_r2}
        rows.append(row)
        print(f"{run.parent.name}/{run.name}: wall bits {acc:.3f} (majority {base_acc:.3f}), agent pos R² {pos_r2:.3f}",
              flush=True)
    (out / "summary.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    table = "\n".join(f"| `{pathlib.Path(r['run']).parent.name}/{pathlib.Path(r['run']).name}` | {r['sigreg_on']} | {r['lam']} | "
                      f"{r['wall_bit_accuracy']:.3f} | {r['majority_baseline']:.3f} | {r['agent_pos_r2']:.3f} |" for r in rows)
    (out / "README.md").write_text(
        "# Layout probe: is the maze in the latent?\n\nRidge probe from z to the 40 wall bits, fitted on "
        f"{args.n_train} training-bank layouts × {args.per_layout} agent positions, tested on {args.n_test} held-out "
        "layouts. Majority baseline: guess each bit's more common value.\n\n| run | SIGReg on | λ | wall-bit accuracy "
        "(held-out) | majority baseline | agent position R² (held-out, linear) |\n|---|---|---|---|---|---|\n" + table +
        "\n\n**Conclusion:** (to fill in)\n")
    print(f"-> {out}")
    return out


if __name__ == "__main__":
    main(tyro.cli(Args))
