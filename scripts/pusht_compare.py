"""How closely does the JAX Push-T follow the official one? (needs `uv sync --group pusht`)

    uv run python scripts/pusht_compare.py --episodes 32 --steps 50

Same start states (read from the official env after its reset) and the same random OU action
sequences in both; reports the agent and block discrepancies against the step, the coverage
discrepancy, and how often the block was moved at all (so the comparison includes contact).
Writes experiments/YYYY-MM-DD-pusht-compare/{summary.json, compare.png}.
"""

from __future__ import annotations

import dataclasses
import datetime
import json
import pathlib

import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import tyro  # noqa: E402

from third_brain.env import pusht as jp  # noqa: E402
from third_brain.env.pusht_official import OfficialPushT, PushTConfig, ou_actions  # noqa: E402


@dataclasses.dataclass(frozen=True)
class Args:
    episodes: int = 32
    steps: int = 50
    seed: int = 0
    near: bool = True  # start the agent 60–90 px from the block and drift towards it (contact-heavy); False: official random starts
    out_root: pathlib.Path = pathlib.Path("experiments")


def main(a: Args) -> pathlib.Path:
    params = jp.PushTParams()
    off = OfficialPushT(PushTConfig(action_mode=params.action_mode, max_delta=params.max_delta))
    rng = np.random.default_rng(a.seed)
    run = jax.jit(lambda s, acts: jp.rollout(None, acts, params, s))
    ea, eb, eth, ec, moved, frames = [], [], [], [], [], None
    for i in range(a.episodes):
        acts = ou_actions(rng, a.steps)
        _, gt = off.reset(seed=1000 + i)
        if a.near:  # agent next to the block, actions drawn towards its current centre (re-aimed every step below)
            cog = np.asarray(off.env.block.local_to_world(off.env.block.center_of_gravity))
            ang = rng.uniform(0, 2 * np.pi)
            agent = np.clip(cog + rng.uniform(60, 90) * np.array([np.cos(ang), np.sin(ang)]), 20, 492)
            _, gt = off.reset(seed=1000 + i, state=[*agent, *gt["block_pose"]], exact=True)
        st = jp.from_pose(gt["agent_pos"], gt["block_pose"][:2], gt["block_pose"][2], official=False)
        oa, ob, oc, of = [gt["agent_pos"]], [gt["block_pose"]], [gt["coverage"]], []
        for t in range(a.steps):
            if a.near:  # drift towards the block (decided from the official state, then shared with JAX)
                cog = np.asarray(off.env.block.local_to_world(off.env.block.center_of_gravity))
                d = cog - oa[-1]
                acts[t] = np.clip(0.5 * acts[t] + 0.6 * d / max(np.linalg.norm(d), 1e-6), -1, 1)
            f, g = off.step(acts[t])
            oa.append(g["agent_pos"]), ob.append(g["block_pose"]), oc.append(g["coverage"]), of.append(f)
        obs, ap, bp, cov = (np.asarray(x) for x in run(st, jnp.asarray(acts, jnp.float32)))
        oa, ob, oc = np.array(oa), np.array(ob), np.array(oc)
        ea.append(np.linalg.norm(ap - oa, axis=-1))
        eb.append(np.linalg.norm(bp[:, :2] - ob[:, :2], axis=-1))
        d = (bp[:, 2] - ob[:, 2] + np.pi) % (2 * np.pi) - np.pi
        eth.append(np.abs(d))
        ec.append(np.abs(cov - oc))
        moved.append(np.linalg.norm(ob[-1, :2] - ob[0, :2]) > 5 or abs(ob[-1, 2] - ob[0, 2]) > 0.05)
        if i == 0:
            frames = (np.array(of), obs[1:])
    ea, eb, eth, ec = (np.array(x) for x in (ea, eb, eth, ec))
    ks = [k for k in (1, 5, 10, 25, 50, 100) if k <= a.steps]
    summ = {"episodes": a.episodes, "block_moved_fraction": float(np.mean(moved))}
    mv = np.array(moved)
    for k in ks:
        summ[f"agent_err_k{k}"] = float(np.median(ea[:, k]))
        summ[f"block_xy_err_k{k}"] = float(np.median(eb[:, k]))
        summ[f"block_xy_err_moved_k{k}"] = float(np.median(eb[mv, k])) if mv.any() else None
        summ[f"block_angle_err_deg_k{k}"] = float(np.degrees(np.median(eth[:, k])))
        summ[f"coverage_err_k{k}"] = float(np.median(ec[:, k]))
    base = f"{datetime.date.today():%Y-%m-%d}-pusht-compare"
    out, j = a.out_root / base, 2
    while out.exists():
        out, j = a.out_root / f"{base}-{j}", j + 1
    out.mkdir(parents=True)
    (out / "summary.json").write_text(json.dumps(summ, indent=2))
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.5))
    t = np.arange(a.steps + 1)
    for ax, e, lab in ((axes[0], ea, "agent position [px]"), (axes[1], eb[mv] if mv.any() else eb, "block position [px], episodes where it moved"),
                       (axes[2], np.degrees(eth[mv] if mv.any() else eth), "block angle [deg], episodes where it moved")):
        ax.plot(t, np.median(e, 0), color="#c8102e", lw=2, label="median")
        ax.fill_between(t, np.quantile(e, 0.25, 0), np.quantile(e, 0.75, 0), color="#c8102e", alpha=0.2, label="IQR")
        ax.set_title(f"JAX vs official: {lab}", fontsize=8)
        ax.set_xlabel("control step")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "compare.png", dpi=110)
    plt.close(fig)
    of, jf = frames
    fig, axes = plt.subplots(2, 6, figsize=(12, 4.3))
    for c, k in enumerate(np.linspace(0, a.steps - 1, 6).astype(int)):
        axes[0, c].imshow(of[k]), axes[1, c].imshow(jf[k])
        axes[0, c].set_title(f"step {k + 1}", fontsize=8)
        for r in range(2):
            axes[r, c].set_xticks([]), axes[r, c].set_yticks([])
    axes[0, 0].set_ylabel("official", fontsize=8)
    axes[1, 0].set_ylabel("JAX", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "frames.png", dpi=110)
    plt.close(fig)
    print(json.dumps(summ, indent=1))
    print(f"-> {out}")
    return out


if __name__ == "__main__":
    main(tyro.cli(Args))
