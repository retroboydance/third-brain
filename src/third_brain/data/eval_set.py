"""A fixed, seeded, held-out evaluation set, cached on disk.

    obs, actions, gt = load_or_make_eval_set(params, policy, seed=12345, n=256)

Cached as experiments/eval-sets/stage<k>-seed<seed>-n<n>-T<T>.npz (compressed;
ignored by git) with a JSON sidecar holding the parameters. If the parameters
recorded there don't match the ones asked for, it refuses rather than silently
returning a different set.

Seeds: training uses its own seed stream; keep eval seeds disjoint (the default
12345 is reserved for evaluation).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import pathlib
from typing import Any

import jax
import numpy as np

from third_brain.data.rollout import rollout_batch
from third_brain.env import EnvParams, GroundTruth

ROOT = pathlib.Path(__file__).resolve().parents[3]
EVAL_DIR = ROOT / "experiments" / "eval-sets"


def _describe(params: EnvParams, policy: Any, seed: int, n: int, T: int) -> dict:
    policy_desc = {"type": type(policy).__name__, **dataclasses.asdict(policy)}
    if not policy_desc.get("walls", True):  # sets cached before policies knew about walls stay valid
        policy_desc.pop("walls")
    if policy_desc.get("reflect_prob", 1.0) == 1.0:  # likewise for reflect_prob
        policy_desc.pop("reflect_prob", None)
    p = dataclasses.asdict(params)
    if params.goal_mode == "any":  # likewise for goal_mode (goals aren't in eval sets anyway)
        p.pop("goal_mode")
    if not params.maze_masks:
        p.pop("maze_segments", None)
        p.pop("maze_masks", None)
    if not params.key_pos and not params.gate and not params.door:  # and for the gate / door / key fields
        for k in ("gate", "door", "key_pos", "key_radius", "p_start_key", "gate_colour", "door_colour", "key_colour"):
            p.pop(k, None)
    if not params.n_dots:  # sets cached before dots existed stay valid
        p = {k: v for k, v in p.items() if not k.startswith(("n_dots", "dot_"))}
    else:
        # Options added later are left out at their defaults, so sets cached before they existed stay valid.
        if params.dot_motion == "random" and not params.dot_cue and not params.dot_apart:
            p = {k: v for k, v in p.items() if k not in ("dot_motion", "dot_speed", "dot_cue")}
        if params.dot_collide:
            p.pop("dot_collide", None)
        if not params.dot_apart:
            p.pop("dot_apart", None)
    return {"params": p, "policy": policy_desc, "seed": seed, "n": n, "T": T}


def eval_set_path(params: EnvParams, seed: int, n: int, T: int, root: pathlib.Path = EVAL_DIR) -> pathlib.Path:
    dots = f"-dots{params.n_dots}" if params.n_dots else ""
    if params.n_dots and params.dot_motion != "random":
        dots += f"-{params.dot_motion}"
    if params.n_dots and params.dot_cue:
        dots += "-cue"
    if params.n_dots and params.dot_motion == "billiard" and not params.dot_collide:
        dots += "-nocollide"
    if params.n_dots and params.dot_motion == "billiard" and params.dot_speed != 0.6:
        dots += f"-speed{params.dot_speed:g}"
    if params.n_dots and params.dot_motion == "random" and params.dot_apart:
        dots += "-apart"
    layout = ""
    if params.stage == 2:
        from third_brain.env.stages import two_rooms_walls

        if params.maze_masks:
            layout = f"-maze{len(params.maze_segments)}-{len(params.maze_masks)}-" + \
                hashlib.sha1(json.dumps(params.maze_masks).encode()).hexdigest()[:8]
        elif params.gate or params.key_pos:
            layout = "-gatekey"
        elif params.walls != two_rooms_walls():  # non-default doorway: its own cache file
            layout = "-walls" + hashlib.sha1(json.dumps(params.walls).encode()).hexdigest()[:8]
    return root / f"stage{params.stage}{layout}{dots}-seed{seed}-n{n}-T{T}.npz"


def make_eval_set(params: EnvParams, policy: Any, seed: int, n: int, T: int | None = None):
    T = params.episode_len if T is None else T
    obs, actions, gt = rollout_batch(jax.random.key(seed), params, policy, T, n)
    return np.asarray(obs), np.asarray(actions), jax.tree.map(np.asarray, gt)


def load_or_make_eval_set(params: EnvParams, policy: Any, seed: int = 12345, n: int = 256, T: int | None = None,
                          root: pathlib.Path | None = None):
    T = params.episode_len if T is None else T
    root = EVAL_DIR if root is None else root  # read at call time, so tests can redirect it
    path = eval_set_path(params, seed, n, T, root)
    meta = _describe(params, policy, seed, n, T)
    meta_json = json.loads(json.dumps(meta))  # normalise tuples → lists for comparison
    if path.exists():
        saved = json.loads(path.with_suffix(".json").read_text())
        if saved != meta_json:
            raise ValueError(f"{path} was made with different parameters; delete it or change the seed.")
        f = np.load(path)
        fields = {k[3:]: f[k] for k in f.files if k.startswith("gt_")}
        obs, actions = f["obs"], f["actions"]
        fields.setdefault("dots_pos", np.zeros((*fields["t"].shape, 0, 2), np.float32))  # sets from before dots
        fields.setdefault("has_key", np.zeros(fields["t"].shape, bool))  # sets from before the key existed
        fields.setdefault("walls", np.zeros((*fields["t"].shape, 0, 4), np.float32))  # before procedural mazes
        if "dots_vel" not in fields:  # sets cached before dot velocities were logged
            if params.n_dots:
                # Backfill from a regeneration; frames stay the cached ones. Check it's the same episodes
                # (positions agree up to float32 device differences, ~1e-7).
                _, _, regen = make_eval_set(params, policy, seed, n, T)
                if np.abs(regen.dots_pos - fields["dots_pos"]).max() > 1e-4:
                    raise ValueError(f"{path}: regenerated episodes don't match the cache; delete it to rebuild")
                fields["dots_vel"] = regen.dots_vel
                np.savez_compressed(path, obs=obs, actions=actions, **{f"gt_{k}": v for k, v in fields.items()})
            else:
                fields["dots_vel"] = np.zeros_like(fields["dots_pos"])
        gt = GroundTruth(**fields)
        return obs, actions, gt
    obs, actions, gt = make_eval_set(params, policy, seed, n, T)
    path.parent.mkdir(parents=True, exist_ok=True)
    gt_arrays = {f"gt_{f.name}": getattr(gt, f.name) for f in dataclasses.fields(gt)}
    np.savez_compressed(path, obs=obs, actions=actions, **gt_arrays)
    path.with_suffix(".json").write_text(json.dumps(meta_json, indent=2))
    return obs, actions, gt
