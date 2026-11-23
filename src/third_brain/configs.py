"""Run configurations: frozen dataclasses exposed on the command line with tyro.

    uv run python -m third_brain.train --help
"""

from __future__ import annotations

import dataclasses
import pathlib
from typing import Literal


@dataclasses.dataclass(frozen=True)
class ModelConfig:
    latent_dim: int = 64  # D
    channels: tuple[int, ...] = (32, 64, 128, 128)
    pred_hidden: int = 256
    pred_depth: int = 2
    pred_residual: bool = True  # ẑ = z + MLP([z, a])
    # none: memoryless predictor (M2). Belief states (M4): mlp = P0, lru = P1, selective = P2,
    # invariant = P3, invariant_sel = P3-sel (β per dimension from (z, a)).
    dynamics: Literal["none", "mlp", "lru", "selective", "invariant", "invariant_sel"] = "none"
    belief_dim: int = 64  # P0–P2 (P3 uses latent_dim)
    p3_input: Literal["z", "innovation"] = "z"  # P3: inject z, or the AR(1) innovation (theory-notes §5 fix)


@dataclasses.dataclass(frozen=True)
class LossConfig:
    lam: float = 0.01  # SIGReg weight λ in (1 − λ)·L_pred + λ·SIGReg. Stage-1 working value (λ sweep; LeJEPA uses 0.05)
    pred_horizon: int = 4  # K: open-loop prediction steps (≤ data.seq_len). 4: avoids the billiard trap (decisions.md)
    num_slices: int = 256  # SIGReg directions M
    stop_grad_target: bool = False  # ablation; LeJEPA uses no stop-gradient
    # What SIGReg sees: "frames" (every latent, LeJEPA) or "episode_centred" (z − its episode's mean). With
    # procedural mazes the layout alone can make the batch Gaussian, so the encoder drops the agent; centring
    # removes that shortcut: the spread must come from what changes within an episode.
    sigreg_on: str = "frames"
    # "centred_and_means": SIGReg on the centred latents plus means_weight × SIGReg on the episode means (B, D),
    # so the encoder must spread both what changes within an episode (agent) and what differs between episodes
    # (layout). The centred encoder alone dropped the layout (experiments/2026-11-23-layout-probe-2).
    means_weight: float = 1.0


@dataclasses.dataclass(frozen=True)
class DataConfig:
    stage: int = 1
    door_center: float = 0.5  # stage 2: doorway centre (y) in the dividing wall
    door_width: float = 0.25  # stage 2: doorway width (agent diameter 0.1); serpentine: 0.25 means its default 0.2
    reflect_prob: float = 1.0  # training data policy: probability a push into a wall is reflected (eval set: 1)
    maze_cells: int = 5  # layout "procedural": cells per side (5: corridors 0.16 wide, routes up to ≈ 40 steps)
    maze_layouts: int = 512  # number of training layouts
    maze_seed: int = 0  # 0: training bank; others: held-out banks
    maze_extra: int = 1  # walls removed beyond the spanning tree (loops)
    layout: str = "two_rooms"  # stage 2: "two_rooms" or "serpentine" (maze, env/stages.py)
    n_dots: int = 0  # free moving dots (H5 test); 0 = plain stage 1
    dot_motion: Literal["random", "billiard"] = "random"
    dot_cue: bool = False  # draw each dot's direction of motion (a dim tail)
    dot_speed: float = 0.6  # billiard start speed
    dot_collide: bool = True  # billiard: dots bounce off each other
    dot_apart: bool = False  # random dots: non-overlapping start
    batch_episodes: int = 32  # B episodes per step, generated fresh on the fly
    seq_len: int = 16  # T steps per training episode (one-step prediction needs only pairs)
    eval_seed: int = 12345  # held-out eval set (data/eval_set.py)
    eval_episodes: int = 64


@dataclasses.dataclass(frozen=True)
class OptimConfig:
    lr: float = 5e-4  # LeJEPA's AdamW starting point
    weight_decay: float = 5e-4  # LeJEPA: 5e-4 for ResNets (conv nets)
    warmup_steps: int = 200
    steps: int = 3000
    grad_clip: float = 1.0


@dataclasses.dataclass(frozen=True)
class TrainConfig:
    name: str = "m2-stage1"
    seed: int = 0
    model: ModelConfig = ModelConfig()
    loss: LossConfig = LossConfig()
    data: DataConfig = DataConfig()
    optim: OptimConfig = OptimConfig()
    log_every: int = 50
    eval_every: int = 500
    out_root: pathlib.Path = pathlib.Path("experiments")
