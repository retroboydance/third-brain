"""Stage presets. Each stage adds one thing (environment-spec.md, Stages).

Only stage 1 exists so far; later stages add fields to EnvParams/EnvState and
a preset here.
"""

from __future__ import annotations

import dataclasses

from third_brain.env.state import EnvParams


def stage1(**overrides) -> EnvParams:
    """Agent only, empty room."""
    return dataclasses.replace(EnvParams(stage=1), **overrides)


STAGES = {1: stage1}


def make_params(stage: int = 1, **overrides) -> EnvParams:
    if stage not in STAGES:
        raise NotImplementedError(f"stage {stage} not implemented yet (have {sorted(STAGES)})")
    return STAGES[stage](**overrides)
