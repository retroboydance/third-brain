"""Losses. See docs/architecture.md."""

from third_brain.losses.prediction import prediction_loss, total_loss
from third_brain.losses.sigreg import (
    SIGRegConfig,
    epps_pulley,
    null_mean,
    quadrature,
    sample_directions,
    sigreg,
    sigreg_per_slice,
)

__all__ = [
    "SIGRegConfig",
    "epps_pulley",
    "null_mean",
    "quadrature",
    "sample_directions",
    "sigreg",
    "sigreg_per_slice",
    "prediction_loss",
    "total_loss",
]
