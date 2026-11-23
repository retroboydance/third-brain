"""Losses. See docs/architecture.md."""

from third_brain.losses.distance import distance_loss, distance_loss_from_embeddings
from third_brain.losses.prediction import multistep_loss, multistep_predictions, prediction_loss, total_loss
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
    "distance_loss",
    "distance_loss_from_embeddings",
    "epps_pulley",
    "null_mean",
    "quadrature",
    "sample_directions",
    "sigreg",
    "sigreg_per_slice",
    "multistep_loss",
    "multistep_predictions",
    "prediction_loss",
    "total_loss",
]
