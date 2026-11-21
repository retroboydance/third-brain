"""Models. See docs/architecture.md."""

from third_brain.models.encoder import Encoder, encode_uint8
from third_brain.models.predictors import BeliefMLP, MLPPredictor

__all__ = ["BeliefMLP", "Encoder", "MLPPredictor", "encode_uint8"]
