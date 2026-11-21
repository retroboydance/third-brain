"""Prediction / belief-transition variants (architecture.md).

  MLPPredictor   no memory: ẑ_{t+1} = z_t + MLP([z_t, a_t])            (M2)
  BeliefMLP      P0: belief b_t = MLP(b_{t−1}, z_t, a_{t−1}), ẑ_{t+1} = z_t + h(b_t, z_t, a_t)
"""

from third_brain.models.predictors.belief import (
    BeliefMLP,
    belief_multistep,
    belief_multistep_loss,
    filter_beliefs,
)
from third_brain.models.predictors.mlp import MLPPredictor

__all__ = ["BeliefMLP", "MLPPredictor", "belief_multistep", "belief_multistep_loss", "filter_beliefs"]
