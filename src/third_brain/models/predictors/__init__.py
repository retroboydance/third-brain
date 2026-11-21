"""Prediction / belief-transition variants (architecture.md).

  MLPPredictor   no memory: ẑ_{t+1} = z_t + MLP([z_t, a_t])            (M2)
  BeliefMLP      P0: belief b_t = MLP(b_{t−1}, z_t, a_{t−1}), ẑ_{t+1} = z_t + h(b_t, z_t, a_t)
  BeliefLRU      P1: diagonal complex linear recurrence
  BeliefSelective  P2: input-dependent forgetting
  BeliefInvariant  P3 / P3-sel: N(0, I)-preserving b' = √(1−β) R(a) b + √β W u
"""

from third_brain.models.predictors.belief import (
    BeliefMLP,
    belief_multistep,
    belief_multistep_loss,
    filter_beliefs,
)
from third_brain.models.predictors.mlp import MLPPredictor
from third_brain.models.predictors.recurrent import BeliefInvariant, BeliefLRU, BeliefSelective, cayley, skew

__all__ = ["BeliefInvariant", "BeliefLRU", "BeliefMLP", "BeliefSelective", "MLPPredictor", "belief_multistep",
           "belief_multistep_loss", "cayley", "filter_beliefs", "skew"]
