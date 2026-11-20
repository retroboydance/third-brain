"""Linear probes and evaluation on frozen latents (evaluation only)."""

from third_brain.probes.evaluate import encode_all, evaluate, gaussianity, knn_r2
from third_brain.probes.geometry import grid_frames, latent_geometry
from third_brain.probes.linear import RidgeProbe, fit_ridge, probe_r2, r2_score

__all__ = ["RidgeProbe", "encode_all", "evaluate", "fit_ridge", "gaussianity", "grid_frames", "knn_r2",
           "latent_geometry", "probe_r2", "r2_score"]
