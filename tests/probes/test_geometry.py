"""Geometry metric on hand-made encoders with known answers."""

import numpy as np

from third_brain.env import make_params
from third_brain.probes import knn_r2, latent_geometry

P = make_params(1)


def centroid(frames):
    """Agent position from a frame: brightness-weighted centroid (the agent is the only bright thing)."""
    w = frames[..., 0].astype(np.float64) / 255.0
    w = np.clip(w - w.min(axis=(1, 2), keepdims=True), 0, None)
    c = (np.arange(64) + 0.5) / 64
    x = (w.sum(1) * c).sum(1) / w.sum((1, 2))
    y = (w.sum(2) * (1 - c)).sum(1) / w.sum((1, 2))
    return np.stack([x, y], 1)


W = np.random.default_rng(0).standard_normal((2, 64))
OMEGA = np.random.default_rng(1).standard_normal((2, 64)) * 60.0  # ~10 cycles across the arena
PHASE = np.random.default_rng(2).uniform(0, 2 * np.pi, 64)


def linear_encoder(frames):
    return centroid(frames) @ W


def hash_encoder(frames):
    return np.sqrt(2) * np.cos(centroid(frames) @ OMEGA + PHASE)


def test_linear_encoder_has_global_geometry():
    g = latent_geometry(linear_encoder, P)
    assert g["rank_corr"] > 0.9
    assert g["range90"] > 0.55


def test_hash_encoder_has_only_local_geometry():
    g = latent_geometry(hash_encoder, P)
    assert g["rank_corr"] < 0.3
    assert g["range90"] < 0.15
    assert abs(g["plateau"] - 2 * 64) / (2 * 64) < 0.1  # far pairs look like independent N(0, I)


def test_knn_reads_position_from_hash_codes():
    rng = np.random.default_rng(3)
    pos = rng.uniform(0.05, 0.95, (8000, 2))
    z = np.sqrt(2) * np.cos(pos @ OMEGA + PHASE)
    r2 = knn_r2(z[:4000], pos[:4000], z[4000:], pos[4000:])
    assert np.all(r2 > 0.95)
