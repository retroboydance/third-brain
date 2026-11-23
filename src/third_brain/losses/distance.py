"""Training objective for the step-counting distance (theory-notes §11).

    maximise   E_{random pairs (a, b)} d(a, b)
    subject to E_{transitions (z_t, z_{t+1})} relu(d(z_t, z_{t+1}) − 1)² ≈ 0

as a Lagrangian  L = −E d(a, b) + μ · E relu(d_edge − 1)²,  with dual ascent on μ
(μ ← max(0, μ + η · (penalty − tol))): the multiplier grows while the constraint
is violated by more than tol and relaxes when it isn't, so the solution approaches
the constrained maximum, d ≈ shortest-path steps (scripts/train_distance.py).
Only frames and their time order are used.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from third_brain.models.distance import pair_distance


def distance_loss(head, z_t: jax.Array, z_next: jax.Array, z_a: jax.Array, z_b: jax.Array, mu: jax.Array,
                  cap: float | None = None):
    """z_t, z_next (E, D): observed one-step transitions (directed: t → t+1); z_a, z_b (P, D): random
    pairs. cap: saturate the pair term at ≈ cap (c · tanh(d / c)), so pairs that can't be reached
    (irreversible steps, §12) don't run away. Returns (loss, aux)."""
    dist = getattr(head, "distance", None) or pair_distance
    return distance_loss_from_embeddings(dist, head(z_t), head(z_next), head(z_a), head(z_b), mu, cap)


def distance_loss_from_embeddings(dist, e_t, e_next, e_a, e_b, mu, cap: float | None = None):
    """The same objective on embeddings computed elsewhere (e.g. a layout-conditioned head)."""
    d_edge = dist(e_t, e_next)  # (E,)
    d_pair = dist(e_a, e_b)  # (P,)
    penalty = jnp.mean(jax.nn.relu(d_edge - 1.0) ** 2)
    gain = d_pair if cap is None else cap * jnp.tanh(d_pair / cap)
    loss = -jnp.mean(gain) + mu * penalty
    return loss, {"penalty": penalty, "pair_d": jnp.mean(d_pair), "edge_max": jnp.max(d_edge),
                  "edge_q99": jnp.quantile(d_edge, 0.99)}
