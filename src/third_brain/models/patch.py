"""Patch-grid encoder and masked-patch predictor (theory-notes §13, architecture.md "Masked patches").

The whole-frame encoder (encoder.py) gives one vector per frame; in procedural mazes it keeps
the agent and drops the walls (2026-11-23 layout probe). Here every 8×8-pixel patch gets its
own latent, and the training task is I-JEPA / V-JEPA style: hide some patches, predict the
latents of the hidden ones from the visible ones and the hidden positions.

  PatchEncoder:     frame (64, 64, 3) -> grid of latents (P, D), P = 64 patches. A small ViT:
                    linear patch embedding + learned position embedding, pre-LN transformer
                    blocks, LayerNorm, linear to D. With `visible` given, hidden patches are
                    zeroed and no token may attend to them, so the context latents of visible
                    patches carry nothing from hidden pixels.
  MaskedPredictor:  (context latents, visible) -> per-patch Gaussian N(μ, σ²) over the target
                    latents. Hidden positions enter as a learned mask token + their position
                    embedding (the "mask indices as latent variables"). σ is a calibrated
                    readout of the predictor's own error (losses/masked.py), sampled with a
                    temperature: ẑ = μ + √T σ ε.

Written against Flax 0.12.12 NNX (checked: nnx.MultiHeadAttention(num_heads, in_features, ...,
decode=, rngs=); call(x, mask=) with mask broadcastable to (batch, heads, q, k), True = attend).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx


def patchify(x: jax.Array, patch: int) -> jax.Array:
    """(N, S, S, C) -> (N, (S/p)², p·p·C), patches in row-major order (row 0 = top)."""
    n, s, _, c = x.shape
    g = s // patch
    x = x.reshape(n, g, patch, g, patch, c).transpose(0, 1, 3, 2, 4, 5)  # (N, g, g, p, p, C)
    return x.reshape(n, g * g, patch * patch * c)


class Block(nnx.Module):
    """Pre-LN transformer block: x + MHA(LN(x)), then x + MLP(LN(x))."""

    def __init__(self, width: int, heads: int, mlp_ratio: int = 4, *, rngs: nnx.Rngs):
        self.ln1 = nnx.LayerNorm(width, rngs=rngs)
        self.attn = nnx.MultiHeadAttention(heads, width, decode=False, rngs=rngs)
        self.ln2 = nnx.LayerNorm(width, rngs=rngs)
        self.fc1 = nnx.Linear(width, mlp_ratio * width, rngs=rngs)
        self.fc2 = nnx.Linear(mlp_ratio * width, width, rngs=rngs)

    def __call__(self, x: jax.Array, mask: jax.Array | None = None) -> jax.Array:
        x = x + self.attn(self.ln1(x), mask=mask)  # (N, P, W)
        return x + self.fc2(nnx.gelu(self.fc1(self.ln2(x))))


def local_attention(grid: int, radius: int) -> np.ndarray:
    """(P, P) bool: patch q may attend to patch k if their Chebyshev distance is ≤ radius."""
    r, c = np.divmod(np.arange(grid * grid), grid)
    return np.maximum(np.abs(r[:, None] - r[None]), np.abs(c[:, None] - c[None])) <= radius


class PatchEncoder(nnx.Module):
    """radius < 0: global attention. radius = r ≥ 0: each block attends within r patches, so a
    latent sees at most depth · r patches away; radius 0 = each latent is a function of its own
    patch only (§13: global attention let every latent carry a scrambled copy of the agent's
    position)."""

    def __init__(self, latent_dim: int = 32, patch: int = 8, width: int = 128, depth: int = 4, heads: int = 4,
                 image_size: int = 64, radius: int = -1, *, rngs: nnx.Rngs):
        self.patch, self.latent_dim, self.radius = patch, latent_dim, radius
        self.n_patches = (image_size // patch) ** 2
        self.local = None if radius < 0 else jnp.asarray(local_attention(image_size // patch, radius))  # (P, P)
        self.embed = nnx.Linear(patch * patch * 3, width, rngs=rngs)
        self.pos = nnx.Param(0.02 * jax.random.normal(rngs.params(), (self.n_patches, width)))  # (P, W)
        self.blocks = nnx.List([Block(width, heads, rngs=rngs) for _ in range(depth)])
        self.ln = nnx.LayerNorm(width, rngs=rngs)
        self.head = nnx.Linear(width, latent_dim, rngs=rngs)

    def __call__(self, x: jax.Array, visible: jax.Array | None = None) -> jax.Array:
        """x: (..., 64, 64, 3) float32 in [0, 1]; visible: (..., P) bool or None (all visible).
        Returns (..., P, D). Outputs at hidden positions are meaningless; don't use them."""
        lead = x.shape[:-3]
        h = patchify(x.reshape(-1, *x.shape[-3:]), self.patch)  # (N, P, p·p·3)
        mask = None if self.local is None else self.local[None, None]  # (1, 1, P, P)
        if visible is not None:  # static branch
            vis = visible.reshape(-1, self.n_patches)  # (N, P)
            h = h * vis[..., None]  # hidden pixels never enter
            keys = vis[:, None, None, :]  # (N, 1, 1, P): every query attends to visible keys only
            mask = keys if mask is None else mask & keys
            if self.local is not None:  # a hidden patch may have no visible key in range: let it see itself (zeroed)
                mask = mask | jnp.eye(self.n_patches, dtype=bool)[None, None]
        h = self.embed(h) + self.pos[...]  # (N, P, W)
        for blk in self.blocks:
            h = blk(h, mask)
        z = self.head(self.ln(h))  # (N, P, D)
        return z.reshape(*lead, self.n_patches, self.latent_dim)


class MaskedPredictor(nnx.Module):
    def __init__(self, latent_dim: int = 32, n_patches: int = 64, width: int = 128, depth: int = 3, heads: int = 4,
                 *, rngs: nnx.Rngs):
        self.n_patches, self.latent_dim = n_patches, latent_dim
        self.inp = nnx.Linear(latent_dim, width, rngs=rngs)
        self.mask_token = nnx.Param(0.02 * jax.random.normal(rngs.params(), (width,)))  # (W,)
        self.pos = nnx.Param(0.02 * jax.random.normal(rngs.params(), (n_patches, width)))  # (P, W)
        self.blocks = nnx.List([Block(width, heads, rngs=rngs) for _ in range(depth)])
        self.ln = nnx.LayerNorm(width, rngs=rngs)
        self.mu = nnx.Linear(width, latent_dim, rngs=rngs)
        # log σ² starts at 0 (σ = 1, the scale SIGReg gives the targets)
        self.logvar = nnx.Linear(width, latent_dim, kernel_init=nnx.initializers.zeros, rngs=rngs)

    def __call__(self, z_ctx: jax.Array, visible: jax.Array) -> tuple[jax.Array, jax.Array]:
        """z_ctx (N, P, D) context latents (hidden positions ignored), visible (N, P) bool.
        Returns μ, log σ² (N, P, D) at every position; the loss reads the hidden ones."""
        h = jnp.where(visible[..., None], self.inp(z_ctx), self.mask_token[...])  # (N, P, W)
        h = h + self.pos[...]
        for blk in self.blocks:
            h = blk(h)  # full attention: hidden tokens read the visible ones and each other
        h = self.ln(h)
        return self.mu(h), jnp.clip(self.logvar(h), -8.0, 4.0)

    def sample(self, key: jax.Array, z_ctx: jax.Array, visible: jax.Array, temperature: float = 1.0) -> jax.Array:
        """ẑ = μ + √T σ ε at hidden positions (T = 0: the mean). (N, P, D)."""
        mu, logvar = self(z_ctx, visible)
        eps = jax.random.normal(key, mu.shape)
        return mu + jnp.sqrt(temperature) * jnp.exp(0.5 * logvar) * eps


class MaskedJEPA(nnx.Module):
    """Encoder + predictor, one module so one checkpoint holds both."""

    def __init__(self, latent_dim: int = 32, patch: int = 8, width: int = 128, depth: int = 4, pred_depth: int = 3,
                 heads: int = 4, image_size: int = 64, encoder_radius: int = -1, *, rngs: nnx.Rngs):
        self.encoder = PatchEncoder(latent_dim, patch, width, depth, heads, image_size, encoder_radius, rngs=rngs)
        self.predictor = MaskedPredictor(latent_dim, self.encoder.n_patches, width, pred_depth, heads, rngs=rngs)


class GridDynamics(nnx.Module):
    """World model on the patch grid (§13 step 2): (z_t (P, D), a_t (A,)) -> N(μ, σ²) over z_{t+1}.

    Tokens = linear(z_p) + position embedding + linear(a) (the action is added to every patch).
    Global attention (the agent's patch must see the walls around it; the local *encoder* is what
    stops a scrambled agent code from spreading), then μ = z_t + Δ: most patches don't change
    from one step to the next, so "no change" is the starting point. log σ² starts at 0.
    """

    def __init__(self, latent_dim: int = 32, n_patches: int = 64, action_dim: int = 2, width: int = 128,
                 depth: int = 4, heads: int = 4, *, rngs: nnx.Rngs):
        self.inp = nnx.Linear(latent_dim, width, rngs=rngs)
        self.act = nnx.Linear(action_dim, width, rngs=rngs)
        self.pos = nnx.Param(0.02 * jax.random.normal(rngs.params(), (n_patches, width)))  # (P, W)
        self.blocks = nnx.List([Block(width, heads, rngs=rngs) for _ in range(depth)])
        self.ln = nnx.LayerNorm(width, rngs=rngs)
        self.delta = nnx.Linear(width, latent_dim, kernel_init=nnx.initializers.zeros, rngs=rngs)
        self.logvar = nnx.Linear(width, latent_dim, kernel_init=nnx.initializers.zeros, rngs=rngs)

    def __call__(self, z: jax.Array, a: jax.Array) -> tuple[jax.Array, jax.Array]:
        """z (..., P, D), a (..., A) -> μ, log σ² (..., P, D)."""
        lead = z.shape[:-2]
        zf = z.reshape(-1, *z.shape[-2:])  # (N, P, D)
        h = self.inp(zf) + self.pos[...] + self.act(a.reshape(-1, a.shape[-1]))[:, None, :]  # (N, P, W)
        for blk in self.blocks:
            h = blk(h)
        h = self.ln(h)
        mu = zf + self.delta(h)
        lv = jnp.clip(self.logvar(h), -8.0, 4.0)
        return mu.reshape(*lead, *zf.shape[1:]), lv.reshape(*lead, *zf.shape[1:])

    def sample(self, key: jax.Array, z: jax.Array, a: jax.Array, temperature: float = 0.0) -> jax.Array:
        mu, lv = self(z, a)
        return mu + jnp.sqrt(temperature) * jnp.exp(0.5 * lv) * jax.random.normal(key, mu.shape)


class GridVPDynamics(nnx.Module):
    """Grid-P3 (theory-notes §14): a variance-preserving, selectively forgetting transition per patch.

        z'_p = √(1 − β_p) z_p + √β_p ε̂_p,   ε̂_p = √D · g_p / ‖g_p‖,   β_p = sigmoid(·) ∈ (0, 1)

    g_p and β_p come from the same transformer as GridDynamics (whole grid + action), so the agent's
    patch can see the walls around it. β_p is how much of patch p is replaced this step (selective
    forgetting: ≈ 0 for a wall patch that doesn't change, large where the agent arrives or leaves);
    the innovation ε̂_p has the norm a N(0, I_D) sample typically has (√D), so a step mixes the old
    latent with a full-size new one instead of moving towards a small "average". If z_p ~ N(0, I)
    and ε̂_p were independent of it with a uniform direction, z'_p would have E‖z'_p‖² = D exactly
    (§4); here ε̂ depends on the grid, so this is a design bias, not a guarantee (§14 measures it).
    log σ² as in GridDynamics (temperature)."""

    def __init__(self, latent_dim: int = 32, n_patches: int = 64, action_dim: int = 2, width: int = 128,
                 depth: int = 4, heads: int = 4, beta_init: float = 0.05, *, rngs: nnx.Rngs):
        self.D = latent_dim
        self.inp = nnx.Linear(latent_dim, width, rngs=rngs)
        self.act = nnx.Linear(action_dim, width, rngs=rngs)
        self.pos = nnx.Param(0.02 * jax.random.normal(rngs.params(), (n_patches, width)))  # (P, W)
        self.blocks = nnx.List([Block(width, heads, rngs=rngs) for _ in range(depth)])
        self.ln = nnx.LayerNorm(width, rngs=rngs)
        self.innov = nnx.Linear(width, latent_dim, rngs=rngs)
        self.beta = nnx.Linear(width, 1, kernel_init=nnx.initializers.zeros,
                               bias_init=nnx.initializers.constant(float(np.log(beta_init / (1 - beta_init)))), rngs=rngs)
        self.logvar = nnx.Linear(width, latent_dim, kernel_init=nnx.initializers.zeros, rngs=rngs)

    def gates(self, z: jax.Array, a: jax.Array):
        """β (N, P, 1), ε̂ (N, P, D), log σ² (N, P, D) for z (N, P, D), a (N, A)."""
        h = self.inp(z) + self.pos[...] + self.act(a)[:, None, :]  # (N, P, W)
        for blk in self.blocks:
            h = blk(h)
        h = self.ln(h)
        g = self.innov(h)  # (N, P, D)
        eps_hat = jnp.sqrt(self.D) * g / jnp.sqrt(jnp.sum(g ** 2, -1, keepdims=True) + 1e-6)
        return jax.nn.sigmoid(self.beta(h)), eps_hat, jnp.clip(self.logvar(h), -8.0, 4.0)

    def __call__(self, z: jax.Array, a: jax.Array) -> tuple[jax.Array, jax.Array]:
        lead = z.shape[:-2]
        zf = z.reshape(-1, *z.shape[-2:])  # (N, P, D)
        beta, eps_hat, lv = self.gates(zf, a.reshape(-1, a.shape[-1]))
        mu = jnp.sqrt(1 - beta) * zf + jnp.sqrt(beta) * eps_hat
        return mu.reshape(*lead, *zf.shape[1:]), lv.reshape(*lead, *zf.shape[1:])

    def sample(self, key: jax.Array, z: jax.Array, a: jax.Array, temperature: float = 0.0) -> jax.Array:
        mu, lv = self(z, a)
        return mu + jnp.sqrt(temperature) * jnp.exp(0.5 * lv) * jax.random.normal(key, mu.shape)


class GridWorldModel(nnx.Module):
    """Local patch encoder (radius 0 by default) + grid dynamics; one checkpoint.
    dynamics = "free" (P0-style: z + Δ) or "vp" (grid-P3, §14)."""

    def __init__(self, latent_dim: int = 32, patch: int = 8, width: int = 128, enc_depth: int = 4, dyn_depth: int = 4,
                 heads: int = 4, image_size: int = 64, encoder_radius: int = 0, dynamics: str = "free", *,
                 rngs: nnx.Rngs):
        self.encoder = PatchEncoder(latent_dim, patch, width, enc_depth, heads, image_size, encoder_radius, rngs=rngs)
        if dynamics == "vp":
            self.dynamics = GridVPDynamics(latent_dim, self.encoder.n_patches, 2, width, dyn_depth, heads, rngs=rngs)
        elif dynamics == "free":
            self.dynamics = GridDynamics(latent_dim, self.encoder.n_patches, 2, width, dyn_depth, heads, rngs=rngs)
        else:
            raise ValueError(f"dynamics must be 'free' or 'vp', got {dynamics!r}")
