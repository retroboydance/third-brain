"""Masked-patch JEPA (theory-notes §13): shapes, determinism, no leakage from hidden patches,
exact mask counts, finite losses, σ's minimiser."""

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from third_brain.data.masks import batch_visible, hidden_mask
from third_brain.losses.masked import masked_losses, sigreg_per_position
from third_brain.models.patch import MaskedJEPA, PatchEncoder, patchify


def small(seed=0):
    return MaskedJEPA(latent_dim=8, patch=8, width=32, depth=1, pred_depth=1, heads=2, rngs=nnx.Rngs(seed))


def test_patchify_order():
    x = jnp.arange(16 * 16).reshape(1, 16, 16, 1).astype(jnp.float32)
    p = patchify(x, 8)  # (1, 4, 64)
    assert p.shape == (1, 4, 64)
    assert p[0, 1, 0] == 8 and p[0, 2, 0] == 16 * 8  # patch 1 = top right, patch 2 = bottom left


def test_shapes_and_determinism():
    x = jax.random.uniform(jax.random.key(0), (3, 64, 64, 3))
    m1, m2 = small(), small()
    z = m1.encoder(x)
    assert z.shape == (3, 64, 8)
    np.testing.assert_array_equal(z, m2.encoder(x))
    vis = batch_visible(jax.random.key(1), 3, 8, 0.4, 0.4)
    mu, lv = m1.predictor(m1.encoder(x, vis), vis)
    assert mu.shape == lv.shape == (3, 64, 8)
    assert np.all(np.asarray(lv) == 0)  # σ starts at 1


def test_hidden_pixels_do_not_leak():
    enc = PatchEncoder(latent_dim=8, width=32, depth=2, heads=2, rngs=nnx.Rngs(0))
    x = jax.random.uniform(jax.random.key(0), (1, 64, 64, 3))
    vis = batch_visible(jax.random.key(1), 1, 8, 0.5, 0.5)  # (1, 64)
    hid_px = jnp.kron((~vis).reshape(1, 8, 8).astype(jnp.float32), jnp.ones((8, 8)))[..., None]  # (1, 64, 64, 1)
    x2 = x + hid_px * jax.random.uniform(jax.random.key(2), x.shape)  # change hidden pixels only
    a, b = enc(x, vis), enc(x2, vis)
    np.testing.assert_allclose(np.asarray(a)[np.asarray(vis)], np.asarray(b)[np.asarray(vis)], atol=1e-6)
    assert not np.allclose(enc(x), enc(x2))  # without the mask they do differ


def test_mask_counts_and_blobs():
    for r in (0.1, 0.4, 0.75):
        for sc in (0.0, 1.5):
            h = hidden_mask(jax.random.key(3), 8, r, sc)
            assert int(h.sum()) == round(r * 64)
    # blobs: hidden patches have more hidden neighbours at larger scale
    def neighbour_frac(sc):
        hs = jax.vmap(lambda k: hidden_mask(k, 8, 0.3, sc))(jax.random.split(jax.random.key(4), 200)).reshape(-1, 8, 8)
        hs = np.asarray(hs)
        right = (hs[:, :, 1:] & hs[:, :, :-1]).sum() / hs[:, :, :-1].sum()
        return right
    assert neighbour_frac(1.5) > neighbour_frac(0.0) + 0.2
    v = batch_visible(jax.random.key(5), 50, 8, 0.2, 0.6)
    counts = np.asarray((~v).sum(1))
    assert counts.min() >= round(0.2 * 64) and counts.max() <= round(0.6 * 64) and counts.std() > 0


def test_losses_finite_and_grads():
    m = small()
    x = jax.random.uniform(jax.random.key(0), (4, 64, 64, 3))
    vis = batch_visible(jax.random.key(1), 4, 8, 0.4, 0.4)
    for on in ("per_position", "pooled"):
        (loss, aux), g = nnx.value_and_grad(lambda mdl: masked_losses(mdl, jax.random.key(2), x, vis, 0.05, on),
                                            has_aux=True)(m)
        assert np.isfinite(float(loss)) and all(np.isfinite(float(v)) for v in aux.values())
        assert float(jax.tree.reduce(lambda s, l: s + jnp.abs(l).sum(), jax.tree.leaves(nnx.state(g, nnx.Param)), 0.0)) > 0


def test_sigma_minimiser_is_mse():
    """½(s + r e^{−s}) is minimised at s = log r (so σ² → the squared error)."""
    r = 0.37
    s = jnp.linspace(-4, 2, 20001)
    f = 0.5 * (s + r * jnp.exp(-s))
    assert abs(float(s[jnp.argmin(f)]) - np.log(r)) < 1e-3


def test_per_position_sigreg_sees_content_free_grid_as_collapsed():
    e = jax.random.normal(jax.random.key(0), (64, 8))
    z_free = jnp.broadcast_to(e[None], (64, 64, 8))  # identical at every position across frames
    z_gauss = jax.random.normal(jax.random.key(1), (64, 64, 8))
    assert float(sigreg_per_position(jax.random.key(2), z_free)) > 10 * float(sigreg_per_position(jax.random.key(2), z_gauss))


def test_radius_zero_latent_sees_only_its_patch():
    enc = PatchEncoder(latent_dim=8, width=32, depth=3, heads=2, radius=0, rngs=nnx.Rngs(0))
    x = jax.random.uniform(jax.random.key(0), (1, 64, 64, 3))
    x2 = x.at[:, :8, :8].set(jax.random.uniform(jax.random.key(1), (1, 8, 8, 3)))  # change patch 0 only
    a, b = np.asarray(enc(x)), np.asarray(enc(x2))
    assert not np.allclose(a[0, 0], b[0, 0])
    np.testing.assert_allclose(a[0, 1:], b[0, 1:], atol=1e-6)
    vis = batch_visible(jax.random.key(2), 1, 8, 0.5, 0.5)
    assert np.all(np.isfinite(np.asarray(enc(x, vis))))


def test_radius_one_receptive_field_grows_with_depth():
    enc = PatchEncoder(latent_dim=8, width=32, depth=2, heads=2, radius=1, rngs=nnx.Rngs(0))
    x = jax.random.uniform(jax.random.key(0), (1, 64, 64, 3))
    x2 = x.at[:, :8, :8].set(0.0)  # patch (0, 0)
    d = np.abs(np.asarray(enc(x)) - np.asarray(enc(x2))).max(-1)[0].reshape(8, 8)
    assert d[2, 2] > 0 and d[0, 3] == 0 and d[3, 0] == 0  # 2 blocks × radius 1 = 2 patches away


def test_grid_dynamics_shapes_identity_start_and_determinism():
    from third_brain.models.patch import GridWorldModel
    m = GridWorldModel(latent_dim=8, width=32, enc_depth=1, dyn_depth=1, heads=2, rngs=nnx.Rngs(0))
    x = jax.random.uniform(jax.random.key(0), (2, 3, 64, 64, 3))
    z = m.encoder(x)
    assert z.shape == (2, 3, 64, 8)
    a = jax.random.uniform(jax.random.key(1), (2, 3, 2), minval=-1, maxval=1)
    mu, lv = m.dynamics(z, a)
    assert mu.shape == lv.shape == (2, 3, 64, 8)
    np.testing.assert_allclose(mu, z, atol=1e-6)  # Δ starts at zero: "nothing moves"
    m2 = GridWorldModel(latent_dim=8, width=32, enc_depth=1, dyn_depth=1, heads=2, rngs=nnx.Rngs(0))
    np.testing.assert_array_equal(m2.encoder(x), z)


def test_segments_cross():
    import pathlib
    import sys
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "scripts"))
    from grid_world_model import segments_cross
    walls = np.array([[[0.49, 0.2, 0.51, 0.8], [-10, -10, -9.9, -9.9]]])  # one vertical wall at x = 0.5
    p = np.array([[[0.4, 0.5], [0.4, 0.9], [0.4, 0.5]]])
    q = np.array([[[0.6, 0.5], [0.6, 0.9], [0.45, 0.5]]])
    np.testing.assert_array_equal(segments_cross(p, q, walls), [[True, False, False]])


def test_grid_vp_dynamics_properties():
    from third_brain.models.patch import GridVPDynamics, GridWorldModel
    d = GridVPDynamics(latent_dim=8, n_patches=64, width=32, depth=1, heads=2, beta_init=0.05, rngs=nnx.Rngs(0))
    z = jax.random.normal(jax.random.key(0), (5, 64, 8))
    a = jax.random.uniform(jax.random.key(1), (5, 2), minval=-1, maxval=1)
    beta, eps_hat, lv = d.gates(z, a)
    np.testing.assert_allclose(np.linalg.norm(np.asarray(eps_hat), axis=-1), np.sqrt(8), rtol=1e-4)  # full-size innovation
    assert np.allclose(np.asarray(beta), 0.05, atol=1e-6)  # β starts at beta_init everywhere
    mu, _ = d(z, a)
    assert mu.shape == (5, 64, 8)
    # with β = 0.05, μ ≈ mostly the old latent: ‖μ − z‖ small relative to ‖z‖
    assert float(jnp.linalg.norm(mu - z) / jnp.linalg.norm(z)) < 0.5
    m = GridWorldModel(latent_dim=8, width=32, enc_depth=1, dyn_depth=1, heads=2, dynamics="vp", rngs=nnx.Rngs(0))
    x = jax.random.uniform(jax.random.key(2), (2, 3, 64, 64, 3))
    mu2, lv2 = m.dynamics(m.encoder(x), jax.random.uniform(jax.random.key(3), (2, 3, 2)))
    assert mu2.shape == (2, 3, 64, 8) and np.all(np.isfinite(np.asarray(mu2)))


def test_collapse_ratios_identity_and_shrink():
    import pathlib
    import sys
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "scripts"))
    from grid_world_model import collapse_ratios
    z = np.random.default_rng(0).standard_normal((16, 9, 4, 3))
    r = collapse_ratios(z, z, [4, 8])
    assert all(abs(v - 1) < 1e-9 for v in r.values())
    zi = z[:, :1] + 0.5 * (z - z[:, :1])  # imagined motion at half size
    r = collapse_ratios(zi, z, [8])
    assert abs(r["collapse_distance_k8"] - 0.5) < 1e-9 and abs(r["collapse_spread_k8"] - 0.25) < 1e-9
    assert abs(r["collapse_rank_k8"] - 1) < 1e-9  # scaling doesn't change the effective rank
