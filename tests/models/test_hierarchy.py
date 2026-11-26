"""Shapes and determinism: top level of the two-level grid world model, and the two-level planner."""

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from third_brain.env import reset, stage2
from third_brain.models.hierarchy import MacroEncoder, TopLevel
from third_brain.models.patch import GridWorldModel
from third_brain.planning.cem import CEMConfig
from third_brain.planning.hierarchical import HierConfig, HierSuite


def _top(dynamics="free", seed=0):
    return TopLevel(latent_dim=4, n_patches=64, action_dim=2, stride=2, macro_dim=3, width=16, depth=1, heads=2,
                    dynamics=dynamics, rngs=nnx.Rngs(seed))


def test_macro_encoder_shapes():
    enc = MacroEncoder(stride=3, action_dim=2, macro_dim=5, hidden=8, rngs=nnx.Rngs(0))
    assert enc(jnp.zeros((7, 4, 3, 2))).shape == (7, 4, 5)


def test_top_level_shapes_init_and_determinism():
    for dyn in ("free", "vp"):
        top = _top(dyn)
        z = jax.random.normal(jax.random.key(1), (5, 64, 4))
        c = top.encode(jax.random.uniform(jax.random.key(2), (5, 2, 2), minval=-1, maxval=1))
        assert c.shape == (5, 3)
        mu, lv = top(z, c)
        assert mu.shape == lv.shape == (5, 64, 4)
        np.testing.assert_allclose(np.asarray(_top(dyn)(z, c)[0]), np.asarray(mu))  # same seed, same output
        assert top.rollout(z[0], jnp.zeros((6, 3))).shape == (6, 64, 4)
    mu, _ = _top("free")(z, c)
    np.testing.assert_allclose(np.asarray(mu), np.asarray(z), atol=1e-6)  # free: Δ starts at 0, so μ = z


def test_chunk_index():
    import pathlib
    import sys
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "scripts"))
    import hier_train as ht
    a = ht.Args(run=pathlib.Path("."), stride=3, k_hi=2, extra=2)
    T = a.stride * a.k_hi + a.extra
    S, ia, iz = ht.chunk_index(a, T)
    assert S == 3 and ia.shape == (3, 2, 3) and iz.shape == (3, 2)
    assert int(ia.max()) == T - 1 and int(iz.max()) == T
    np.testing.assert_array_equal(np.asarray(iz), np.asarray(ia[..., -1] + 1))  # frame after the chunk's last action


def test_hier_suite_runs_and_is_deterministic():
    params = stage2(layout="procedural", maze_layouts=8, maze_seed=1)
    wm = GridWorldModel(4, 8, 16, 1, 1, 2, encoder_radius=0, dynamics="free", rngs=nnx.Rngs(0))
    from third_brain.models.distance import pair_distance

    class Head(nnx.Module):  # tiny stand-in for GridMLPHead
        def __init__(self):
            self.l = nnx.Linear(64 * 4, 8, rngs=nnx.Rngs(3))

        def __call__(self, z):
            return self.l(z)

        def distance(self, a, b):
            return pair_distance(a, b)

    cfg = HierConfig(lo=CEMConfig(horizon=4, n_samples=8, n_elites=2, n_iters=1),
                     hi=CEMConfig(horizon=2, action_dim=3, n_samples=8, n_elites=2, n_iters=1, action_low=-3.0,
                                  action_high=3.0, init_std=1.0, noise_corr=0.0),
                     replan_every=2, hi_every=2, hi_space="codes")
    suite = HierSuite(wm, _top(), Head(), params, cfg, episode_len=8)
    keys = jax.random.split(jax.random.key(5), 2)
    o = suite.run_keys(keys)
    assert o["pos"].shape == (2, 9, 2) and o["success"].shape == (2, 8)
    assert o["subgoals"].shape == (2, 2, 64 * 4) and o["bypass"].shape == (2, 2)
    assert o["sub_var"].shape == (2, 2) and o["w_sub"].shape == (2, 2)
    assert np.allclose(np.asarray(o["w_sub"]), 1.0)  # confidence weighting off
    import dataclasses
    oc = HierSuite(wm, _top(), Head(), params, dataclasses.replace(cfg, conf_weight=True, var_ref=1.0),
                   episode_len=8).run_keys(keys)
    w, v, byp = (np.asarray(oc[k]) for k in ("w_sub", "sub_var", "bypass"))
    np.testing.assert_allclose(w[~byp], (2 / (1 + v))[~byp], rtol=1e-5)
    assert ((w > 0) & (w < 2)).all()
    o2 = suite.run_keys(keys)
    np.testing.assert_array_equal(np.asarray(o["pos"]), np.asarray(o2["pos"]))
    for i in range(2):  # same episodes as PlanningSuite: reset from the first half of the key
        st, _ = reset(jax.random.split(keys[i])[0], params)
        np.testing.assert_allclose(np.asarray(o["pos"][i, 0]), np.asarray(st.agent_pos))


def test_hier_suite_action_space():
    """Top-level search over action chunks (default): runs, deterministic, same episodes."""
    params = stage2(layout="procedural", maze_layouts=8, maze_seed=1)
    wm = GridWorldModel(4, 8, 16, 1, 1, 2, encoder_radius=0, dynamics="free", rngs=nnx.Rngs(0))
    from third_brain.models.distance import pair_distance

    class Head(nnx.Module):
        def __init__(self):
            self.l = nnx.Linear(64 * 4, 8, rngs=nnx.Rngs(3))

        def __call__(self, z):
            return self.l(z)

        def distance(self, a, b):
            return pair_distance(a, b)

    top = _top()  # stride 2
    cfg = HierConfig(lo=CEMConfig(horizon=4, n_samples=8, n_elites=2, n_iters=1),
                     hi=CEMConfig(horizon=2 * top.stride, n_samples=8, n_elites=2, n_iters=1),
                     replan_every=2, hi_every=2)
    assert cfg.hi_space == "actions"
    suite = HierSuite(wm, top, Head(), params, cfg, episode_len=8)
    keys = jax.random.split(jax.random.key(5), 2)
    o = suite.run_keys(keys)
    assert o["pos"].shape == (2, 9, 2) and o["subgoals"].shape == (2, 2, 64 * 4)
    np.testing.assert_array_equal(np.asarray(o["pos"]), np.asarray(suite.run_keys(keys)["pos"]))
    import pytest
    with pytest.raises(ValueError):
        HierSuite(wm, top, Head(), params, HierConfig(lo=cfg.lo, hi=CEMConfig(horizon=3)), episode_len=8)  # not a multiple of Δ


def test_hier_suite_tracking():
    """Tracking the top plan (warm start, λ penalty, no goal pull): runs, deterministic; refused in code space."""
    import dataclasses
    import pytest
    from third_brain.models.distance import pair_distance
    params = stage2(layout="procedural", maze_layouts=8, maze_seed=1)
    wm = GridWorldModel(4, 8, 16, 1, 1, 2, encoder_radius=0, dynamics="free", rngs=nnx.Rngs(0))

    class Head(nnx.Module):
        def __init__(self):
            self.l = nnx.Linear(64 * 4, 8, rngs=nnx.Rngs(3))

        def __call__(self, z):
            return self.l(z)

        def distance(self, a, b):
            return pair_distance(a, b)

    top = _top()
    base = HierConfig(lo=CEMConfig(horizon=4, n_samples=8, n_elites=2, n_iters=1),
                      hi=CEMConfig(horizon=2 * top.stride, n_samples=8, n_elites=2, n_iters=1),
                      replan_every=2, hi_every=2, near_goal=-1.0)  # top level always active
    keys = jax.random.split(jax.random.key(5), 2)
    o0 = HierSuite(wm, top, Head(), params, base, episode_len=8).run_keys(keys)
    cfg = dataclasses.replace(base, warm_from_top=True, track=4.0, no_goal_pull=True)
    s = HierSuite(wm, top, Head(), params, cfg, episode_len=8)
    o1, o2 = s.run_keys(keys), s.run_keys(keys)
    assert o1["pos"].shape == o0["pos"].shape == (2, 9, 2)
    np.testing.assert_array_equal(np.asarray(o1["pos"]), np.asarray(o2["pos"]))
    np.testing.assert_allclose(np.asarray(o1["pos"][:, 0]), np.asarray(o0["pos"][:, 0]))  # same episodes
    with pytest.raises(ValueError):
        HierSuite(wm, top, Head(), params, dataclasses.replace(cfg, hi_space="codes",
                                                               hi=CEMConfig(horizon=2, action_dim=3)), episode_len=8)
