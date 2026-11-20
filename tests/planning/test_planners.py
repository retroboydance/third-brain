"""Tests for CEM and MPPI on a toy latent dynamics where the answer is known.

Toy world model: z_{t+1} = z_t + s · a_t, with D = A = 2 and step size s.
The "model" pytree is just s; the "start" is z_0. A good planner should drive
z to the goal.
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from third_brain.planning import (
    CEMConfig,
    MPPIConfig,
    cem_plan,
    evaluate,
    goal_cost,
    mppi_plan,
    sample_noise,
    shift_plan,
)

H, A = 16, 2
GOAL = jnp.array([1.0, -0.5])
START = jnp.zeros(2)
STEP = jnp.array(0.1)  # 16 steps × 0.1 × |a|≤1 → reach up to 1.6 per axis
TOL = 0.15  # goal tolerance; ‖goal‖ ≈ 1.12. Worst of 10 seeds: 0.10 (CEM, MPC).


def toy_rollout(model, start, actions):  # actions (H, A) -> latents (H, D)
    def step(z, a):
        z = z + model * a
        return z, z

    _, zs = jax.lax.scan(step, start, actions)
    return zs


# Created once, at module level, so jit sees the same static object each call.
cost = functools.partial(goal_cost, running_weight=1.0)
terminal_only_cost = functools.partial(goal_cost, running_weight=0.0)

PLANNERS = {
    "cem": (cem_plan, CEMConfig(horizon=H, action_dim=A)),
    "mppi": (mppi_plan, MPPIConfig(horizon=H, action_dim=A, n_iters=5)),
    # Classic MPPI: one update per control step, improved by the warm start.
    "mppi_classic": (mppi_plan, MPPIConfig(horizon=H, action_dim=A, n_iters=1)),
}


def run(name, key, init_mean=None, start=START, cost_fn=cost):
    plan, cfg = PLANNERS[name]
    return plan(key, cfg, toy_rollout, cost_fn, STEP, start, GOAL, init_mean)


def mpc(name, key, n_steps=20, cost_fn=cost):
    """Receding horizon: plan, execute a_0, shift, replan. Returns distances."""
    z, plan, dists = START, None, []
    for _ in range(n_steps):
        key, sub = jax.random.split(key)
        actions, _ = run(name, sub, init_mean=plan, start=z, cost_fn=cost_fn)
        z = z + STEP * actions[0]  # the "real" environment step
        plan = shift_plan(actions)
        dists.append(float(jnp.linalg.norm(z - GOAL)))
    return dists


# --- common -----------------------------------------------------------------


def test_goal_cost_terms():
    latents = jnp.array([[0.0, 0.0], [1.0, 0.0]])  # (2, 2)
    actions = jnp.ones((2, 2))
    z_goal = jnp.array([1.0, 0.0])
    # terminal 0, running = ‖(0,0) − (1,0)‖² = 1, effort = mean(2, 2) = 2
    c = goal_cost(latents, actions, z_goal, running_weight=0.5, action_weight=0.25)
    np.testing.assert_allclose(c, 0.0 + 0.5 * 1.0 + 0.25 * 2.0)


def test_goal_cost_horizon_one_is_finite():
    c = goal_cost(jnp.ones((1, 3)), jnp.zeros((1, 2)), jnp.zeros(3))
    assert jnp.isfinite(c)


def test_shift_plan():
    a = jnp.arange(6.0).reshape(3, 2)
    np.testing.assert_array_equal(shift_plan(a), [[2, 3], [4, 5], [0, 0]])


def test_evaluate_shapes():
    actions = jnp.zeros((7, H, A))
    latents, costs = evaluate(toy_rollout, cost, STEP, START, GOAL, actions)
    assert latents.shape == (7, H, 2)
    assert costs.shape == (7,)


# --- both planners ----------------------------------------------------------


@pytest.mark.parametrize("name", PLANNERS)
def test_shapes_and_bounds(name):
    actions, _ = run(name, jax.random.key(0))
    assert actions.shape == (H, A)
    assert actions.dtype == jnp.float32
    assert jnp.all(actions >= -1.0) and jnp.all(actions <= 1.0)


@pytest.mark.parametrize("name", PLANNERS)
def test_deterministic_given_key(name):
    a1, _ = run(name, jax.random.key(1))
    a2, _ = run(name, jax.random.key(1))
    a3, _ = run(name, jax.random.key(2))
    np.testing.assert_array_equal(a1, a2)
    assert not np.array_equal(a1, a3)


@pytest.mark.parametrize("name", ["cem", "mppi"])
def test_open_loop_reaches_goal(name):
    actions, _ = run(name, jax.random.key(3))
    z_final = toy_rollout(STEP, START, actions)[-1]
    assert jnp.linalg.norm(z_final - GOAL) < TOL


@pytest.mark.parametrize("name", PLANNERS)
def test_mpc_loop_reaches_goal(name):
    assert mpc(name, jax.random.key(4))[-1] < TOL


def test_terminal_only_cost_lags_in_mpc():
    """With only a terminal cost the plan just has to arrive *by step H*, and
    every replan moves that deadline back. The running term adds urgency.
    (docs/planning.md, "Cost".)"""
    lagging = mpc("cem", jax.random.key(4), n_steps=10, cost_fn=terminal_only_cost)
    urgent = mpc("cem", jax.random.key(4), n_steps=10, cost_fn=cost)
    assert urgent[-1] < 0.7 * lagging[-1]


# --- planner-specific -------------------------------------------------------


def test_cem_elite_cost_decreases():
    _, info = run("cem", jax.random.key(5))
    assert info.elite_cost[-1] < info.elite_cost[0]
    assert info.std.shape == (H, A)
    assert jnp.all(info.std >= CEMConfig().min_std)


def test_mppi_temperature_limits():
    """λ → 0: MPPI mean equals the best sample. λ → ∞: mean of all samples."""
    key = jax.random.key(6)
    base = dict(horizon=H, action_dim=A, n_iters=1, n_samples=64, noise_corr=0.0, include_mean=False)

    greedy, info = mppi_plan(
        key, MPPIConfig(**base, temperature=1e-6), toy_rollout, cost, STEP, START, GOAL
    )
    np.testing.assert_allclose(greedy, info.best_actions, atol=1e-5)
    assert info.ess[0] == pytest.approx(1.0, abs=1e-3)

    flat, info = mppi_plan(
        key, MPPIConfig(**base, temperature=1e6), toy_rollout, cost, STEP, START, GOAL
    )
    # Same key → same samples; recompute them and compare with their plain mean.
    (k,) = jax.random.split(key, 1)
    eps = jax.random.normal(k, (64, H, A))
    samples = jnp.clip(0.3 * eps, -1.0, 1.0)
    np.testing.assert_allclose(flat, samples.mean(axis=0), atol=1e-5)
    assert info.ess[0] == pytest.approx(64.0, rel=1e-3)


@pytest.mark.parametrize("name", ["cem", "mppi"])
def test_record_trace(name):
    """record=True fills info.trace without changing the plan."""
    import dataclasses

    plan, cfg = PLANNERS[name]
    a_plain, info_plain = plan(jax.random.key(7), cfg, toy_rollout, cost, STEP, START, GOAL)
    rec = dataclasses.replace(cfg, record=True)
    a_rec, info = plan(jax.random.key(7), rec, toy_rollout, cost, STEP, START, GOAL)
    assert info_plain.trace is None
    np.testing.assert_allclose(a_plain, a_rec, atol=1e-6)
    tr = info.trace
    assert tr.samples.shape == (cfg.n_iters, cfg.n_samples, H, A)
    assert tr.costs.shape == tr.weights.shape == (cfg.n_iters, cfg.n_samples)
    np.testing.assert_allclose(tr.weights.sum(axis=1), 1.0, rtol=1e-5)
    np.testing.assert_allclose(tr.mean[-1], a_rec if name == "mppi" else info.mean, atol=1e-6)


@pytest.mark.parametrize("rho", [0.0, 0.8])
def test_sample_noise_is_ar1(rho):
    """Unit variance at every step, lag-1 correlation ρ, and the exact
    finite-k variance of the summed noise (docs/planning.md, Exploration)."""
    e = sample_noise(jax.random.key(8), (40_000, 12, 2), rho)  # (N, H, A)
    assert e.shape == (40_000, 12, 2)
    np.testing.assert_allclose(e.var(axis=(0, 2)), 1.0, atol=0.03)
    lag1 = jnp.mean(e[:, 1:] * e[:, :-1])
    np.testing.assert_allclose(lag1, rho, atol=0.02)
    k = 6
    exact = k + 2 * sum((k - j) * rho**j for j in range(1, k))
    np.testing.assert_allclose(e[:, :k].sum(axis=1).var(), exact, rtol=0.05)


def test_include_mean_evaluates_current_plan():
    import dataclasses

    plan, cfg = PLANNERS["cem"]
    rec = dataclasses.replace(cfg, record=True, n_iters=1, init_std=0.5)
    init = jnp.full((H, A), 0.3)
    _, info = plan(jax.random.key(9), rec, toy_rollout, cost, STEP, START, GOAL, init)
    np.testing.assert_allclose(info.trace.samples[0, 0], init)
