# Planning in latent space: CEM and MPPI

Code: `src/third_brain/planning/` · Tests: `tests/planning/test_planners.py`

## The problem

At time t we have the world model's current state (belief `b_t`) and a goal latent `z_goal = f_θ(goal image)`. We want actions `a_t, ..., a_{t+H-1}` that drive the predicted latents towards the goal.

Written as an optimisation over a whole sequence `a = (a_0, ..., a_{H-1}) ∈ [-1, 1]^{H×A}`:

```
a* = argmin_a  C(a),     C(a) = cost(rollout(b_t, a), a)
```

`rollout` is the world model run open-loop for H steps. We treat C as a **black box**: we only evaluate it, never differentiate it. That's why both planners are *sampling* methods. They're robust to a non-smooth or badly conditioned model, and a batch of rollouts is cheap on a GPU with `vmap`. (Gradient-based planning through the model is possible, but it is more fragile and tends to exploit model errors.)

## How the code is structured

```
planning/
  common.py   goal_cost, evaluate (vmap rollouts + costs), shift_plan (warm start)
  cem.py      CEMConfig, cem_plan  -> (actions (H, A), CEMInfo)
  mppi.py     MPPIConfig, mppi_plan -> (actions (H, A), MPPIInfo)
```

The planners don't know about the world model. You give them two pure functions, each written for **one** sequence (the planner does the `vmap`):

```python
rollout_fn(model, start, actions) -> latents   # actions (H, A) -> latents (H, D)
cost_fn(latents, actions, goal)   -> scalar
```

and call:

```python
actions, info = cem_plan(key, cfg, rollout_fn, cost_fn, model, start, goal, init_mean)
```

Why the arguments are split this way:

- `cfg`, `rollout_fn` and `cost_fn` are **static** for `jax.jit`: they're part of the compiled program. Define the functions once (module level, or once at startup) and fix cost weights with `functools.partial` once. If you create a new lambda each step, jit recompiles each step.
- `model`, `start`, `goal` and `init_mean` are **traced** pytrees: the data can change between calls without recompiling.

### Plugging in the world model (sketch; check against the installed Flax)

Per CLAUDE.md, verify the NNX API against the installed version before relying on this. The idea is to split the module into a static graph and a state pytree, and rebuild it inside the pure function:

```python
graphdef, state = nnx.split(world_model)        # once

def rollout_fn(state, b0, actions):             # defined once
    model = nnx.merge(graphdef, state)
    return model.rollout(b0, actions)           # (H, A) -> (H, D), lax.scan inside

cost_fn = goal_cost                             # or functools.partial(goal_cost, running_weight=...)
```

### The MPC loop (receding horizon)

Open-loop plans go wrong as model error builds up, so we replan every step and execute only the first action:

```python
plan = None
for t in range(T):
    key, k_plan, k_env = jax.random.split(key, 3)
    actions, info = cem_plan(k_plan, cfg, rollout_fn, cost_fn, state, b_t, z_goal, plan)
    env_state, obs, env_info = env.step(k_env, env_state, actions[0], params)
    b_t = update_belief(b_t, encode(obs), actions[0])   # the model's filter step
    plan = shift_plan(actions)                          # warm start: a_1..a_{H-1}, 0
```

The warm start matters: the previous plan, shifted by one, is usually close to the new optimum. That's what lets classic MPPI get away with a single update per step.

## Cost

```
C = ‖ẑ_H − z_goal‖²  +  w_run · mean_{t<H} ‖ẑ_t − z_goal‖²  +  w_act · mean_t ‖a_t‖²
```

Scale: if ẑ and z_goal are independent N(0, I_D), then `E‖ẑ − z_goal‖² = E‖ẑ‖² + E‖z_goal‖² = D + D = 2D` (the cross term has zero mean). With D = 64, a "random" cost is about 128. Remember this when reading raw cost numbers.

**Why the running term matters (numerical check).** With only the terminal term, a plan just has to arrive *by step H*. In MPC every replan moves that deadline one step later, so the agent never needs to hurry. On the toy problem in the tests (CEM, i.i.d. noise, 20 MPC steps, goal at distance 1.12):

| w_run | distance after 5 / 10 / 15 / 20 steps |
|---|---|
| 0 | 0.78 / 0.49 / 0.28 / 0.13 |
| 0.1 | 0.63 / 0.26 / 0.06 / 0.01 |
| 1.0 | 0.55 / 0.14 / 0.02 / 0.02 |

`test_terminal_only_cost_lags_in_mpc` pins this down.

**A second version of the same problem: loops.** With correlated noise (next section) and `w_run = 0.1`, the agent reached the goal and then wandered off it, out to 0.44 away. The diagnosis, from printing the plans: every plan still *ended* at the goal (cost ≈ 0.004), but its first action headed away. A loop out and back costs almost nothing when only the endpoint really counts. Raising `w_run` to 1.0 makes every step count equally with the endpoint, and the wandering drops to about 0.15 (two steps' worth). Default: **`w_run = 1.0`**.

General lesson: the planner optimises exactly what the cost says. If the cost doesn't care *when* you get there, or *what you do in between*, neither will the plan.

## Exploration: correlated noise

Both planners explore by adding noise to the current plan. With i.i.d. noise at each step, the noise averages out over a few steps: a sample with σ = 0.5 drifts only **0.12** in 6 steps (measured), so the planner never imagines a sustained move such as "go 0.5 up, then across". On the `wall` scenario, i.i.d. CEM pins itself against the wall on every seed, even though the detour (about 16 steps) fits easily within the 25-step horizon. The optimum is reachable; the samples just never find it.

The fix is noise that's **correlated in time**, an AR(1) process along the horizon:

```
ε_0 = ξ_0,     ε_t = ρ ε_{t−1} + √(1 − ρ²) ξ_t,     ξ_t ~ N(0, I)
```

This is the same √(1−β) form as predictor P3: each step's noise still has variance 1, by induction: `Var ε_t = ρ² · 1 + (1 − ρ²) · 1 = 1`.

What changes is how the noise adds up. Unrolling, `Cov(ε_s, ε_t) = ρ^|t−s|`, so the sum over k steps has variance

```
Var(Σ_{t<k} ε_t) = Σ_s Σ_t ρ^|t−s| = k + 2 Σ_{j=1}^{k−1} (k − j) ρ^j
```

(the diagonal gives k; each lag j appears 2(k − j) times). For large k this tends to `k (1 + ρ)/(1 − ρ)`, but for short sums the exact formula matters:

| ρ | variance ratio over 6 steps, exact | measured | drift in 6 steps (σ = 0.5) |
|---|---|---|---|
| 0 | 1.0 | 1.0 | 0.12 |
| 0.8 | 4.1 | 4.1 | 0.24 |
| 0.9 | 4.9 | 4.9 | 0.27 |

(The large-k formula would have said 9 and 19, which is badly off at k = 6.) `test_sample_noise_is_ar1` checks the unit variance, the lag-1 correlation and the exact sum.

Effect on the toy scenarios (4 seeds each, `w_run = 1.0`):

| | open | wall | trap |
|---|---|---|---|
| CEM, ρ = 0 | 4/4, ~20 steps | 0/4 | 0/4 |
| CEM, ρ = 0.8 | 4/4, ~20 steps | **4/4, ~20 steps** | 0/4 |
| MPPI, ρ = 0 | 4/4, ~19 steps | 1/4 | 0/4 |
| MPPI, ρ = 0.8 | 4/4, ~20 steps | **4/4, ~20 steps** | 0/4 |

Default: **`noise_corr = 0.8`**. The trade-off: smooth samples are worse at fine, jittery corrections, which is why holding still at the goal also needs the stronger running cost.

`include_mean=True` (default) also adds the current plan itself, with zero noise, as one candidate, as iCEM does. On these toy problems it made no measurable difference. It's cheap insurance against an iteration making the plan worse.

**The trap fails, on purpose.** A long wall with the gap more than a horizon away: every sequence the planner can imagine ends closer to the goal by pushing into the wall, so that *is* the optimum of this cost. No optimiser fixes that. It needs a better cost (a learned value, or distance through free space) or a longer horizon. Keep it in mind for stage 2 (two rooms and a doorway).

## CEM

**Intuition. Keep a Gaussian "belief" over good action sequences. Sample many, keep the best few, move the Gaussian onto them, repeat. It's evolution with a Gaussian population.

**Algorithm.** μ, σ ∈ ℝ^{H×A} (a separate mean and spread per time step and action dimension):

```
repeat n_iters times:
    a⁽ⁿ⁾ = clip(μ + σ ⊙ ε⁽ⁿ⁾),  ε⁽ⁿ⁾ ~ N(0, I),   n = 1..N
    c⁽ⁿ⁾ = C(a⁽ⁿ⁾)
    E    = indices of the K smallest c⁽ⁿ⁾                (elites)
    μ ← m·μ + (1−m) · mean_{n∈E} a⁽ⁿ⁾
    σ ← max(m·σ + (1−m) · std_{n∈E} a⁽ⁿ⁾,  σ_min)
return μ
```

**Why "refit to the elites" is the right update.** The elite mean and standard deviation are the maximum-likelihood fit of a Gaussian to the elite samples. Step by step:

1. Define the target as the samples' distribution restricted to "good" sequences: `q(a) ∝ p_μ,σ(a) · 1[C(a) ≤ γ]`, where γ is the K-th smallest cost.
2. We want the Gaussian closest to q: `min_{μ',σ'} KL(q ‖ p_{μ',σ'})`.
3. `KL(q‖p) = E_q[log q] − E_q[log p]`. The first term doesn't depend on (μ', σ'), so this is the same as maximising `E_q[log p_{μ',σ'}(a)]`.
4. Estimate the expectation with our samples from q, which are exactly the elites: maximise `(1/K) Σ_{n∈E} log p_{μ',σ'}(a⁽ⁿ⁾)`. That's Gaussian maximum likelihood, whose solution is the elite sample mean and (population) std.

That's where the "cross-entropy" in the name comes from: `−E_q[log p]` is the cross-entropy of p relative to q.

**Knobs.**

| | Default | Effect |
|---|---|---|
| `n_samples` N | 256 | More = better search, linear cost |
| `n_elites` K | 32 | Smaller K = greedier, collapses faster; K/N ≈ 5–15% is typical |
| `n_iters` | 5 | Refits per call; with warm starts 2–5 is plenty |
| `init_std` | 0.5 | Starting exploration, relative to the [-1, 1] range |
| `min_std` | 0.05 | Stops σ collapsing to 0, which would freeze the search |
| `momentum` m | 0.1 | Smooths the refit; damps jumpy updates |
| `noise_corr` ρ | 0.8 | Time correlation of the sampling noise (see Exploration) |

**Diagnostic.** `info.elite_cost` should fall across iterations. If it's flat, σ is too small or the cost has no signal. If it falls but the agent still fails, suspect the model rather than the planner (see below).

## MPPI

**Intuition.** CEM throws away every non-elite sample. MPPI keeps all of them, and averages them with weights that fall off exponentially with cost. A sample slightly worse than the best still counts a little.

**Algorithm.**

```
a⁽ⁿ⁾ = clip(μ + σ ε⁽ⁿ⁾)
w⁽ⁿ⁾ = softmax_n( −(c⁽ⁿ⁾ − min c) / λ )
μ   ← Σ_n w⁽ⁿ⁾ a⁽ⁿ⁾
```

**Where the softmax comes from.** Look for a distribution q over sequences that has low expected cost but stays close to the sampling distribution p:

```
min_q  E_q[C(a)] + λ · KL(q ‖ p)
```

1. Write it out: `∫ q(a) C(a) da + λ ∫ q(a) log(q(a)/p(a)) da`, subject to `∫ q = 1`.
2. Add a Lagrange multiplier η for the constraint and set the derivative with respect to q(a) to zero: `C(a) + λ(log q(a) − log p(a) + 1) + η = 0`.
3. Solve for q: `log q(a) = log p(a) − C(a)/λ + const`, so `q*(a) ∝ p(a) · exp(−C(a)/λ)`.
4. Our samples come from p, so to take expectations under q* we weight each sample by `q*/p ∝ exp(−c⁽ⁿ⁾/λ)` and normalise. That's the softmax. The new mean is the estimate of `E_{q*}[a]`.

Subtracting `min c` multiplies every weight by the same constant, so the softmax doesn't change. It only stops `exp` overflowing.

**The two limits (numerical check, `test_mppi_temperature_limits`).** λ → 0 puts all the weight on the best sample (ESS = 1). λ → ∞ gives equal weights, so μ is the plain sample mean (ESS = N). CEM sits in between, with a hard cut: weight 1/K on each elite and 0 on the rest.

**Effective sample size** `ESS = 1 / Σ w²` ranges from 1 (all weight on one sample) to N (uniform weights). It's the most useful dial for tuning λ: aim for roughly 5–30% of N.

**Why `normalize_costs=True` is the default (numerical check).** In textbook MPPI, λ is in cost units. As the plan improves, the costs bunch up, so a fixed λ becomes relatively huge, the weights flatten out, and refinement stalls. On the toy problem (5 iterations, N = 256, i.i.d. noise, `w_run = 0.1`):

| Setting | ESS per iteration | Final error |
|---|---|---|
| raw costs, λ = 0.05 | 3 → 5 → 22 → 83 → 133 | 0.16 |
| normalised, λ = 0.1 | 1 → 2 → 4 → 12 → 24 | 0.02 |

Both get less greedy as the costs bunch up, but the raw version ends up weighting half the samples almost equally (133 of 256), while the normalised one stays in the useful 5–30% band.

With normalisation, the cost gaps are divided by `std(c)` before the softmax, so a sample whose cost is λ standard deviations above the best gets e⁻¹ ≈ 0.37 times the best sample's weight. Our latent costs change scale with D and during training, so a unitless λ saves retuning. Set `normalize_costs=False` for the textbook version.

**Knobs.** `noise_std` (fixed σ, default 0.3), `temperature` λ (0.1 normalised), `n_iters` (1 = classic, relying on the warm start; 3–5 if you want more refinement per step), `noise_corr` ρ (0.8, see Exploration).

**Left out on purpose.** The full MPPI derivation adds a control-cost term `λ · μᵀ Σ⁻¹ ε` to each sample's cost. It acts as an energy penalty that pulls actions towards zero; `action_weight` in `goal_cost` plays a similar role, so it's omitted here. Add it if the experiments call for it.

## CEM or MPPI?

| | CEM | MPPI |
|---|---|---|
| Uses | top-K samples, hard cut | all samples, soft weights |
| σ | adapts (shrinks as it converges) | fixed |
| Per-step cost | typically several iterations | 1 iteration + warm start |
| Good when | the cost landscape is multimodal (hard cut + adaptive σ commits to one mode) | you want smooth, cheap, real-time control |

Default for M3: **CEM**, as in `architecture.md`. Run MPPI as a check that conclusions don't depend on the planner.

## Planning and this project's question

A sampling planner **searches for sequences the model scores well**, including ones where the model is wrong. Long, unusual action sequences push the rollout into regions of latent space the encoder never produced, and the cost there is meaningless. This is exactly what H3 is about: if predicted latents drift away from N(0, I), planning should suffer at long horizons.

Two things to log during planning, beyond success:

- `‖ẑ_t‖/√D` along the chosen plan (should stay near 1, theory §1).
- The gap between the planner's predicted final cost (`info.best_cost`) and the cost actually reached in the environment. A growing gap with horizon is model exploitation.

A possible extension (status: **conjecture**, not implemented): add a penalty `w_prior · mean_t (‖ẑ_t‖²/D − 1)²` to keep plans inside the region where the latents look like N(0, I). Worth testing only after H3 is measured without it, otherwise it hides the effect we're trying to measure.

## Watching it plan

```bash
uv run python scripts/viz/watch_planner.py --planner cem --scenario wall
uv run python scripts/viz/watch_planner.py --planner mppi --scenario trap --seed 3
uv run python scripts/viz/watch_planner.py --help     # all knobs
```

This writes `experiments/YYYY-MM-DD-watch-<planner>-<scenario>/planner.gif` (plus `final.png`, `config.json`, `metrics.jsonl`, `README.md`). In the GIF:

- **grey lines**: every future the planner imagined this iteration
- **orange**: the ones it kept (CEM elites) or weighted (MPPI, opacity = weight)
- **red**: the current plan; **blue**: where the agent has actually been
- **top right**: every candidate's cost, sorted; you can see CEM's hard cut and MPPI's soft fade
- **bottom right**: distance to goal over the episode

The first 3 control steps show every iteration, so you can watch the samples converge; after that it's one frame per step. Things to look for: on `wall` (seed 0), iteration 3 of step 0 has the elites split between going over and under the wall, with the mean plan pointing straight into it. CEM has to commit to one side. On `trap`, the whole cloud presses into the wall: that's the cost's optimum, not a search failure.

The world model here is the true toy dynamics. When the real model exists (M3), the same picture becomes: imagined rollouts decoded to (x, y) by the agent-position probe, drawn over real `env.render` frames, so you can watch the imagined futures drift from what actually happens. That's H3 made visible.

## Toy problem used in the tests

`z_{t+1} = z_t + 0.1 · a_t` in 2D, start at 0, goal (1, −0.5), H = 16. Simple enough that the right answer is obvious, which makes it a good place to try out knob changes before touching the real model.
