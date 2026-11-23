# Model architecture

An action-conditioned JEPA world model trained with SIGReg, plus a latent planner and evaluation probes.

## Why there are two latent variables

A single frame doesn't show velocity, a hidden ball, or a key that has disappeared. So:

- **Observation latent** `z_t = f_θ(o_t)` — per-frame encoder output. **SIGReg applies here.**
- **Belief state** `b_t = g(b_{t-1}, z_t, a_{t-1})` — a recurrent state that has to carry memory.
- **Prediction** `ẑ_{t+1} = h(b_t, a_t)`.

The research question is about the **belief transition** g, and whether it keeps `b` distributed as N(0, I).

## Encoder f_θ

Small CNN: 4 conv layers (stride 2, channels 32→64→128→128), flatten, linear → `D` (default **D = 64**). No normalisation layer on the output; SIGReg sets the scale.

## SIGReg

For a batch of embeddings Z ∈ ℝ^{N×D} (flatten batch and time):

1. Sample M random unit directions u₁..u_M (resampled every step; default M = 256).
2. Project: s_m = Z u_m ∈ ℝ^N.
3. Compute a 1D goodness-of-fit statistic of each s_m against N(0, 1). LeJEPA uses the **Epps–Pulley** statistic, which compares empirical and Gaussian characteristic functions over a grid of frequencies.
4. Average over directions.

Implemented in `src/third_brain/losses/sigreg.py`, matching the reference library (t ∈ [0, 3], 17 points, symmetric doubling); differences from the paper's pseudocode are in `decisions.md`. Scale: a Gaussian batch scores ≈ 1.05 (not 0), a collapsed one ≈ 0.40 N (theory-notes §0). Tests: Gaussian ≈ null; low-rank, scaled, shifted and collapsed batches large. **Not** detected at D = 64: distributions with i.i.d. non-Gaussian coordinates (e.g. a uniform cube), whose random projections are nearly Gaussian (theory-notes §0).

## Losses

- **Prediction:** `L_pred = mean_k ‖ẑ_{t+k} − z_{t+k}‖²` over open-loop rollouts of k = 1..K steps. LeJEPA uses no stop-gradient or EMA teacher because SIGReg prevents collapse. Default: no stop-gradient; ablate it.
- **Total:** `L = L_pred + λ · L_SIG`. Check the paper's exact weighting convention; λ is the main hyperparameter.

## Belief state as implemented (M4 part A)

`models/predictors/belief.py`, `ModelConfig.dynamics = "mlp"` (P0):

- filter: `b_t = g(b_{t−1}, z_t, a_{t−1})`, `b_{−1} = 0`, `a_{−1} = 0`
- predict: `ẑ_{t+1} = z_t + h(b_t, z_t, a_t)` (residual, as M2's predictor; with b ignored it *is* M2's predictor)
- imagination: open-loop rollouts feed `ẑ` back into `g` in place of observations
- loss: filter over the training sequence, then K-step open-loop error from every start

Memory measure: dot velocity decoded from `b` (not visible in a frame without the cue, not implied by actions). Agent velocity is not a memory measure: `g` sees `a_{t−1}` and the agent's velocity ≈ `v_max · a_{t−1}` (an untrained belief already gives R² ≈ 0.97). Planning with beliefs: see Planner.

## Variants as implemented (M4 part B)

`models/predictors/recurrent.py`; `ModelConfig.dynamics` ∈ {mlp, lru, selective, invariant, invariant_sel}, `p3_input` ∈ {z, innovation}. All share the prediction head `ẑ_{t+1} = z_t + MLP_h([b_t, z_t, a_t])`.

- P1 LRU: `λ_j = exp(−exp(ν_j) + i·exp(φ_j))`, |λ| initialised in [0.9, 0.999], phase in (0, π/4]; input scaled by √(1 − |λ|²).
- P2 selective: `b' = d ⊙ b + (1 − d) ⊙ W_in[z, a]`, `d = exp(−softplus(W_Δ[z, a]) ⊙ exp(A_log))`, d ≈ 0.9 at init.
- P3: rotations by the **Cayley transform** `R = (I − A)⁻¹(I + A)` of skew A (exactly orthogonal, one solve; excludes rotations by exactly π), `R(a) = Cayley(a₁K₁ + a₂K₂)`, `W = Cayley(skew(S_W))` (≈ I at init), β = sigmoid(·) learned (init 0.1). `innovation` input: `u_t = (z_t − ρ z_{t−1})/√(1 − ρ²)`, ρ learned (init 0.9); the state carries z_{t−1}.
- Tested (`tests/models/test_recurrent.py`): LRU stable and forgets at rate |λ|; P3 keeps N(0, I) with independent inputs (variance within 0.03 of 1); with AR(1) inputs raw-z P3 inflates by (1 + aρ)/(1 − aρ) ≈ 12.7 (within 10%), the innovation input restores 1.

**Caveat for H1.** P3's guarantee is for b given N(0, I) inputs. In imagination its input is the predicted ẑ from a residual head, so ẑ can drift and pull b̃ along; the drift metrics log both ‖ẑ‖ and ‖b̃‖ (`drift_norm`, `drift_bnorm`).

## Belief-transition variants

| | Variant | Update | Preserves N(0, I)? |
|---|---|---|---|
| P0 | MLP | `b' = MLP([b, z, a])` | No guarantee |
| P1 | LRU-style | diagonal complex recurrence, eigenvalues `exp(−exp(ν) + iθ)`, input scaled by `√(1−\|λ\|²)` | Variance-normalised, not exact |
| P2 | Selective (Mamba-like) | decay depends on (z, a) | No |
| P3 | **Invariant** | `b' = √(1−β) · R(a) · b + √β · W z`, with R(a) = exp(S(a) − S(a)ᵀ) and W orthogonal | Exact if b, z independent N(0, I) (theory §4) |
| P3-sel | Invariant, selective | β = β(z, a) per dimension | Not exact; measure drift |

In P3 the **new observation plays the role of the noise**: under SIGReg, z ~ N(0, I), so injecting `√β · W z` instead of `√β · ε` keeps the variance at 1. Caveat: b and z are correlated in time, so exactness only holds approximately (theory §5). Measuring how approximate is part of H1.

Prediction head h: an MLP for all variants, so only the recurrence differs.

## Planner

- **CEM** over action sequences of horizon H: sample, roll out in latent space, score, refit a Gaussian over actions, repeat.
- **Cost:** `‖ẑ_H − z_goal‖²` plus a small sum over intermediate steps; `z_goal = f_θ(goal image)`.
- MPPI as an alternative. Execute the first action(s), replan (MPC).
- **Learned step-distance cost** (avenue A, theory-notes §11): `models/distance.py` (head φ), `losses/distance.py`, `scripts/train_distance.py` (frozen encoder), planning mode `distance`. Evaluated against BFS step counts on a lattice of agent positions (`probes/distance.py`, evaluation only).
- **Layout-conditioned distance** (procedural mazes): `LayoutDistanceHead`, d(x, y | e) = ‖φ([z_x, e]) − φ([z_y, e])‖ with e = CNN(real frame); in planning e comes from the current observation and is shared by all imagined states.
- **Belief models** (`planning/latent.py`): the planner starts from (s_t, z_t), with s filtered on every real frame; imagined rollouts feed ẑ back into the belief, as in training. `replan_every = k` executes k actions open loop per plan (k = 1: ordinary MPC).
- Implementation, derivations and tuning: `docs/planning.md`.

## Probes (evaluation only)

Ridge-regression or logistic probes from `z_t` and `b_t` to each ground-truth variable, trained after training on frozen latents. Report:
- R² or accuracy per variable
- **Memory curves:** key-colour accuracy vs steps since cue; hidden-ball position R² vs steps occluded
- **Nuisance leakage:** distractor-position R² (lower is better)

## Metrics vs horizon

For k up to 100 steps of open-loop rollout: prediction error, SIGReg statistic on predicted latents, **axis-aligned Epps–Pulley** on predicted latents (per coordinate and top PCA directions; catches drift SIGReg can't see, theory §0), per-direction variance of b (P3's correlated-input drift, theory §5), histogram of ‖ẑ‖/√D (should concentrate near 1, theory §1), and planning success.

## Masked patches (theory-notes §13; `models/patch.py`, `losses/masked.py`, `data/masks.py`)

- **PatchEncoder:** 64 × 64 frame → 8 × 8 grid of 8 × 8-pixel patches → linear embedding (width 128) + learned position embedding → 4 pre-LN transformer blocks (4 heads) → LayerNorm → linear → z ∈ ℝ^{64 × 32}. With a visibility mask, hidden patches are zeroed and excluded as attention keys.
- **MaskedPredictor:** context latents at visible positions, a learned mask token at hidden ones, + position embedding → 3 blocks → μ and log σ² (clipped to [−8, 4], starts at 0) per patch. `sample(T)`: μ + √T σ ε.
- **Loss:** (1 − λ) · MSE(μ, z) on hidden patches + λ · SIGReg(z) (per position by default, or pooled) + the σ NLL on the stop-gradient error. λ = 0.05. Targets: the same encoder on the full frame, no stop-gradient.
- **Masks:** an exact hidden fraction r ~ U[lo, hi] per frame, blob scale in patches.
- **Step 1 finding:** global attention lets every latent carry a scrambled agent position; use `encoder_radius = 0` (walls kept, 1-NN 0.99).
- **GridDynamics (step 2, `scripts/grid_world_model.py`):** tokens = linear(z_p) + position + linear(action), 4 global-attention blocks, μ = z_t + Δ (Δ starts at 0), log σ². Trained with K-step open-loop rollouts (K = 4) + per-position SIGReg + σ NLL. Evaluated by decoding grids with the nearest training-maze patch and checking the decoded agent path against the held-out maze's walls.
