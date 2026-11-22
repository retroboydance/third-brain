# Theory notes

Status tags: **[established]** known result, **[conjecture]** plausible and testable, **[analogy]** suggestive only, **[open]** unknown.
Each section should have a check in `scripts/checks/`.

**Checks (M0, 2026-11-20).** `uv run python scripts/checks/sN_*.py` prints measured vs predicted and saves a figure to `docs/figures/checks/`; `uv run pytest` runs fast versions of all of them. All of §1–§6 pass on 8 seeds. Three statements below were corrected because the checks didn't support them as written (§2, §5, §6), and §0 and §5 gained derived results.

---

## §0 What a SIGReg value means [established, derived here]

Implementation: `src/third_brain/losses/sigreg.py`, matching the reference library. For one projection s ∈ ℝ^N the Epps–Pulley statistic is

  EP(s) = N ∫ |φ̂(t) − φ(t)|² w(t) dt,  φ̂(t) = (1/N) Σ_n e^{i t s_n},  φ(t) = w(t) = e^{−t²/2}.

**A Gaussian batch does not score 0.** Intuition: φ̂ is an average of N random unit complex numbers, so it fluctuates around φ, and the N in front exactly cancels the 1/N shrinkage of that fluctuation.

1. For fixed t, φ̂(t) is a mean of N i.i.d. terms e^{its_n}, each with mean φ(t) and E|e^{its}|² = 1.
2. So E|φ̂(t) − φ(t)|² = Var(φ̂(t)) = (1/N)(1 − φ(t)²).
3. E[EP] = ∫ (1 − e^{−t²}) e^{−t²/2} dt = ∫ e^{−t²/2} dt − ∫ e^{−3t²/2} dt.
4. With ∫ e^{−a t²} dt = √(π/a): E[EP] = √(2π) − √(2π/3) ≈ **1.059**, for any N. (1.052 on our grid, which stops at |t| = 3.)

**A collapsed batch** (all s_n = 0): φ̂ = 1, so EP = N ∫ (1 − e^{−t²/2})² e^{−t²/2} dt = N(√(2π) − 2√π + √(2π/3)) ≈ **0.409 N** (0.402 N on our grid). It grows with N, so collapse is penalised harder in bigger batches.

**Blind spot: product distributions in high D.** Project z with i.i.d. non-Gaussian coordinates (excess kurtosis κ) onto a uniformly random unit u. The projection has excess kurtosis κ Σ_i u_i⁴, and E u_i⁴ = 3/(D(D+2)), so on average **κ · 3/(D+2)**: the non-Gaussianity fades like 1/D (central limit theorem). For a unit-variance uniform cube (κ = −1.2), N = 2048:

| D | SIGReg, random directions | SIGReg along the coordinate axes | projection kurtosis, measured / theory |
|---|---|---|---|
| 2 | 19.8 | 37.8 | −0.90 / −0.90 |
| 8 | 2.2 | 33.2 | −0.35 / −0.36 |
| 64 | 1.0 (≈ Gaussian) | 33.7 | −0.054 / −0.055 |

At D = 64, SIGReg cannot tell the cube from a Gaussian (it only becomes detectable around N ≈ 65k: 1.57). The flip side: what SIGReg can't see, it doesn't penalise, so an encoder could have strongly non-Gaussian *coordinates* while passing SIGReg. **Consequence for H1:** a SIGReg-only drift metric is blind to this kind of drift. Also log the axis-aligned statistic (EP of each latent coordinate, and of the top PCA directions). Checks: `tests/losses/test_sigreg.py`.

---

## §1 Concentration on a shell [established]

If z ~ N(0, I_D), then ‖z‖² ~ χ²_D, with mean D and variance 2D. So ‖z‖/√D → 1, with spread ≈ 1/√(2D).

**Intuition:** in high dimensions almost all Gaussian samples lie in a thin shell of radius √D. The *direction* carries nearly all the information.
**Check:** sample, plot a histogram of ‖z‖/√D for D = 2, 16, 64, 256.
**Result:** mean and variance of ‖z‖² match D and 2D to < 1%; the spread of ‖z‖/√D matches the exact χ formula, std = √(D − m²)/√D with m = √2 Γ((D+1)/2)/Γ(D/2). The approximation 1/√(2D) is 8% off at D = 2 (0.46 vs 0.50) and within 1% from D = 16. `scripts/checks/s1_shell.py`

![§1](figures/checks/s1_shell.png)

## §2 Rotation invariance [established]

For any orthogonal R, Rz ~ N(0, I) when z ~ N(0, I), because the covariance is R I Rᵀ = I. (Maxwell's characterisation: the isotropic Gaussian is the only distribution with independent coordinates that's rotation-invariant.)

**Consequence:** rotations are the symmetry group of SIGReg's target distribution.
~~**Check:** rotate samples; SIGReg statistic unchanged.~~ **Corrected:** that check can't fail, so it tests nothing. (Rz)ᵀu = zᵀ(Rᵀu), so SIGReg(Rz; U) = SIGReg(z; RᵀU) exactly, and RᵀU is as uniformly random as U. So *expected* SIGReg is rotation invariant for **every** distribution: a property of slicing, not of the Gaussian.
**Check (revised):** rotation leaves the Gaussian's *coordinate* distributions unchanged, and changes a non-Gaussian's.
**Result:** the identity holds exactly (difference 0 in float32). Gaussian, D = 64: axis-aligned EP ≈ 1.05 before and after a random rotation. Uniform cube: axis EP ≈ 130× the null value before rotation, ≈ null after (its rotated coordinates are CLT sums, §0). `scripts/checks/s2_rotation.py`

![§2](figures/checks/s2_rotation.png)

## §3 Rotations from the Lie algebra [established]

If S is any D×D matrix, A = S − Sᵀ is skew-symmetric and R = exp(A) is a rotation (orthogonal with det = +1). A smooth flow dz/dt = A z traces paths on the sphere.

**Code:** `jax.scipy.linalg.expm(S - S.T)`.
**Check:** ‖RᵀR − I‖ ≈ 0, det R ≈ 1; norms preserved along the flow.
**Result:** float32, D = 64: max |RᵀR − I| ≤ 1.1e-5 for spectral radius up to ~250; det R within ~D · 1e-5 of 1 (the determinant compounds the per-singular-value error). Norm along the flow constant to 1e-6 over t ∈ [0, 10]. Don't integrate the flow with Euler: for skew A, zᵀAz = 0, so ‖z + hAz‖² = ‖z‖² + h²‖Az‖² exactly, and every step spirals out (norm ×2.0 by t = 10 with h = 0.05). `scripts/checks/s3_expm.py`

![§3](figures/checks/s3_expm.png)

## §4 Variance-preserving update [established]

If b ~ N(0, I) and ε ~ N(0, I) are independent and R is orthogonal, then

  b' = √(1−β) R b + √β ε ~ N(0, I),

because a sum of independent Gaussians is Gaussian and Cov(b') = (1−β) R Rᵀ + β I = I.

- This is the **preconditioned Crank–Nicolson (pCN)** proposal from MCMC, with a rotation added, and the same form as the **DDPM forward process**.
- **Continuous-time limit** (β = dt): dz = −½ z dt + dW, an Ornstein–Uhlenbeck process with stationary distribution N(0, I). A rotation term A z can be added to the drift without changing that.

**Check:** iterate 1000 steps from N(0, I) and confirm the mean, covariance and SIGReg statistic stay put.
**Result:** from N(0, I) (N = 8192, D = 64, β = 0.1): covariance error stays at the sampling floor √((D² + D)/N) = 0.71, ‖b‖²/D = 1.000, SIGReg = 1.06 (null 1.05). Extra check, from a collapsed start b₀ = 0: unrolling gives Cov_t − I = (1−β)^t (R^t C₀ R^{−t} − I), and the Frobenius norm is rotation invariant, so ‖Cov_t − I‖_F = (1−β)^t √D. Measured matches to < 2% once sampling noise is included. That noise floor is (1 − (1−β)^t)√((D² + D)/N), because the true covariance is (1 − (1−β)^t) I, not I; my first version used the full floor and was 5–9% off. Continuous time: (A − ½I)Σ + Σ(A − ½I)ᵀ + I = 0 holds at Σ = I because A + Aᵀ = 0. `scripts/checks/s4_vp_update.py`

![§4](figures/checks/s4_vp_update.png)

## §5 When state-dependent transitions preserve N(0, I) [open, with partial results]

The deterministic part T(b) = R(·) b preserves N(0, I) iff T *pushes N(0, I) forward to itself*.

- **R depends only on the action a, and a is independent of b:** preserved [established].
- **R depends on b only through ‖b‖:** preserved [established]. Each sphere is mapped to itself by a fixed rotation, so the uniform distribution on each sphere and the radius distribution are both unchanged.
- **General R(b):** not preserved in general [established, by counterexample]. In 2D, rotate b by 0.5 sin φ(b), where φ is b's angle. The map φ ↦ φ + 0.5 sin φ is a bijection of the circle, but it stretches angles near 0 (slope 1.5) and squeezes them near π (slope 0.5), so the angle density stops being uniform. After one step SIGReg is ≈ 600× the null value; after 20 steps, nearly all the mass sits at φ = π. Characterising *useful* subfamilies is still part of the research question [open].
- **P3 injects W z instead of ε:** exact only if z is independent of b. In a trajectory they are correlated. **The resulting drift has a closed form** [established, derived here], below.
- **State-dependent β:** breaks per-step invariance. One step of b' = √(1−β(b)) b + √β(b) ε with b ~ N(0, I) gives coordinate-averaged variance **1 − Cov(β(b), ‖b‖²/D)** [established, derived here]: E‖b'‖²/D = E[(1−β)‖b‖²]/D + E[β] = 1 − (E[β r] − E[β]E[r]) with r = ‖b‖²/D, E r = 1. Forgetting faster where the norm is large shrinks the variance. Measured 0.9803 vs predicted 0.9798. Whether the *dataset-level* distribution can stay N(0, I) is still [open].

**P3 with correlated observations, derived.** Model the observation latents as an AR(1): z_t = ρ z_{t−1} + √(1−ρ²) ξ_t, each z_t ~ N(0, I), with ξ fresh noise. P3 is b_{t+1} = a R b_t + c z_t with a = √(1−β), c = √β. (W = I without loss of generality.)

*Intuition.* If R ≈ I, the same z direction keeps getting added, in phase, like pushing a swing in time: the variance builds up. If R turns the state between steps, the repeated pushes land in different directions and partly cancel.

1. Cross-covariance K = E[b_t z_tᵀ]. b_t depends only on z_{t−1}, z_{t−2}, …, and z_t = ρ z_{t−1} + fresh noise, so K_t = ρ E[b_t z_{t−1}ᵀ] = ρ E[(a R b_{t−1} + c z_{t−1}) z_{t−1}ᵀ] = ρ(a R K_{t−1} + c I). At stationarity: **K = cρ (I − aρR)⁻¹**.
2. Covariance Σ = E[b bᵀ] at stationarity: Σ = a² R Σ Rᵀ + c² I + ac (R K + Kᵀ Rᵀ).
3. Everything is a function of R, which is normal. In a rotation plane with angle θ, R acts like the complex number e^{iθ}, K like k = cρ/(1 − aρe^{iθ}), and Σ like a real scalar s (it commutes with R). Step 2 becomes s = a² s + c² + 2ac · Re(e^{iθ} k).
4. Use 1 − a² = c² = β and divide by β: s = 1 + 2aρ · Re[e^{iθ}/(1 − aρ e^{iθ})]. Multiply top and bottom by the conjugate (1 − aρ e^{−iθ}): Re[…] = (cos θ − aρ)/(1 − 2aρ cos θ + a²ρ²).

  **s(θ) = 1 + 2aρ (cos θ − aρ) / (1 − 2aρ cos θ + a²ρ²)**

Sanity checks: ρ = 0 gives s = 1 (fresh noise, §4). θ = 0 (no rotation) gives **(1 + aρ)/(1 − aρ)**. θ = π gives (1 − aρ)/(1 + aρ). s > 1 exactly when cos θ > aρ.

Numbers, β = 0.1 (a = 0.949): ρ = 0.5 → s(0) = 2.8; ρ = 0.9 → s(0) = **12.7**, s(π) = 0.08. Simulated variances match s(θ) to within 4% in all 32 planes, for ρ ∈ {0, 0.5, 0.9}. `scripts/checks/s5_state_dependent.py`

**Confirmed in a trained model (M4, `experiments/2026-11-21-m4-variants`).** Real stage-1 latents have lag-1 autocorrelation ρ = 0.946. Plain P3 learned β = 0.071 (a = 0.964); the formula (R ≈ I) predicts Var(b) ≈ 21.7, ‖b‖/√D ≈ 4.65; measured while filtering real frames: 4.32. With the innovation input (learned ρ = 0.895), the belief stays at ‖b‖/√D ≈ 0.75–0.82 over 64 imagined steps, and keeps imagined latents at the right scale (‖ẑ‖/√D 1.02 ± 0.04 at 64 steps vs 1.11 for P0, 5 seeds); its accuracy is ≈ 2× worse than P0 at 16–32 steps and only marginally better at 64 (not significant).

**Why it matters (candidly).** Consecutive frames of a smooth environment give highly correlated z, so ρ will be close to 1 for most latent directions. Then P3 is not N(0, I)-preserving in practice: its variance inflates in slowly-rotating directions and deflates in fast ones. That cuts against H1 as stated. Things to try [conjecture]: (i) inject the innovation z_t − E[z_t | past] (for an AR(1), exactly √(1−ρ²) ξ_t) instead of z_t; (ii) pick β per direction so s(θ) = 1; (iii) measure ρ on real encoder latents before building P3. Recorded in `docs/decisions.md` as an open issue for M4.

![§5](figures/checks/s5_state_dependent.png)

## §6 Forgetting rate: the data processing inequality [established]

Along a Markov chain b₀ → b₁ → … → b_t, I(b₀; b_t) can only stay the same or decrease. Invertible deterministic steps keep it constant (no forgetting); noise or non-invertibility make it decrease.

For the §4 update with fixed R and fixed β, b_t = (1−β)^{t/2} R^t b₀ + (independent Gaussian noise with variance 1 − (1−β)^t). ~~Each coordinate has squared correlation ρ² = (1−β)^t with b₀~~ **Corrected:** that's only true when R = I; with a rotation, the information moves to other coordinates. The right argument uses *canonical* correlations, the singular values of the whitened cross-covariance (1−β)^{t/2} R^t. R^t is orthogonal, so all D of them equal (1−β)^{t/2}, and for jointly Gaussian variables I = −½ Σ_k log(1 − ρ_k²), so

  **I(b₀; b_t) = −(D/2) · log(1 − (1−β)^t)**   (nats).

**Intuition:** fixed β gives one memory half-life for *everything*: the cue and the nuisance fade at the same rate. That's why selectivity (H2) is needed.
**Check:** estimate I(b₀; b_t) from samples (Gaussian closed form from the empirical correlation) and compare with the formula.
**Result:** D = 64, β = 0.05, N = 100k. The joint-Gaussian estimate ½(log det Ĉ₀₀ + log det Ĉ_tt − log det Ĉ) matches the formula within 0.2% for t ≤ 50 (e.g. 29.24 vs 29.22 nats at t = 10). At t = 100 it reads 0.214 vs 0.190: the expected plug-in bias of ≈ D²/(2N) = 0.02 nats. The naive per-coordinate estimate gives 0.47 nats where the truth is 95.9: it misses the rotation entirely. Correlation half-life: ln 2 / (−ln(1−β)) = 13.5 steps. `scripts/checks/s6_forgetting.py`

![§6](figures/checks/s6_forgetting.png)

## §7 Where a jammer attacks [established]

Parallel Gaussian channels with signal powers p_i and noise σ². The rate is Σ ½ log(1 + p_i / (σ² + j_i)). The marginal damage from extra jamming power j_i increases with p_i, so a power-limited jammer targets the **strong** directions (the optimal solution is water-filling).
This is the opposite failure mechanism from LeJEPA's argument, where downstream tasks aligned with **weak** directions suffer. So "nuisance as jammer" and "nuisance as unknown task" are different models [analogy: don't merge them].
**Check:** minimise the rate over jammer allocations numerically for an anisotropic p.

## §8 Symmetrizability and the look-alike distractor [conjecture]

In arbitrarily varying channels, a channel is *symmetrizable* when the adversary can imitate a valid input, so the receiver can't tell which is real. With deterministic codes, capacity is then zero. For the Gaussian AVC this happens when jammer power ≥ transmitter power (Csiszár–Narayan).

**Analogue:** a look-alike distractor with the same appearance and the same motion statistics as the agent. From frames alone, which dot is the agent isn't identifiable.
**Prediction (H4):** actions act as side information that breaks the symmetry. Only the agent responds to a_t. So an action-conditioned JEPA should identify and track the agent, and an action-free one shouldn't. This parallels Remark 2 / Example 3 of Chen & Boche, where an auxiliary variable makes an otherwise symmetrizable channel usable.

## §9 Adversarial vs compound nuisance [analogy]

Nature doesn't adapt to the model, so the nuisance is closer to a **compound channel** (a fixed but unknown law) than to an AVC. Under a compound model, symmetrizability-style zero-capacity results mostly disappear. The look-alike setting is the one place where the "imitating adversary" picture is built in by design.

## §10 Gaussian latents vs linear readout of a uniform variable [established, derived here]

*Found in M2 (experiments/2026-11-20-m2-cpu-check).* In stage 1 the agent position x is ≈ uniform. A linear probe reads x along some direction w; SIGReg wants the projection s = w·z to be N(0, 1). How well can a Gaussian s track a uniform x?

*Intuition.* The best a Gaussian can do is to be a monotone re-labelling of x: s = g(x) = Φ⁻¹(F(x)), which stretches the uniform's flat ends into Gaussian tails. The stretching is the unavoidable loss.

1. Write U = F(x) ~ Uniform(0, 1) and Z = Φ⁻¹(U) ~ N(0, 1), so U = Φ(Z). Correlation is unchanged by the affine map x ↦ U.
2. Cov(U, Z) = E[Φ(Z) Z]. Stein's lemma, E[h(Z) Z] = E[h′(Z)] for Z ~ N(0, 1), gives E[φ(Z)] = ∫ φ(t)² dt = 1/(2√π).
3. Var U = 1/12, Var Z = 1, so corr(U, Z) = (1/(2√π)) / √(1/12) = √(3/π).
4. No Gaussian s can do better: the comonotone coupling maximises correlation for fixed marginals.

**Linear R² ≤ 3/π ≈ 0.955** per uniformly distributed variable, if that projection is exactly Gaussian. Check: 2M samples give corr² = 0.95489 (3/π = 0.95493).

An earlier version of this argument assumed s = ρ x̃ + independent Gaussian noise, giving excess kurtosis −1.2 ρ⁴ (−0.97 at R² = 0.9) and suggesting a hard conflict. That was too strong: the regression residual is only *uncorrelated* with x, not independent, and the monotone g beats it.

**Consequences.** M2's "R² > 0.9" target is achievable but within 0.055 of a hard ceiling, and needs a very specific nonlinear shape along one direction. A nonlinear probe has no such ceiling (5-NN: R² = 0.999 in the M2 run). For later stages, variables with Gaussian-like distributions are not limited this way; bounded, uniform-ish ones (positions in a box) are.

**Related, for planning (M3) [measured, not derived].** In the same run, latent distance ‖z(p) − z(q)‖² rises with physical distance only until the agent discs stop overlapping (≈ 0.1–0.2), then plateaus near 2D (two independent N(0, I) samples) and even falls. Images of non-overlapping discs are equally different, a one-step loss (moves ≤ 0.05) teaches no long-range geometry, and SIGReg spreads such frames out like independent samples. A goal cost ‖ẑ − z_goal‖² then only "sees" the goal from nearby. [open: does multi-step prediction (K > 1), a lower λ, or a different cost fix this?]

## §11 A planning cost that counts steps [established theorem; design consequences measured]

*Why (B3, stage 2).* Planning failed mainly through the cost, not the model: even the true dynamics with a straight-line cost reach only 71–88% of goals in the other room, because pushing against the wall reduces straight-line distance. The cost we want is the number of steps to the goal along the best route, d_G. We can't compute it (it needs the dynamics and a search), but we can learn it from the same random trajectories the world model trains on.

*Intuition.* Think of distances as elastic strings between states. Every observed transition s → s′ is a rope of length 1: the two ends can't be further apart than one step. Now pull every pair of states apart as far as the ropes allow. Two states in the same room are held close by short chains of ropes; two states on opposite sides of the wall can only be held via chains through the doorway, so they end up as far apart as the detour is long. The tightest chain is the shortest path.

**Theorem.** Let G = (V, E) be the transition graph (edges = possible one-step moves). Among all functions d: V × V → [0, ∞) that satisfy

  (i) d(u, v) ≤ 1 for every edge (u, v) ∈ E, and
  (ii) the triangle inequality d(u, w) ≤ d(u, v) + d(v, w),

the pointwise largest is the shortest-path distance d_G (number of steps on a shortest path).

*Proof, step by step.*
1. d_G is feasible: an edge is a path of one step, so d_G(u, v) ≤ 1 on edges (i); and a shortest path u → v followed by one v → w is *a* path u → w, so d_G(u, w) ≤ d_G(u, v) + d_G(v, w) (ii).
2. Any feasible d is below d_G: take a shortest path u = v₀, v₁, …, v_k = w, so k = d_G(u, w). Applying (ii) k − 1 times, d(u, w) ≤ Σᵢ d(vᵢ, vᵢ₊₁), and by (i) each term is ≤ 1, so d(u, w) ≤ k = d_G(u, w).
3. So d_G is feasible and dominates every feasible d: it is the maximum. ∎

With slack: if d is a metric with d ≤ 1 + ε on edges, the same argument gives d ≤ (1 + ε) d_G. Source: folklore in metric geometry; used for goal-reaching RL as quasimetric RL (Wang et al. 2023, "Optimal Goal-Reaching Reinforcement Learning via Quasimetric Learning").

*How to learn it.* Parameterise d(s, g) = ‖φ(s) − φ(g)‖ for a learned map φ. A norm of a difference is symmetric and satisfies (ii) automatically, so only (i) and "as large as possible" need training:

  maximise  E_{(s, g) random pairs} d(s, g)   subject to   E_{(s, s′) transitions} relu(d(s, s′) − 1)² ≈ 0,

solved with a penalty whose multiplier rises while the constraint is violated (dual ascent). Only frames and their time order are used: no ground truth, no rewards.

**Numerical check** (`scripts/checks/s11_temporal_distance.py`; 21 × 21 two-room grid, king moves, doorway of 4 cells; φ a free 64-d table per cell; 12 goals in the right room, starts in the left room):

| cost to goal | greedy descent reaches the goal | Spearman ρ with d_G | mean relative error |
|---|---|---|---|
| shortest path d_G | 100% | 1 | 0 |
| straight line (ignores the wall) | 18% | 0.71 | 0.14 |
| random-walk hitting time | 100% | 0.85 | (other units) |
| learned, ℓ∞ norm | 91% | 0.92 | 0.04 |
| learned, ℓ2 norm | **100%** | **0.96** | 0.07 |

Both learned metrics stay below (1 + ε) d_G everywhere (ε ≈ 0.05, the penalty's slack), as the theorem requires.

*What the check says for the design.*
- **ℓ2, not ℓ∞.** ℓ∞ fits the values better (every finite metric embeds exactly in ℓ∞: Fréchet's embedding φ_k(u) = d(u, a_k)), but a max of coordinates is flat in most directions, so greedy descent stalls on ties (91%). ℓ2 is smooth and ranks neighbours consistently, which is what CEM needs.
- **Not time-gap regression.** Regressing the time between two frames of a random-policy episode estimates random-walk times. The hitting time is a valid descent potential (h(u) = 1 + mean over neighbours of h, so some neighbour is always lower), but it is badly distorted at bottlenecks: almost flat across the far room (ρ = 0.85), so the planner can't tell near from far there.
- **Units.** d counts the fastest observed transitions. The random policy often moves at full speed (clipped OU actions), so one unit ≈ one full-speed step; slower transitions are just non-binding constraints.
- **Reversible dynamics only.** Stages 1–2 are reversible, so a symmetric d is right. Irreversible events (picking up a key, stage 5) need an asymmetric quasimetric. [open]

**Where SIGReg comes in [conjecture].** Under SIGReg, z ~ N(0, I_D), and two unrelated frames have ‖z − z′‖² ≈ 2D with spread O(√D) (§1): every far pair looks equally far. That is the plateau M3 found, and why ‖ẑ − z_goal‖ only sees the goal from nearby. A step-counting d needs far pairs at *graded* distances, so φ must undo the concentration. Two ways to use §11:
  (a) **frozen encoder:** train φ as a head on fixed latents. Changes only the cost; the world model and its SIGReg geometry are untouched. Clean comparison with the B3 runs.
  (b) **joint:** let the d-objective shape z itself. This pulls against SIGReg (graded distances vs. a concentrated shell), so the interesting question is whether a λ exists that serves both.
Start with (a).

**Imagined latents [open].** φ is trained on real latents; the planner applies it to predicted ẑ. If ẑ drifts off the manifold of real latents, d(ẑ, z_g) is extrapolation. This is the one place where the drift measured in H1 could matter for planning again.

## §12 Irreversible events: when the distance must be asymmetric [established theorem; design consequences measured]

*Why.* Picking up a key, opening a door, dropping off a ledge: some steps can't be undone. Then the number of steps from u to w and from w to u differ, and one of them may be infinite. §11 used a symmetric d; does it still work?

*Intuition.* The ropes of §11 become one-way: an observed transition s → s′ ties s′ to be at most one step *after* s, but says nothing about getting back. A symmetric d forces every rope to work both ways, so it invents return routes that don't exist.

**Theorem (§11 for directed graphs).** Let G be a directed transition graph. Among all d: V × V → [0, ∞] with (i) d(u, v) ≤ 1 for every edge u → v and (ii) the triangle inequality, the pointwise largest is the directed shortest-path count d_G (∞ where w is unreachable from u). *Proof:* word for word §11 — symmetry was never used: d_G is feasible, and along a directed shortest path of k steps, (ii) and (i) give d(u, w) ≤ k. ∎ A d with (ii) and d(u, u) = 0 but without symmetry is a **quasimetric**.

**A form that is always a quasimetric** (the metric-plus-asymmetric-residual shape of MRN, Liu et al. 2023):

  d(x, y) = ‖φ(x) − φ(y)‖₂ + max_i relu(ψ_i(x) − ψ_i(y)).

1. The first term is a metric (§11).
2. relu(a − c) ≤ relu(a − b) + relu(b − c) for real a, b, c (if a ≤ c the left side is 0; otherwise a − c = (a − b) + (b − c) ≤ relu(a − b) + relu(b − c)). So each relu(ψ_i(x) − ψ_i(y)) satisfies the triangle inequality; a maximum and a sum of such terms do too.
3. *It can represent any finite quasimetric exactly* (directed Fréchet embedding): take ψ_k(x) = d(x, a_k) for anchors a_k = every state. Then relu(d(x, y) − d(y, y)) = d(x, y) at the anchor a_k = y, and for any anchor d(x, a) − d(y, a) ≤ d(x, y) by the triangle inequality, so the maximum is exactly d(x, y). (Unreachable pairs: replace ∞ by a large constant; the argument still holds for reachable pairs.)

*Training.* As §11, but unreachable pairs would be pushed to infinity, so the pair term saturates: maximise E[c · tanh(d / c)] with c = 4× the largest reachable distance.

**Numerical check** (`scripts/checks/s12_quasimetric.py`; 15 × 15 grids, king moves; free tables φ, ψ ∈ ℝ³²):

| | true directed steps | learned symmetric ℓ2 | learned asymmetric |
|---|---|---|---|
| **key and door** (door opens once the key is taken): greedy descent, no key in the left room → right room | 100% | **100%** | **100%** |
| key and door: unreachable pairs placed beyond the largest reachable distance | — | 75% | **99.9%** |
| key and door: Spearman ρ on reachable pairs | 1 | 0.94 | **0.98** |
| **one-way gate** (passable left → right only), greedy descent right → left | 100% | **0%** | **100%** |
| one-way gate: Spearman ρ | 1 | 0.88 | **0.98** |

The asymmetric distance stays below (1 + ε) d_G on every reachable pair (ε = 0.15), as the theorem requires.

*What the check says — candidly.*
- **For key-and-door goal reaching, a symmetric distance is enough.** The only way from "no key" to "key" states is through the key, in both the directed and the undirected graph, so every route the planner asks about (towards a goal *with* the key) has the same length either way. The symmetric distance is wrong only for questions planning doesn't ask (getting the key back), where it misses that they're impossible.
- **Asymmetry matters when an irreversible step is a shortcut.** With a one-way gate, the symmetric distance believes the gate also works backwards, and greedy descent from the far side walks into it and stalls (0%). The asymmetric form goes the long way round (100%).
- So the environment that tests §12 needs a **one-way passage** (or a door that closes behind you), not only a key. Key and door still matter for memory (stage 5) and irreversibility of state.
