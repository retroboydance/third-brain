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

## §13 Masked patches: making the latent carry the maze [design; SIGReg facts established by check; main effect conjecture]

*Why.* In procedural mazes the whole-frame encoder keeps the agent and drops the walls (layout probe: wall bits at the majority baseline). Nothing in training needs the walls: next-step prediction needs them only at the moment of a collision, and SIGReg is satisfied by whatever varies, which turned out to be the agent's position. The world model then imagines routes through walls it cannot see, and the distance head has to guess the layout.

*Intuition.* Hide part of the frame and ask the model to predict *the representation of the hidden part* from the rest. To fill in a hidden corridor you have to know how walls continue and how mazes are built. This is I-JEPA / V-JEPA's task, done here with SIGReg as in LeJEPA, so there is no EMA teacher.

**1. The targets must be local.** Let f map a frame x to one vector, and let g predict f(x) from a masked frame. If f has dropped the walls, f(x) contains no walls, and predicting it needs no walls either: the task puts no pressure on f to keep them. So the encoder outputs a grid, z_p = f_p(x) ∈ ℝ^D for each patch p (P = 64 patches of 8 × 8 pixels, D = 32), and the predictor predicts the hidden patches' latents:

  L_pred = (1/|H|) Σ_{p ∈ H} ‖g_p(f(x ⊙ v), v) − f_p(x)‖² / D,

where v marks the visible patches, H the hidden ones, and f(x ⊙ v) is the encoder run on visible patches only: hidden pixels are zeroed, and no token may attend to them, so nothing about a hidden patch reaches the context (tested). The predictor receives the hidden *positions* as a learned mask token plus position embedding. Those are the "mask indices as latent variables".

**2. What stops collapse, and what it asks for.** Prediction alone is minimised by constant latents, so SIGReg applies to the target grid. There are two ways to do it:

- *pooled:* SIGReg over all N·P patch latents;
- *per position:* SIGReg across the N frames at each position p, averaged over p.

The worry was that a **content-free** grid, z_{n,p} = e_p (one learned vector per position, the same in every frame), could satisfy pooled SIGReg through the position vectors alone. The check (`scripts/checks/s13_patch_sigreg.py`; N = 128 frames, P = 64, D = 32) says it can't:

| content-free grid | SIGReg | ÷ collapse |
|---|---|---|
| per position (any e_p): a collapsed batch at each position, N ∫ (1 − φ)² w | 51.5 (exact) | 1 |
| pooled, the 64 vectors e_p *optimised* to look Gaussian | 40.6 | 0.79 |
| a truly Gaussian batch, for scale | 1.05 | 0.02 |

Why: pooled, the batch is 64 distinct points, each repeated N times. Its characteristic function is that of a 64-point distribution, which differs from φ by a fixed amount, and the Epps–Pulley statistic multiplies that gap by the batch size N·P. So the penalty grows with N, just as collapse does. **Position cannot stand in for content under either mode.**

The real loophole is a *continuous* factor copied into every patch. Self-attention lets every patch latent carry, for example, the agent's (x, y). The check also measures SIGReg for k independent Gaussian factors embedded linearly in D = 32, at the best scale:

| k factors | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| SIGReg | 20.8 | 13.3 | 7.0 | 4.1 | 1.9 | 0.8 |

So SIGReg asks for **about D independent factors of variation**. Two factors (the agent's position) remove three quarters of the collapse penalty but stay 13× above Gaussian. One binary bit per patch removes 42%. A 5 × 5 maze has 40 wall bits per layout, a much richer source than the agent's two numbers, and projections of many bits look Gaussian by the central limit theorem. The design bets that the encoder uses them. The probe tests that bet; nothing here proves it.

*A second risk, in the other direction.* The agent's position inside a hidden patch can't be predicted from the visible patches. Prediction loss therefore pushes the encoder to drop the agent from patch latents, which is the opposite failure to the whole-frame encoder. Two things work against this: the agent is usually visible, and global attention lets visible patches carry it. The agent probe watches for it, and step 2 (dynamics) adds pressure to keep it.

**3. Temperature: a predictor that knows where it is unsure.** An MSE predictor outputs the conditional *mean*. Faced with "wall or no wall?", it predicts the average of the two, which is neither. That is temperature 0. The masked predictor also outputs s = log σ², trained on the *stopped* squared error r = sg((μ − z)²):

  L_σ = mean_p ½ (s + r e^{−s}).

*Minimiser, step by step:* ∂L_σ/∂s = ½ (1 − r e^{−s}) = 0 ⇒ e^s = r ⇒ σ² = r. So σ² learns the expected squared error at that patch (tested). Because r is stopped, σ cannot move μ or the encoder. A likelihood loss on targets the encoder controls would otherwise reward making targets easy to predict, which is a route to collapse.

*Temperature, step by step:* an LLM samples from p^{1/T}, renormalised. For a Gaussian, p(z)^{1/T} ∝ exp(−(z − μ)² / (2σ²))^{1/T} = exp(−(z − μ)² / (2Tσ²)), which is N(μ, Tσ²). So

  ẑ = μ + √T σ ε, ε ~ N(0, I):

- T = 0 is the mean;
- T = 1 samples the model's own uncertainty;
- T > 1 exaggerates it.

This is an analogy at the level of the formula only. σ is a diagonal Gaussian, so it can express *how* unsure the model is but not *which* alternatives it is choosing between. A two-way choice like wall or no wall still needs a latent variable or a mixture.

**4. The masking dial.** `--mask-ratio lo hi` hides exactly round(r · P) patches, with r ~ U[lo, hi] per frame (default 0.25–0.6). `--mask-scale` sets how blob-like the hidden region is: white noise on the 8 × 8 grid is smoothed by a Gaussian of that width (in patches) and the top-r patches are hidden. Scale 0 gives independent patches, like MAE; 1–2 gives blocks, like I-JEPA. Low ratios teach local continuity; high ratios teach maze structure.

**What step 1 tests** (`scripts/masked_patches.py`, held-out mazes; ground truth for probes only):
1. *Inpainting:* walls read (with a probe fitted on true latents) from the *predicted* latents of hidden patches must beat copying the nearest visible patch's label. That baseline captures local continuity and nothing more.
2. *Kept content:* walls and agent stay decodable from patch latents. Random-init latents already decode both, because raw pixels do, so the question is whether training keeps them.
3. *σ:* calibrated (mean σ² ≈ mean squared error), larger on wall patches, and rank-correlated with the error.

**Result of the first step-1 runs (2026-11-23), and a correction.** Both runs (global attention; SIGReg per position / pooled; 20k steps) **dropped the walls again**:

| held-out mazes | random init | per position | pooled |
|---|---|---|---|
| a patch's pixels, linearly decoded from its own latent (R²) | 0.96 | 0.15 | 0.06 |
| its wall label (AUC, one probe per position) | 1.00 | 0.55 | 0.62 |
| the 40 layout bits from all 64 latents (majority 0.63) | 1.00 | 0.66 | 0.64 |
| share of latent variance when only the agent moves (maze fixed) | — | 79% | 77% |
| latents far from the agent move as much as near it | — | yes (0.67 vs 0.62) | yes |
| latent vs agent position, nearest neighbour 0.8 px away (R²) | — | 0.42 | 0.60 |

What the latents hold: a *jagged, global function of the agent's exact position*. Every patch, however far from the agent, changes when the agent moves by a pixel, and in no simple way. Check 4 above only covered *linear* embeddings, and they need about D factors. **Check 5 shows a nonlinear one doesn't:** one scalar x ~ U(0, 1), scrambled by random cosines z_d = √2 cos(ω_d x + b_d) with ω_d ~ N(0, 100²), gives SIGReg 2.4, about what the trained encoders reached (2.5). A single continuous variable, scrambled, passes SIGReg's 1-D projection tests. So "SIGReg asks for ~D factors" is true only for smooth embeddings; status **established by check** for both halves.

This is plausibly the same failure as the whole-frame encoder's (the agent supplies the spread, the walls are dropped), now in a form the linear probes don't show. The global attention is what lets every patch carry it, and the predictor can copy it from the visible patches.

**Next test: a local encoder** (`--encoder-radius 0`): each latent is a function of its own 8 × 8 pixels only, so the agent can enter only the one patch it is in. Per position, the spread then has to come from that patch's walls. Those are a handful of discrete configurations, so SIGReg can't be fully satisfied, and its pressure goes into keeping them apart. The prediction (global predictor) still has to infer hidden walls from visible ones. Smoothness is the other option, if locality alone fails: views with the agent jittered by a pixel must map to nearby latents, which kills any scrambling.

**Local encoder (`--encoder-radius 0`, 2026-11-23): walls kept, but the predictor learns only the position prior.**

| held-out mazes | global | local (radius 0) |
|---|---|---|
| walls read from the *true* latents (1-NN, same position, training-maze bank) | 0.78 (wall patches 0.53) | **0.99 (wall patches 0.98)** |
| σ² on wall vs empty hidden patches | lower at walls | **higher at walls (0.47 vs 0.35)** |
| hidden walls from *predicted* latents (probe trained on predictions, AUC) | — | 0.88 at 25 / 50 / 75% hidden |
| … position prior alone (how often position p has a wall) | — | 0.89 / 0.88 / 0.88 |
| … visible neighbours' walls | — | 0.58 / 0.57 / 0.54 |

1. **Locality fixed the "keep" problem.** Each latent now distinguishes its patch's wall configurations almost perfectly, as §13's argument predicted: with no global variable to scramble, per-position SIGReg can only get its spread from the patch's content. (A linear probe shared across positions still reads 0.76: SIGReg scatters the few configurations per position, so they are separable but not by one hyperplane for all positions. Use nonlinear or per-position readouts on these latents.)
2. **The predictor uses the visible maze not at all.** Its predictions carry exactly the position prior, independent of how much is hidden. Two likely reasons, both measured only indirectly: (a) in spanning-tree mazes a hidden segment is nearly independent of the visible ones (the visible-neighbour score is weak, AUC ≈ 0.57), so there is little to learn beyond the prior and the continuation of half-visible segments; (b) MSE onto scattered atoms is a poor classifier: when unsure, it predicts their mean, which sits near the commonest atom.
3. **For the world model, (1) is what matters.** In a fully observed maze the walls are in the current frame; the dynamics need to *read* them from the latents, not imagine them. Inpainting maze structure becomes relevant only with partial observability (the egocentric idea, H2).

**Step 2 (2026-11-24): a world model on the local grid respects held-out walls.** `experiments/2026-11-23-grid-wm-local0-per_position-K4-s0-2`; 20k steps; 64 held-out episodes, imagination open loop from frame 0 with the true actions, decoded by nearest training-maze patch:

| | imagined | wall-blind replay | real |
|---|---|---|---|
| steps crossing a wall | 0.15% | 1.03% | 0 |
| episodes with any crossing (32 steps) | 3% (2/64) | 14% (9/64) | 0 |

Agent position error at k = 1 / 8 / 16 / 32: 0.017 / 0.031 / 0.056 / 0.090 (decoder floor 0.014; "nothing moves" 0.029 / 0.119 / 0.168 / 0.220). Walls survive 32 imagined steps (0.955 right vs 0.967 decoding real latents). The first model in the project whose imagination respects walls in mazes it has not seen. Indicative, not conclusive: 64 episodes, one seed, few wall contacts.

## §14 Grid-P3: a variance-preserving, selectively forgetting transition on the patch grid [design; contraction of P0 measured; P3's effect conjecture]

*Why.* The grid world model (§13 step 2) respects walls, but its transition is free: μ = z + Δ, trained by MSE. The MSE optimum is the conditional mean, and averaging shrinks. By the law of total variance, for the next latent z′ given the current one,

  E‖E[z′ | z]‖² = E‖z′‖² − E tr Var(z′ | z),

so the predicted latent is smaller than a real one by exactly the uncertainty it averages over (LeHami, Yalovetzky et al. 2026, makes the same argument for volume). **Measured on grid-P0** (held-out mazes, motion part m_k = z_k − z_0, imagined ÷ real): distance between rollouts 0.64 / 0.83 / 0.89 / 0.89 / 0.97 at k = 1 / 4 / 8 / 16 / 32; spread 0.39 / 0.67 / 0.76 / 0.77 / 0.92; size of the motion 0.67 / 0.83 / 0.90 / 0.89 / 1.01. The imagined agent moves about two thirds as far as the real one in the first step, and 10–20% too little out to 16 steps. That is the "smeared agent".

*Design.* Per patch p:

  z′_p = √(1 − β_p) z_p + √β_p ε̂_p,  ε̂_p = √D · g_p / ‖g_p‖,  β_p = sigmoid(·) ∈ (0, 1),

with g_p and β_p from the same transformer as P0 (whole grid + action). β_p is selective forgetting: near 0 for a wall patch that doesn't change, large where the agent arrives or leaves. The innovation always has the typical length of a N(0, I_D) sample.

*Norm bookkeeping, step by step.* ‖z′‖² = (1 − β)‖z‖² + β‖ε̂‖² + 2√(β(1 − β))⟨z, ε̂⟩ = (1 − β)‖z‖² + βD + 2√(β(1 − β))⟨z, ε̂⟩. If ‖z‖² = D and ε̂ ⊥ z, then ‖z′‖² = D exactly. With z ~ N(0, I) and ε̂ independent of z with a uniform direction, this is §4's variance-preserving update, which keeps N(0, I) exactly. P0 has no such constraint: it can output a short vector (an average) whenever it is unsure. Grid-P3 can still blend directions (β ≈ ½ mixes the old and new latents), but it cannot shrink them.

*Not guaranteed.* ε̂ depends on the grid, and β depends on the state, so per-step invariance is not exact (§5: state-dependent β gives variance 1 − Cov(β, ‖z‖²/D)). This is a structural bias towards keeping the distribution, measured rather than proved. It is the grid form of P3: VP mixing, selective β, with no rotation, since the motion is carried by replacing patches, not by turning one vector. The VP step is also the partial momentum refresh of generalised HMC (Horowitz 1991), and it is the N(0, I)-invariance that LeHami's Remark 4 notes symplectic steps lack.

*What would falsify it.* Grid-P3's collapse ratios no closer to 1 than P0's, or worse position error, wall crossings or planning, across seeds.

**Step 3 (planning, 2026-11-24).** Held-out mazes, H = 16, replanning every 4 steps, same 128 episodes as all earlier procedural runs. Grid world model + distance head: 0.26 with heads trained on 33-frame clips (whole-maze ρ 0.16–0.18: local distances only); **0.41** with an MLP head trained on 256-step episodes for 20k steps (whole-maze ρ 0.81). Goals 16–32 steps away: 0.00 → 0.16 (oracle 0.44). Oracle (true dynamics, straight-line cost) 0.66. `experiments/2026-11-24-grid-planning-9`.

**Grid-P3 vs grid-P0, planning across horizons (2026-11-25, seed 0, each model with its own MLP head).** Same 128 held-out episodes, replanning every 4 steps:

| | H = 16 | H = 32 | H = 64 |
|---|---|---|---|
| grid-P0 | 0.406 | 0.430 | 0.422 |
| grid-P3 | 0.477 | 0.461 | 0.414 |
| oracle (true dynamics, straight line) | 0.66 | 0.73 | 0.82 |

At H = 64, paired per-episode outcomes: both reached 41, only P0 13, only P3 12, neither 62; exact McNemar p = 1.0. H 16 / 32 are unpaired (difference +0.07 / +0.03, ≈ 1.1 / 0.5 SE).

*Reading.* (1) P3's lead **shrinks** with horizon, the opposite of what this section's argument predicts: if keeping the motion at full size mattered, it should matter most for long rollouts. (2) Neither learned planner uses a longer look-ahead (flat at ≈ 0.42), while the oracle climbs: long-rollout imagination and/or the cost on imagined grids is the limit, not the search. (3) With the imagination results (contraction at k = 16 0.91 vs 0.89, first-step averaging unchanged), this is evidence *against* the falsification criterion above for planning: on one seed, the VP transition does not improve long-horizon planning. The project's planning gains so far come from representation (local encoder, per-position SIGReg) and the cost (long-range head). Status unchanged until seeds: **conjecture, currently unsupported**. Same shape as the whole-frame serpentine mazes (ahead at H 16–32, behind at 64).


## §15 Hierarchy: where the variance-preserving transition belongs, and how levels should mix [design; draft 2026-11-25; mixing rule: analogy with check]

*Why.* Every flat learned planner in the project stays near 0.42 from H = 16 to 64 while the oracle climbs (§14). The literature's consistent fix for long-horizon latent planning is a two-level hierarchy: HWM (PLDM, held-out 10×10 mazes, routes 13–16 steps: 44% → 83%), ID-WM (state-based; single-level WM collapses from 0.97 to 0.15 on PushT as the horizon grows, the hierarchy stays near 0.95), H-JEPA. Notes: `docs/papers/zhang2026-hwm.md`, `zhou2026-id-wm.md`, `zhang2026-h-jepa.md`, `caselli2026-hi-lewm.md`.

*Fit with our evidence (conjecture).* Grid-P3's edge over P0 appears only at short horizons (0.48 vs 0.41 at H = 16, unpaired; gone by H = 64), and the step-distance head is accurate locally (ρ 0.87) but weaker across a whole maze (0.81, greedy below straight line). A hierarchy with a short low level (H ≤ 16) uses both where they are strongest: low level = grid-P3 + local head; no imagined rollout ever needs to be long.

*The hard part is the top level.* It must propose reachable, in-distribution subgoals: naive hierarchy on LeWM *hurts* because high-level CEM exploits the top model (Hi-LeWM: "planner-induced support mismatch"; oracle subgoals fix it). Published guards: search unit-Gaussian diffusion noise with a norm penalty (ID-WM), or stay near a bank of real macro-actions (Hi-LeWM). Ours to test: a top-level transition that keeps N(0, I) and **samples one future** (an averaged subgoal is a blend of reachable states, itself unreachable: failure mode F2 at the top level). ID-WM's Δ ablation suggests subgoals about 25 steps apart, about 5 per plan.

*How levels should mix (analogy, from cmHC, He et al. 2026).* cmHC balances under- and over-mixing of residual streams under a doubly stochastic (convex) constraint. For N(0, I) latents with no refresh, convex mixing is itself the averaging failure: `scripts/checks/s15_stream_mixing.py` (4 streams, near-identity doubly stochastic mixing: variance 0.74 / 0.31 / 0.25, |cos| 0.14 / 0.75 / 1.00 after 4 / 24 / 96 steps; orthogonal mixing: variance 1.00, |cos| 0.10 throughout). The Gaussian-preserving counterpart is orthogonal mixing (entrywise squares orthostochastic, so squared weights still sum to 1); the VP step is its n = 2 case. Design rule: exchange information between levels by rotations with a minimum mixing angle (no under-mixing), applied only when a new subgoal arrives (no churn), never by convex blending.

*Before building.* Wait for the factorial diagnostics (`grid_planning.py --modes true_head probe_steps`) and the paired H = 16 reruns: they decide whether the top level (imagination-limited) or a long-range cost (cost-limited) comes first.

*Implementation (2026-11-25, first version).* `models/hierarchy.py` (TopLevel: MacroEncoder over a Δ-step action chunk → code c ∈ ℝ^8, plus a GridDynamics or GridVPDynamics transition on the same patch-grid latents, conditioned on c), `scripts/hier_train.py` (frozen grid encoder; K_hi = 3 open-loop jumps; SIGReg on the codes), `planning/hierarchical.py` (two-level MPC, all in JAX), `scripts/hier_planning.py` (same 128 episodes as the flat runs; paired McNemar against a flat run; subgoal quality via the patch probe). Choices and reasons:
- **Δ = 8.** In mazes the random policy diffuses: over Δ = 8 / 16 / 32 steps the median displacement is 2.1 / 3.2 / 4.6 steps, and the share of chunks moving at least Δ/2 is 16% / 5% / 0%. Only at Δ ≈ 8 does the data contain enough travelling chunks for the top level to learn travel. A more persistent OU (ρ 0.97, σ 1.0) raises it to 36% at Δ = 8, so it is the default for top-level data (the data policy is a collection choice, not supervision).
- **Action-conditioned codes with SIGReg** (HWM's macro-actions + ID-WM's Gaussian search space): conditioning on the chunk removes most of the multimodality an action-free jump would average over; N(0, I) codes let the planner search a unit Gaussian with ID-WM's norm penalty (τ = 2), the guard against exploitation that Hi-LeWM found necessary.
- **Low-level cost**: step distance to the subgoal + 0.1 × to the goal (product-of-experts form; the MPCC split along / across the top-level path waits until latent paths are known to be straight). Top level bypassed when the head puts the goal within 12 steps.
- Not yet: rotation-based mixing between levels (the levels exchange only a subgoal latent so far), sampling one future at the top (codes are deterministic given the plan), H-JEPA-style end-to-end training.

*Results so far (2026-11-26, same 128 episodes, flat P0 0.406).* Top level (free, Δ = 8): one jump as accurate as 8 low-level steps, half the latent error at 32 steps (0.209 vs 0.434); the vp top level is worse at every horizon. Planning: v1 0.422 (p = 0.75 paired); low level H = 8 + top 6 jumps 0.430 with or without confidence weighting (6 vs 3 episodes, p = 0.51). Most episodes (75 / 128) have goals within 16 steps, where the top level is bypassed and the limit is local imagination; the hierarchy's possible gain on this set is about 0.05. Two findings: (1) **planning in code space leaves the codes' support**: decoded subgoals in walls 36–39% in planning, 4–17% for top-level predictions from codes of real action chunks, 29–46% from random N(0, I) codes (probe floor 8%): marginal SIGReg makes each direction Gaussian, but real codes occupy only part of N(0, I) (Hi-LeWM's support mismatch). Fix: the top level searches action chunks (encoded), now the default (`hi_space = "actions"`; 8-episode CPU check: in-wall 20% vs 31%). (2) In code space the top level's σ pointed the wrong way (confident subgoals in walls twice as often as doubtful ones): overconfidence off the data, so σ is only usable once the search stays on it. Stress set for the hierarchy's own regime: `--goal-steps 32 48 --episode-len 150` (flat planner previously 0 / 6 there).

## §16 Propagation head: computing the route length instead of embedding it [design; Floyd–Warshall exactness and triangle inequality established by test; effect on long routes open]

**Intuition.** The trained heads map a frame to a vector and read distance as ℓ2 between vectors. The route length through a maze is an *iterated* quantity: the distance of a cell is the step cost to its best neighbour plus that neighbour's distance. A fixed-depth network has to approximate that iteration in one pass. The measured heads saturate at about 20 steps (within-episode pairs) and about 28 steps (stitched pairs, experiments/2026-11-26-grid-planning-3). So run the iteration explicitly, on the 8×8 patch grid, with learned step costs.

**Equations** (src/third_brain/models/propagation.py). From each patch latent, a shared MLP gives a locator logit l_p and features f_p. Then:

- step costs: c(p→q) = softplus(MLP[f_p, f_q, direction]) for the 4 neighbours;
- maze metric: M = all-pairs shortest paths of c, computed by Floyd–Warshall in P = 64 rounds (a P×P quasimetric);
- d(a→b) = Σ_p Σ_q π_a(p) M(p,q) π_b(q), where π = softmax(l) is "where the agent is".

**The property the objective needs, and how v1 broke it.** The "≤ 1 per observed step, push pairs apart" objective (§11) bounds long distances only if d obeys the triangle inequality. Then a walk of n observed steps forces d ≤ n, and the maximisation fills that bound with the shortest route.

The first version (v1, commit bc4d81f) worked differently:
- it propagated a field from the goal frame, starting from soft start values and running Bellman–Ford;
- it read the field at the agent's attention, plus a ±1.5 offset.

That is not a quasimetric. On the GPU it was exploited within 500 steps: every edge went to −1.5 and every random pair to about 160.

**Why v2 can't be exploited the same way.** For a fixed M, d is a quasimetric by construction:
1. M(p,r) ≤ M(p,q) + M(q,r) for every q.
2. Average over p ~ π_a, q ~ π_b and r ~ π_c, drawn independently.
3. The result is d(a,c) ≤ d(a,b) + d(b,c).

The test `test_triangle_inequality_with_a_shared_metric` checks this. d(a,a) > 0 when π is soft, which only pushes the locator to be sharp.

This needs M to belong to the maze, not to the frame:
- In training, the costs of all real frames of a maze are averaged into one M per maze.
- A consistency loss pulls each frame's costs towards that mean. Walls don't move within an episode, so this is self-supervised.
- In planning, M comes from the goal frame's costs, once per goal.

**Locator hint, and why it's needed.** With a uniform locator, d = mean(M) for every pair. The first-order gradient is then identical for edges and pairs: a saddle. The CPU smoke run sat at d = 1.0 for every distance.

The hint: walls are static within a maze, so the patches whose latent differs most from the maze's mean frame are where the agent is. That is a cross-entropy from softmax(deviation / (0.1·max deviation)) to π, computed from latents only, with no ground truth.

This is an inductive bias, and I'll state it plainly: "the agent is what moves against a static background". It's generic for one controlled object in a static scene, but it would fail with moving distractors.

**Result so far.** CPU smoke run: 500 steps, 8 training mazes, 32 walks, held-out check.

| true steps | 0–4 | 4–8 | 8–12 | 12–16 | 16–20 | 20–24 | 24–28 | 28–32 | 32–40 | 40–48 |
|---|---|---|---|---|---|---|---|---|---|---|
| head d | 1.1 | 3.0 | 5.3 | 7.1 | 9.0 | 10.3 | 12.4 | 11.8 | 10.7 | 8.3 |

Spearman ρ: 0.88 within 0–16 steps (the stitched MLP head reached 0.90 after 20k GPU steps) and 0.42 beyond 16. The full GPU run decides whether the curve keeps climbing past 28.

**Checks.** tests/models/test_propagation.py:
- Floyd–Warshall with unit costs and a wall reproduces BFS exactly (a 20-step detour);
- the triangle inequality holds with soft locators;
- broadcasting: the metric is computed once for a fixed goal;
- shapes, determinism and finite gradients.

**GPU result** (experiments/2026-11-26-grid-planning-6). This is v2: 20k steps, stitched, k = 16. The checks were re-run with the fixed code (b672df8). The run's own head_rho / whole-maze lines predate that fix and are invalid.

| true steps | 0–4 | 4–8 | 8–12 | 12–16 | 16–20 | 20–24 | 24–28 | 28–32 | 32–40 | 40–48 |
|---|---|---|---|---|---|---|---|---|---|---|
| stitched MLP | 1.4 | 4.0 | 7.1 | 9.4 | 11.7 | 13.2 | 16.6 | 16.1 | 16.2 | 10.2 |
| prop v2 | 1.0 | 3.0 | 5.8 | 7.7 | 10.0 | 12.1 | 14.5 | 16.7 | 13.6 | 8.9 |

| | stitched MLP | prop v2 |
|---|---|---|
| ρ, 0–16 steps | 0.90 | 0.94 |
| ρ, 16+ steps | 0.46 | 0.64 |
| whole-maze ρ | 0.82 | 0.93 |
| greedy descent | 0.24 | 0.17 |

Greedy descent fails more often because the head is blind inside a patch (see the boundary-bias discussion).

**Why it still falls beyond 32 steps: walls are priced, not blocked.**
- *Whole-maze lattice, held-out mazes* (scripts/diag/prop_far.py): on pairs 32+ steps apart, d tracks the straight-line distance (ρ 0.93) and not the route length (ρ −0.02). Building M from the maze-mean costs instead of the goal frame's only helps a little (overall ρ 0.91 vs 0.86).
- *Not structural* (scripts/diag/patch_graph_bound.py): the best possible patch-level map — the training optimum with sharp locators, i.e. hop counts on the 8×8 block graph of one-step moves — still follows long routes. Its ρ on 32+ step routes is 0.86, and mean hops keep rising to 17.4 at 40–48 steps. With 4 px blocks (256 nodes) that ρ rises to 0.97.
- *Mechanism.* A wall hop is never observed, so it has no "≤ 1" constraint. Its cost is pushed up only while some *sampled pair's* shortest route crosses it. Once it equals the detour those pairs need, the hard min switches to the detour and the gradient stops. So the cost MLP learns "wall ≈ as costly as the detours seen in training". Long routes are rare in training mazes: 279 cell pairs at 32+ steps in 6 training mazes, against 1,676 in 6 held-out mazes. So held-out long detours are shortcut.
- *Fix (`--prop-all`).* Also maximise mean(M) over all patch pairs of each maze's metric. That is the same QRL objective applied to the map itself: observed crossings stay ≤ 1, while unobserved hops rise until *no* route in the maze uses them. CPU smoke run: stable. Needs the GPU run to judge.

**Check: does the locator leak across walls?** This was an external suggestion: blurry π spills across walls, the "≤ 1" penalty then caps wall costs low, and the suggested fix was a stop-grad locator with multi-step edges. scripts/diag/prop_walls.py tests it on the grid-planning-6 head, 6 held-out mazes, with ground truth used for evaluation only:
- *Locator:* median mass on the agent's true patch is 0.63, and exp(entropy) is 1.96 patches (the agent often straddles a boundary).
- *Leak:* mass on wall-blocked neighbour patches has median 0.000 and p90 0.009; 1% of frames exceed 0.05. **There is no leak**, so the edge penalty cannot be what caps the wall costs.
- *Hop costs:* open hops have median cost 1.40 (p90 2.57). Wall-blocked hops have median 3.99 (p90 7.13, max 12.5).
- *So:* walls are priced at about 3 open hops, cheaper than any long detour. That fits the "priced up to the detours the sampled pairs need" mechanism above, and is what `--prop-all` targets. Note: image row 0 is the top (y up), so patch = (7 − ⌊8y⌋)·8 + ⌊8x⌋.

**`--prop-all` result** (experiments/2026-11-26-grid-planning-8, 20k steps):

| true steps | 0–4 | 4–8 | 8–12 | 12–16 | 16–20 | 20–24 | 24–28 | 28–32 | 32–40 | 40–48 |
|---|---|---|---|---|---|---|---|---|---|---|
| head d | 0.7 | 2.9 | 5.9 | 7.4 | 9.5 | 11.6 | 13.8 | 16.2 | 14.0 | 10.1 |

- ρ: 0.87 within 0–16 steps and 0.65 at 16+. Whole-maze ρ 0.93, greedy descent 0.20.
- Wall-blocked hops: median cost 5.2 (was 4.0), p90 10.4. Open hops: median 1.44.
- Far pairs still follow the straight line (ρ 0.90 with straight-line distance, −0.06 with route length).
- **Small gain; walls still priced, not blocked.**

At the end of training μ = 1342 and consist = 0.64 (raw costs).

**Which edges break "≤ 1"?** (scripts/diag/prop_edges.py, training mazes)

| edge type | share > 1 | max | head treats as a wall crossing |
|---|---|---|---|
| real one-step | 4.1% | 2.0 | 0 |
| imagined one-step | 4.8% | 2.45 | 0 |
| imagined ≈ real | 5.4% | 3.99 | 0.1% |

The violations are mostly sub-patch blur, which no patch-level map can remove, so μ keeps climbing. At that μ, the rare imagined ≈ real wall crossings, and the raw-cost consistency term (which grows with the cost's size), plausibly hold wall costs down.

Next test: `--prop-consist-log --no-imag-real-edges` together with `--prop-all`.
