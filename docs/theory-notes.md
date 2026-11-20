# Theory notes

Status tags: **[established]** known result, **[conjecture]** plausible and testable, **[analogy]** suggestive only, **[open]** unknown.
Each section should have a check in `scripts/checks/`.

---

## §1 Concentration on a shell [established]

If z ~ N(0, I_D), then ‖z‖² ~ χ²_D, with mean D and variance 2D. So ‖z‖/√D → 1, with spread ≈ 1/√(2D).

**Intuition:** in high dimensions almost all Gaussian samples lie in a thin shell of radius √D. The *direction* carries nearly all the information.
**Check:** sample, plot a histogram of ‖z‖/√D for D = 2, 16, 64, 256.

## §2 Rotation invariance [established]

For any orthogonal R, Rz ~ N(0, I) when z ~ N(0, I), because the covariance is R I Rᵀ = I. (Maxwell's characterisation: the isotropic Gaussian is the only distribution with independent coordinates that's rotation-invariant.)

**Consequence:** rotations are the symmetry group of SIGReg's target distribution.
**Check:** rotate samples; SIGReg statistic unchanged.

## §3 Rotations from the Lie algebra [established]

If S is any D×D matrix, A = S − Sᵀ is skew-symmetric and R = exp(A) is a rotation (orthogonal with det = +1). A smooth flow dz/dt = A z traces paths on the sphere.

**Code:** `jax.scipy.linalg.expm(S - S.T)`.
**Check:** ‖RᵀR − I‖ ≈ 0, det R ≈ 1; norms preserved along the flow.

## §4 Variance-preserving update [established]

If b ~ N(0, I) and ε ~ N(0, I) are independent and R is orthogonal, then

  b' = √(1−β) R b + √β ε ~ N(0, I),

because a sum of independent Gaussians is Gaussian and Cov(b') = (1−β) R Rᵀ + β I = I.

- This is the **preconditioned Crank–Nicolson (pCN)** proposal from MCMC, with a rotation added, and the same form as the **DDPM forward process**.
- **Continuous-time limit** (β = dt): dz = −½ z dt + dW, an Ornstein–Uhlenbeck process with stationary distribution N(0, I). A rotation term A z can be added to the drift without changing that.

**Check:** iterate 1000 steps from N(0, I) and confirm the mean, covariance and SIGReg statistic stay put.

## §5 When state-dependent transitions preserve N(0, I) [open, with partial results]

The deterministic part T(b) = R(·) b preserves N(0, I) iff T *pushes N(0, I) forward to itself*.

- **R depends only on the action a, and a is independent of b:** preserved [established].
- **R depends on b only through ‖b‖:** preserved [established]. Each sphere is mapped to itself by a fixed rotation, so the uniform distribution on each sphere and the radius distribution are both unchanged.
- **General R(b):** not guaranteed [open]. Characterising useful subfamilies is part of the research question.
- **P3 injects W z instead of ε:** exact only if z is independent of b. In a trajectory they are correlated [open: measure the drift empirically].
- **State-dependent β:** breaks per-step invariance. The question is whether the *dataset-level* distribution can stay N(0, I) [open].

## §6 Forgetting rate: the data processing inequality [established]

Along a Markov chain b₀ → b₁ → … → b_t, I(b₀; b_t) can only stay the same or decrease. Invertible deterministic steps keep it constant (no forgetting); noise or non-invertibility make it decrease.

For the §4 update with fixed R and fixed β, b_t = (1−β)^{t/2} R^t b₀ + (independent Gaussian noise with variance 1 − (1−β)^t). Each coordinate has squared correlation ρ² = (1−β)^t with b₀, so

  **I(b₀; b_t) = −(D/2) · log(1 − (1−β)^t)**   (nats).

**Intuition:** fixed β gives one memory half-life for *everything*: the cue and the nuisance fade at the same rate. That's why selectivity (H2) is needed.
**Check:** estimate I(b₀; b_t) from samples (Gaussian closed form from the empirical correlation) and compare with the formula.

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
