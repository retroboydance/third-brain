# LeHami: Symplectic Latent Dynamics Toward Long-Horizon Rollouts in World Models

Yalovetzky, Balestriero, LeCun (2026). arXiv:2610.15267 (v2, 23 Nov 2026). PDF: `lehami-paper.pdf` (this folder). Code: github.com/rominay/LeHami. Notes read 2026-11-24; paraphrased, numbers as reported.

## Idea

Replace the JEPA predictor with one leapfrog step of a learned, action-conditioned, separable Hamiltonian over a latent pair (q, p):

- q_t = Enc(x_t) (per-frame encoder); p_t = Savitzky–Golay derivative of q over the last 4 frames (no parameters, can't collapse).
- H_φ(q, p; u) = T_φ(S⁻¹p) + V_φ(q, u), S = diag(e^σ) learned. The action enters the *potential*, so the step stays exactly symplectic for any action sequence (u constant within a step).
- Leapfrog: p½ = p − (Δt/2)∇_q V(q, u); q' = q + Δt S⁻¹∇T(S⁻¹p½); p' = p½ − (Δt/2)∇_q V(q', u).
- Loss: K = 8 self-fed steps, MSE on q and λ_p·MSE on p, plus a regularizer (SIGReg) on the encoder's q and/or p (never on the rollout).

**Proposition 1:** the leapfrog step is an exactly symplectic diffeomorphism for every φ and step size, so |det J| = 1: no uniform contraction, no asymptotically stable fixed points, no merging of distinct states, at any horizon. Remarks: it bounds *shape*, not error (rollouts can still drift, shear and stretch); it says nothing about the thin data surface; a constant encoder with ∇V = 0 is still allowed.

**Why free predictors contract (their argument, ours too):** the MSE minimiser is the conditional mean E[z_{t+1} | z_t], which averages away what the input leaves undetermined, so it shrinks volume and merges states that differ only there; iterating drives the rollout onto an attracting set. A 0.99 per-step contraction is invisible in 8-step training (0.92) and large at 50 steps (0.6). SIGReg acts on the encoder, not the predictor.

**Remark 4 (directly ours):** for SIGReg's N(0, I) to be invariant under the flow, ‖(q, p)‖² must be conserved, {‖(q, p)‖², H} = 0: a functional constraint symplecticity does not give. Volume preservation and distribution preservation are different properties.

## Results (64 × 64 pixels; pendulums, mass-spring, two-body, cart pole)

- **Collapse on the data**, four ratios rollout/truth (distance between rollouts from different starts / tangent area / spread / effective rank; 1 = right, < 1 contracts) at K = 30–70: an MLP and LeWM's transformer, given the same encoder and state, contract on every environment and measure (e.g. mass-spring 0.73/0.17/0.70/0.37 for the MLP); LeHami ≈ 1 or above (drifts apart rather than together), e.g. 1.03/1.35/1.04/1.25 on the conservative pendulum.
- **Long horizons:** most accurate of the three same-state predictors in position on 4 of 5 environments, velocity on 3 of 5 (e.g. conservative pendulum θ MAE at K = 30: 0.46 vs 1.15 MLP vs 1.07 transformer; chance 1.2). At short horizons (K = 10) the free predictors are better on 2 of 5.
- Explicit Euler with the same T + V expands instead (distance 1.71) and is no better than chance by K = 30: the gain needs the symplectic step.
- Sub-frame integration (Δt/2, Δt/4) reproduces the same trajectory; 2Δt breaks it. Backward rollout with reversed actions recovers the past as well as forward predicts the future.
- **But:** LeWM with its own three-frame encoder is more accurate on 4 of 5; **planning (CEM, actuated pendulum) does not beat LeWM**. Fails on two-body at 0.05 s/frame (8 training steps cover 1–6% of an orbit). Cart pole (configuration-dependent mass) breaks p = q̇.
- Stated limitation: **dissipative systems contract phase-space volume**, which a volume-preserving step cannot follow (port-Hamiltonian extensions as future work).

## What this means for third-brain

1. **Same diagnosis as our H3.** Their "free predictors contract" is our motivation for P3: MSE predicts the conditional mean, which contracts and merges (our smeared imagined agent). Their four collapse ratios are a ready-made measurement for the grid P0-vs-P3 comparison: distance between rollouts, spread, effective rank, ratio to the truth, against the rollout step.
2. **Their Remark 4 is our P3's reason to exist.** Volume preservation (symplectic) ≠ preserving N(0, I). Preserving N(0, I) needs the flow to conserve ‖z‖², which a rotation does by construction (P3's Cayley rotation), and the variance-preserving innovation step ρz + √(1 − ρ²)ε keeps N(0, I) invariant exactly.
3. **Our maze is the case they flag as out of scope.** Our agent is first-order (the action sets the velocity) and wall contact is a projection: many positions pushed into a wall end on the same contact point. The true dynamics *merge states and contract volume* at walls, which Prop. 1 forbids. A strictly volume-preserving transition can't represent collisions exactly; a port-Hamiltonian (dissipative) term, or a P3-style rotation with innovation, can.
4. Their result pattern (structured wins at long horizons, free predictors at short ones; planning not better yet) matches ours so far (P0 better at short horizons in H1; P3+ ahead at H = 96, small).

## Link to Hamiltonian Monte Carlo (the owner's idea)

- HMC samples π(q) ∝ exp(−U(q)) with H = U(q) + ½‖p‖², leapfrog steps, and a Metropolis correction. **For a Gaussian target U = ½‖q‖² the exact Hamiltonian flow is a rotation in each (q_i, p_i) plane**, which conserves ‖(q, p)‖² and leaves N(0, I) invariant.
- **Generalised HMC (Horowitz 1991):** partial momentum refresh p ← ρp + √(1 − ρ²)ξ, ξ ~ N(0, I), also leaves N(0, I) invariant. That is exactly our variance-preserving update (theory-notes §4). So P3 (rotation + VP innovation) is structurally an N(0, I)-invariant, HMC-like Markov kernel; LeHami is volume-preserving but not N(0, I)-preserving (their Remark 4).
- For *planning*, HMC would sample action sequences from π(a) ∝ exp(−C(rollout(a))/T): gradients of the cost through the world model, momentum, temperature T, optional Metropolis step. It is the sampling cousin of H-JEPA's gradient planner and of CEM/MPPI. It needs a cost that is smooth along the rollout, which is the property we are currently fixing in the distance head.
