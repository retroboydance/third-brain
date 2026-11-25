# ID-WM: Hierarchical World Models with Implicit Dynamics

Zhou, Wu, Cui, Ballas, Assran, Pinto, LeCun (NYU Courant, Meta-FAIR, AMI Labs), 2026. arXiv:2610.42146v1 (30 Oct 2026). PDF: `zhou2026-id-wm.pdf` (this folder). Notes read 2026-11-25; paraphrased, numbers as reported.

## Idea

Split *where can I get to* (reachability) from *how do I get there* (control):

- **High level:** a conditional diffusion model (DDPM) of the state Δ steps ahead, f_hi(s_{t+Δ} | s_t). At planning time a noise vector z ~ N(0, I) is mapped deterministically (DDIM) to a subgoal, so **the noise is the high-level "action"**: the planner searches a unit-Gaussian space, and every sample maps to a plausible reachable state. No macro-action encoder, no skills.
- **Low level:** a deterministic transformer world model (DINO-WM style, k past states and actions), used as an inverse-dynamics solver: CEM plans primitive actions to reach the current subgoal.
- **Planning:** CEM over the noise sequence z_0..z_{H_hi−1} with cost ‖ŝ_{H_hi} − s_g‖₂ + α L_reg(Z), L_reg = E_i[max(0, |z_i| − τ)^p], τ = 2, p = 1, α ∈ {0, 2}: keeps the noise inside the Gaussian's high-density region, so the planner can't pick adversarial noise that produces out-of-distribution transitions. Then low-level CEM to each subgoal in turn; replan the high level after the sequence (≤ 15 replans).
- **Settings:** Δ = 5 (25 env steps with frameskip 5), H_hi = 5 subgoals, H_lo = 5; CEM 300 samples, 30 elites, 30 iterations; episodes up to 2000 env steps.
- **No SIGReg**; the only regulariser is the noise penalty above.

## Setting: important for comparing with us

- **Main results are state-based** (low-dimensional ground-truth state, DINO-WM's encoder removed). Pixels only in one PushT table (64×64 → Stable Diffusion VAE latents).
- **Mazes: one fixed layout per size** (U 3×3, Medium 6×6, Large 7×10, Giant 13×13; D4RL), 2,000 random trajectories of length 100 *in that layout*. Goals are new, mazes are not. Our procedural mazes are held out and observed from pixels: their Fig. 7a numbers are not comparable to ours.

## Results (success rate, 3 seeds)

| | HIQL | GCBC | H-Diffuser | single-level WM | ID-WM |
|---|---|---|---|---|---|
| Medium maze | 0.83 | 0.80 | 0.92 | 0.97 | 0.99 |
| Wall | 0.62 | 1.00 | 0.10 | 0.88 | 1.00 |
| PushT fixed goal | 0.45 | 1.00 | 0.01 | 0.19 | 1.00 |
| PushT random goal | 0.02 | 0.21 | 0.01 | 0.21 | 0.77 |

- Headline: +38.5% over the best baselines overall, +135% over single-level WM with MPC. Compute-matched (3× replans) single-level WM: 0.28 on PushT random vs 0.77.
- vs HWM (PushT SR, fixed / random): HWM 0.38 / 0.20, ID-WM 1.00 / 0.77.
- Vision PushT, goal d steps away (d = 25 / 50 / 75 / random): DINO-WM 0.84 / 0.16 / 0.00 / 0.00; HWM 0.96 / 0.46 / 0.14 / 0.02; ID-WM 0.90 / 0.60 / 0.50 / 0.26.
- Fig. 7: maze size scaling (Giant ≈ 0.8 vs single-level ≈ 0.76, read off the plot) and PushT horizon 25–150 steps (ID-WM ≈ 0.95 flat; single-level 0.97 → 0.15).

## Ablations

- **Split of horizon across levels** (PushT-Aug random): Δ = 5 × 5 subgoals 0.96; Δ = 1 × 25 subgoals 0.06; Δ = 25 × 3 subgoals 0.42. Both extremes fail: too fine = flat planning again; too coarse = subgoals the low level can't reach.
- Noise regularisation α > 0 helps; success grows with CEM samples.
- Inference per goal (L40S): HIQL 5.6 s, single-level WM 16.9 s, ID-WM 53.1 s.
- Limitations (theirs): slow search through diffusion sampling; planning cost scales with state dimension.

## Assessment for third-brain

- **The "implicit action" is our N(0, I) idea from the other side.** They search a Gaussian latent that a generative model maps to reachable states; we try to make the *state* latent N(0, I). Their noise penalty is a planner-side guard against exploitation (failure mode F3 in `docs/long-horizon-failures.md`), the same role an uncertainty penalty would play for us.
- **The high level samples one future rather than averaging**: a diffusion model commits to a mode. That is the "commit to one future" fix for averaging (F2), at the level where it matters most: an averaged subgoal is unreachable.
- **The Δ ablation** is a useful prior for our design: subgoals about 25 steps apart, 5 per plan, with a short low-level horizon. Our low level (grid-P3 + local head, H ≤ 16) fits that regime.
- **Caveats:** state-based, single-layout mazes; diffusion high level is heavier than anything we run; no held-out layouts. HWM's Diverse Maze (held-out 10×10 layouts, pixels via PLDM) is the closer comparison for us.
