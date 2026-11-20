# Research plan

## Question

SIGReg forces encoder embeddings towards an isotropic Gaussian N(0, I_D). Rotations are exactly the symmetries of that distribution. So:

> Which state-dependent Markov transitions on the SIGReg latent space keep the dataset-level latent distribution at N(0, I) while still forgetting *selectively*? And does constraining a JEPA world model's latent dynamics this way improve long-horizon rollout and planning?

Background: the family of all Markov kernels with N(0, I) as stationary distribution is already studied (MCMC, e.g. preconditioned Crank–Nicolson). Rotation-plus-decay recurrences already exist (LRU, Mamba). What's new here is **combining them inside a SIGReg JEPA and evaluating multi-step planning**. See `theory-notes.md` §4–§6.

## Hypotheses

- **H1 — Drift.** An N(0, I)-preserving recurrence (predictor P3) drifts less from N(0, I) over long open-loop rollouts, and has lower long-horizon prediction error, than an unconstrained MLP predictor (P0). *Caveat (M0):* P3 is only exactly preserving with independent inputs; with correlated observations its variance drifts by a known factor (theory-notes §5), so H1 should compare P3 with and without an innovation-input fix.
- **H2 — Selectivity.** With a fixed forgetting rate β, there's an unavoidable trade-off between memory length and nuisance suppression (`theory-notes.md` §6 gives the formula). State/action-dependent forgetting (P2, P3-selective) beats that trade-off on the memory task.
- **H3 — Planning.** Planning success at long horizons tracks latent drift: less drift, more success.
- **H4 — Actions break symmetry.** With a look-alike distractor identical to the agent, an action-free JEPA can't reliably tell which dot is the agent. An action-conditioned one can, because only the agent responds to actions. (Analogy to side information breaking symmetrizability, `theory-notes.md` §8.)

Each hypothesis can fail; a clean negative result counts.

## Milestones

| | Milestone | Done when |
|---|---|---|
| M0 | Repo setup + theory checks | `uv run pytest` passes; checks for §1–§6 of theory notes run and agree with the formulas |
| M1 | Environment stage 1 (empty room) + data generation + video/frame visualisation | Determinism and shape tests pass; 10k trajectories generate in seconds on GPU |
| M2 | Encoder + SIGReg + one-step predictor on stage 1; linear probes | Embeddings pass a Gaussianity check; agent position linearly decodable (R² > 0.9) |
| M3 | CEM planner, goal reaching on stage 1 | Success-vs-horizon curve |
| M4 | Predictor variants P0–P3; drift metrics; stage 2 (walls) | H1 and H3 evaluated |
| M5 | Stage 3 distractors incl. look-alike mode | H4 evaluated; distractor information in latent measured |
| M6 | Stage 5 memory task | H2 evaluated; memory curves per predictor |
| M7 | Write-up | Short report or workshop-style paper with code |

## Metrics (detail in `architecture.md`)

- Open-loop prediction error vs horizon k
- Latent Gaussianity drift vs horizon: SIGReg statistic and ‖z‖/√D histogram on *predicted* latents
- Probe accuracy/R² for each ground-truth variable, as a function of time since it was last visible
- Distractor information in the latent (lower is better)
- Planning success rate vs horizon

## Out of scope (for now)

Large-scale pretraining, real video, language, RL fine-tuning, anything needing more than one GPU.
