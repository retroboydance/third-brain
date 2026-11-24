# Research plan

## Question

SIGReg forces encoder embeddings towards an isotropic Gaussian N(0, I_D). Rotations are exactly the symmetries of that distribution. So:

> Which state-dependent Markov transitions on the SIGReg latent space keep the dataset-level latent distribution at N(0, I) while still forgetting *selectively*? And does constraining a JEPA world model's latent dynamics this way improve long-horizon rollout and planning?

Background: the family of all Markov kernels with N(0, I) as stationary distribution is already studied (MCMC, e.g. preconditioned Crank–Nicolson). Rotation-plus-decay recurrences already exist (LRU, Mamba). What's new here is **combining them inside a SIGReg JEPA and evaluating multi-step planning**. See `theory-notes.md` §4–§6.

## Hypotheses

- **H1 — Drift.** An N(0, I)-preserving recurrence (predictor P3) drifts less from N(0, I) over long open-loop rollouts, and has lower long-horizon prediction error, than an unconstrained MLP predictor (P0). *Caveat (M0):* P3 is only exactly preserving with independent inputs; with correlated observations its variance drifts by a known factor (theory-notes §5), so H1 should compare P3 with and without an innovation-input fix. *Result (5 seeds, stage 1, `experiments/2026-11-21-m4-variants-2`): plain P3 drifts worst on every seed (belief inflated as §5 predicts). P3 + innovation keeps imagined latents at the right scale (1.02 vs 1.11 for P0), but P0 is ≈ 2× more accurate at 16–32 steps; P3 + innovation is better only at 64 (4/5 seeds, n.s.). H1 holds for distributional stability, not accuracy.* *Stage 2 (5 seeds, `experiments/2026-11-21-m4-variants-stage2`): P0 is more accurate at every horizon (incl. 64) and at least as stable (‖ẑ‖/√D 1.01 vs 0.96 at 64); P3 + innovation's edges from stage 1 vanish. Not supported on stage 2. Memoryless is worst at long horizons.* *Long training windows (T = 64, `experiments/2026-11-21-m4-variants-stage2-T64`) narrow the gap (P3 + innovation improves, P0 worsens) but P0 stays ahead (16–32 steps 5/5 seeds, 64 steps 4/5); confounded by lower batch diversity (linear readout drops).* *Maze (`experiments/2026-11-22-m4-variants-stage2-serpentine`): P3 + innovation more accurate at 64 steps in 5/5 seeds (0.90 vs 1.54 × copy) and drifts less (scale 1.15 vs 1.40); P0 still better at 16–32. Supported at long horizons where walls make imagination fragile.*
- **H2 — Selectivity.** With a fixed forgetting rate β, there's an unavoidable trade-off between memory length and nuisance suppression (`theory-notes.md` §6 gives the formula). State/action-dependent forgetting (P2, P3-selective) beats that trade-off on the memory task.
- **H3 — Planning.** Planning success at long horizons tracks latent drift: less drift, more success. *Result (5 seeds, stage 1, `experiments/2026-11-21-m4-planning-2`): success saturates for all models; final precision ranks P0 < P3 + innovation < plain P3 everywhere, tracking open-loop error within the planning horizon (ρ = 0.92), not long-horizon drift (ρ = −0.70 among the two good models). Not supported as stated; only gross drift (plain P3) hurts. Retest on stages 2–5, where useful horizons exceed P0's accurate range.* *Stage 2 (`experiments/2026-11-21-m4-planning-stage2`): the Euclidean cost caps even the true-dynamics oracle at 71–88%; with the probe cost the three models (incl. memoryless) are within ≈ 0.05; P3 + innovation is better only with the latent cost at H ≥ 32 replanning every step (5/5 seeds), worse at H = 16, and the edge vanishes when 8 actions are executed per plan. Not supported; cost geometry dominates.*
- **H4 — Actions break symmetry.** With a look-alike distractor identical to the agent, an action-free JEPA can't reliably tell which dot is the agent. An action-conditioned one can, because only the agent responds to actions. (Analogy to side information breaking symmetrizability, `theory-notes.md` §8.)
- **H5 — Task richness eases the Gaussian/geometry tension.** *(Added after M2.)* In stage 1 (2 degrees of freedom) SIGReg can only make latents Gaussian by folding the position sheet, which destroys linear readout and long-range geometry above λ ≈ 0.01–0.03 (`experiments/2026-11-20-sweep-lambda`). With k independent factors, even a linear encoding has near-Gaussian random projections (excess kurtosis ≈ 3κ/(k+2), `theory-notes.md` §0), so the break point in λ should move up as factors are added. Counter-pressures: SIGReg rewards encoding nuisance (against H2/H4); discrete factors (key colour) stay non-Gaussian; extra factors add noise to a goal-distance planning cost. *Test:* stage 1 plus 0, 2, 4, 6 independent moving dots; rerun the λ sweep; does the break point move? *First test (random dots): inconclusive — the encoder ignores dots it can't predict from one frame (`experiments/2026-11-20-h5-dots`). Second test: billiard dots with and without a direction cue.* *Billiards derailed training regardless of cue (`experiments/2026-11-21-h5-billiards`); ablation: the cause is straight-line motion itself (`experiments/2026-11-21-ablate-billiards`). Hypothesis: partly predictable nuisance traps a memoryless JEPA; first M4 test is billiards with and without a belief state.* *Result: the trap depends on the random start; a K = 4 prediction horizon prevents it (5/5 seeds vs 2/5 trapped at K = 1), with or without memory (`experiments/2026-11-21-k-trap-seeds`).*

- **H6 — Parameter efficiency.** *(Added after B3.)* As tasks get harder, P3's structured recurrence scales better per parameter than P0's MLP recurrence (P3's update has ≈ 12k parameters vs ≈ 116k for P0 at D = 64). Counter-pressure: P3's update is linear in b, so nonlinear memory logic must live in the head, or need a larger D (rotation generators grow as D²). *Test:* P0 and P3 + innovation at 3–4 sizes each on stages 2–5; accuracy and planning vs parameter count (and training compute).

- **Avenue A — learned step-distance cost.** *(Added after B3.)* Planning on stage 2 was limited by the cost (straight-line or latent distance), not the model. A distance d = ‖φ(z) − φ(z′)‖ trained to be ≤ 1 per step and otherwise maximal (theory-notes §11) should follow detours. *Result (`experiments/2026-11-22-distance-heads-stage2`, `experiments/2026-11-22-m4-planning-stage2`): ρ = 0.91 with true steps, greedy descent 100%; planning success 0.91–1.00 at every horizon, above the true-dynamics oracle with straight-line cost (0.71–0.88) and 98–100% already at H = 8. World model barely matters.* *Maze heads (`experiments/2026-11-22-distance-heads-stage2-serpentine`): ρ = 0.997, greedy 95%; latent cost ρ = −0.12. Maze planning (`experiments/2026-11-22-m4-planning-stage2-serpentine-2`): learned cost with true dynamics 94–100% at every H (100% at H = 8, even for 48+-step routes); with learned world models 0.35–0.62 (true dynamics + straight line: 0.10–0.39). The gap is imagination (routes through walls). P3 + innovation ahead at H = 16–32 (3/3 seeds), behind at H = 64 (3/3).* *Collision data (`reflect_prob 0.1`): ghosting 3–4× lower (`experiments/2026-11-22-ghosting-2`); P3 + innovation 0.57–0.69 vs P0 0.36–0.64, ahead at H = 8, 16, 32 in 3/3 paired seeds each, mixed at 64 (`experiments/2026-11-22-m4-planning-stage2-serpentine-3`). The first planning result in P3's favour; 3 seeds.* *5 seeds (`experiments/2026-11-23-maze-collision-5seeds`): P3 + innovation higher at every horizon (+0.05 to +0.13; wins 16/20 seed × horizon pairs), not significant at any single horizon (max paired t = 2.20, df 4); seeds 3–4 show small gaps.*

- **§12 — irreversible steps.** *(Added on the gate/key layout.)* A quasimetric distance plans through one-way shortcuts correctly where a symmetric one fails. *Result (`experiments/2026-11-23-m4-planning-stage2-gate_key`): right → left (needs key, gate is a false shortcut) asymmetric 0.92–1.00 vs symmetric 0.79–0.84 (18/18 pairs), but left → right asymmetric worse (0.73–0.80 vs 0.78–0.89). max(d_sym, d_asym) gets both on the lattice (0.98 / 0.95, one seed): next test.* *Planning with the max (`experiments/2026-11-23-m4-planning-stage2-gate_key-5`, goals off the key): right → left 0.99–1.00, left → right 0.84–0.87 (symmetric 0.87–0.91, asymmetric 0.80), overall 0.92–0.93, best in 6/6 pairs at both horizons. Supported.*

- **§13 — masked patches.** *(Added after the procedural-maze results.)* Predicting the latents of hidden patches makes patch latents carry the maze layout, on held-out mazes, where whole-frame latents dropped it. *Step 1 test (`scripts/masked_patches.py`): walls in hidden patches, read from predicted latents, beat copying the nearest visible patch; agent and walls stay decodable; σ calibrated and larger at walls.* *First runs (global attention, per-position / pooled SIGReg): walls dropped (own-pixel R² 0.15 / 0.06 vs 0.96 at init); every latent is a scrambled function of the agent's position, which passes SIGReg (§13 check 5). Local encoder (radius 0): walls kept (1-NN from true latents 0.99 vs 0.78 global); predictor learns only the position prior (AUC 0.88 = prior 0.88; visible neighbours carry little, 0.57). Keep: supported. Infer hidden walls: not supported (and little to infer in spanning-tree mazes).* *Step 2 (grid world model, held-out mazes): imagined paths cross walls in 3% of 32-step episodes vs 14% wall-blind; position error 0.09 at k = 32 vs 0.22 'nothing moves'. Supported (one seed).*

Each hypothesis can fail; a clean negative result counts.

## Queue (after M2 findings, 2026-11-20)

1. K-step open-loop prediction loss (K ∈ {1, 4, 8}) × latent size D ∈ {8, 64} at λ = 0.01, judged mainly on geometry (rank correlation, range90). Needed before M3.
2. H5 test: free moving dots in stage 1, λ sweep per number of dots.
3. ~~M3 (planning) with λ = 0.01, K = 8, D = 64~~ done.

## Milestones

| | Milestone | Done when |
|---|---|---|
| M0 | Repo setup + theory checks | `uv run pytest` passes; checks for §1–§6 of theory notes run and agree with the formulas |
| M1 | Environment stage 1 (empty room) + data generation + video/frame visualisation | Determinism and shape tests pass; 10k trajectories generate in seconds on GPU |
| M2 | Encoder + SIGReg + one-step predictor on stage 1; linear probes | Embeddings pass a Gaussianity check; agent position linearly decodable (R² > 0.9). *Found:* not jointly achievable in stage 1 at any single λ (sweep); linear R² > 0.9 for λ ≤ 0.01, Gaussianity improves only above it. Geometry for planning is the open issue. |
| M3 | CEM planner, goal reaching on stage 1 | Success-vs-horizon curve. *Found:* limited by cost geometry, not model error; long horizons compensate (`experiments/2026-11-20-m3-planning`). |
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
