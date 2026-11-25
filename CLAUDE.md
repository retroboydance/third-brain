# third-brain

A research sandbox for **SIGReg (LeJEPA-style) world models that plan in latent space**.

The central question: *do latent transitions that preserve the N(0, I) distribution enforced by SIGReg — while still forgetting selectively — make long-horizon rollouts and planning more stable?*

The model lives in a small custom 2D environment ("key and door") with a known ground-truth state, controllable nuisance, and controllable memory demands.

## Read first

| Doc | What it is |
|---|---|
| `docs/research-plan.md` | Question, hypotheses, milestones, success criteria |
| `docs/environment-spec.md` | The environment: state, dynamics, stages, nuisance/memory knobs, API |
| `docs/architecture.md` | Encoder, SIGReg, predictor variants, planner, probes, metrics |
| `docs/theory-notes.md` | The maths, each claim tagged by status, with a numerical check |
| `docs/decisions.md` | Decision log — check before changing stack, layout or conventions |
| `docs/planning.md` | CEM and MPPI: structure, derivations, tuning, MPC loop |
| `docs/references.md` | Papers and books |
| `docs/long-horizon-failures.md` | Why long-horizon planning fails: failure taxonomy (F1–F10), our evidence, ranked approaches |

## Stack

- Python 3.12, managed with **uv** (`pyproject.toml`, `src/` layout, package `third_brain`)
- **JAX** (`jax[cuda12]` on GPU), **Flax NNX**, **Optax**, **Orbax**
- Support: `numpy`, `matplotlib`, `tyro` (CLI configs), `pytest`
- Do not add dependencies without asking. Record new ones in `docs/decisions.md`.
- Flax NNX and Orbax APIs have changed across versions: check the installed version's docs before writing NNX/Orbax code, don't rely on memory.

## Layout (planned)

```
src/third_brain/
  env/          # pure-JAX environment: state.py, dynamics.py, render.py, stages.py
  data/         # vmapped/scanned trajectory generation, random policies
  models/       # encoder.py, predictors/ (mlp, lru, selective, invariant)
  losses/       # sigreg.py, prediction.py
  planning/     # cem.py, mppi.py
  probes/       # linear/ridge probes on latents vs ground truth
  train.py
  configs.py    # frozen dataclasses, exposed via tyro
scripts/        # one-off runs, visualisation, theory checks (scripts/checks/)
tests/
experiments/    # one folder per run (see below); not committed if large
docs/
```

## Commands

```bash
uv sync                                   # install (CUDA JAX by default; no NVIDIA GPU: --no-group gpu)
uv run pytest                             # tests
uv run python -m third_brain.train --help # training CLI (tyro)
uv run python scripts/checks/<name>.py    # theory checks (s1_shell … s6_forgetting), figures -> docs/figures/checks/
uv run python scripts/viz/watch_planner.py --planner cem --scenario wall   # watch a planner (GIF)
uv run python scripts/viz/view_episodes.py            # watch the environment / data (GIF + coverage); --n-dots 4 [--dot-motion billiard --dot-cue]
uv run python scripts/bench_data.py                   # data generation speed
uv run python scripts/viz/inspect_encoder.py experiments/<run>   # plots for a trained run
uv run python scripts/sweep_lambda.py                 # λ sweep: Gaussianity vs readout vs geometry
uv run python scripts/m4_memory_test.py               # M4: billiards with / without a belief state
uv run python scripts/m4_variants.py                  # M4: P0–P3 drift in imagination (H1)
uv run python scripts/sweep.py                        # grid sweep λ × K × D (default K ∈ {1,4,8} × D ∈ {8,64})
uv run python scripts/eval_planning.py experiments/<run>           # M3: success vs horizon / distance, 3 planners
uv run python scripts/viz/watch_latent_planner.py experiments/<run>  # watch imagined futures over real frames
```

## JAX conventions

- **Pure functions.** Env state and data are pytrees (`flax.struct.dataclass`). No Python side effects inside jitted code.
- **PRNG discipline.** Keys are explicit, passed as the first argument, split before use, never reused.
- **Static shapes.** No Python `if` on traced values: use `jnp.where` / `lax.cond`. Rollouts use `lax.scan`; batches use `vmap`, not Python loops.
- **Shape comments** on non-trivial arrays: `# (B, T, D)`.
- float32 throughout; no x64 unless a theory check needs it.
- NNX: models are `nnx.Module`; training steps use `nnx.jit` and `nnx.value_and_grad`; optimiser is `nnx.Optimizer` over an Optax transform; checkpoints save `nnx.state(model)` with Orbax.
- Every new module gets a shape/determinism test.

## Research conventions

- **Ground-truth state is for evaluation only.** It feeds probes and metrics, never a training loss. This is self-supervised learning.
- **Every theoretical claim** in `docs/theory-notes.md` has: a statement, a derivation or source, a status tag (`established` / `conjecture` / `analogy` / `open`), and, where possible, a numerical check in `scripts/checks/`.
- **Check analogies against the equations.** If an intuition doesn't survive a small simulation, say so plainly.
- **Experiments:** each run writes to `experiments/YYYY-MM-DD-<name>/` containing `config.json`, `metrics.jsonl`, plots, and a short `README.md` that records the hypothesis tested and the conclusion. Seeded, never overwritten.
- Log decisions (with the reason) in `docs/decisions.md`.

## Working with me

- I'm self-taught in ML, strong in code (R, Python, PyTorch, JAX, SQL) and use statistics daily. I'm building up proofs and derivations.
- When introducing maths: give the intuition, the equation, and a short numerical check. Walk derivations step by step. Never "it can be shown".
- Be candid when an idea doesn't hold up.
- Planning is new to me. Claude wrote `planning/` (CEM, MPPI) with a guide in `docs/planning.md`; explain planner changes with the same intuition → equation → numerical check pattern.
- I'm a visual learner: where it helps, show behaviour as plots or animations (see `scripts/viz/`), not only numbers.
- Hardware: RTX 4070 Laptop, 8 GB VRAM. For bit-exact repeats: `XLA_FLAGS=--xla_gpu_deterministic_ops=true`. Run with `XLA_PYTHON_CLIENT_PREALLOCATE=false`; keep batch sizes within 8 GB.

## Status

- **Stage 0:** done. Docs written; all Stage 0 decisions confirmed in `docs/decisions.md` (2026-11-20); git initialised.
- **Planner written early** (2026-11-20): `planning/` + 23 tests on a toy latent dynamics; `scripts/viz/watch_planner.py` animates a planning episode. `pyproject.toml` + `uv.lock` in place (Python 3.12, JAX 0.12.1, Flax 0.12.12); GPU install not yet tried on the owner's machine.
- **M0 done** (2026-11-20): `uv run pytest` passes (41 tests); theory checks §1–§6 in `scripts/checks/` agree with the formulas (8 seeds); `losses/sigreg.py` implemented and verified against a brute-force reference. Corrections and new results are in `docs/theory-notes.md` (§0, §2, §5, §6).
- **Open before M4:** P3's variance drift with correlated inputs (theory-notes §5, decisions.md).
- **M1 done** (2026-11-20), pending one GPU timing: stage-1 env + data generation (`env/`, `data/`), 63 tests pass. `scripts/viz/view_episodes.py` shows episodes and coverage; `scripts/bench_data.py` times generation (10k episodes: 23 s on CPU; GPU target "seconds", run on the owner's laptop).
- **M2 closed** (2026-11-20; criteria not jointly achievable in stage 1, see research-plan.md): encoder, residual MLP predictor, `train.py` (tyro), ridge probes, Gaussianity eval, `scripts/viz/inspect_encoder.py`; 74 tests. First CPU run (`experiments/2026-11-20-m2-cpu-check`) does not meet M2: linear R² 0.86/0.91 (5-NN 0.999), SIGReg 21 at N = 2048, and latent distance plateaus beyond ≈ 0.15 (theory-notes §10). Full GPU run (`experiments/2026-11-20-m2-stage1`): more Gaussian (SIGReg 7.5) but linear R² ≈ 0 and latent distance flat beyond ≈ 0.12, though 5-NN R² = 0.999. λ sweep done (`experiments/2026-11-20-sweep-lambda`): linear readout breaks between λ = 0.01 and 0.03; geometry poor at every λ. Working λ = 0.01. K × D grid (`experiments/2026-11-20-sweep-K-D`): K = 8 cuts 16-step error 30×; geometry tracks Gaussianity, not K; D = 8 kills linear readout.
- **M3 done** (2026-11-20; GPU run `experiments/2026-11-20-m3-planning` confirms the CPU check): `planning/latent.py`, `scripts/eval_planning.py`, `scripts/viz/watch_latent_planner.py`. Model λ = 0.01, K = 8, D = 64: the failure is cost geometry, not model error (probe-oracle 100% at every H); latent planner 0.43 / 0.58 / 0.98 / 1.00 at H = 4 / 8 / 16 / 32; longer H is less direct for all planners.
- **H5** (2026-11-21): random dots are ignored by the encoder (`experiments/2026-11-20-h5-dots`: inconclusive for H5; JEPA drops unpredictable nuisance). Billiard dots + direction cue added (`dot_motion`, `dot_cue`); 103 tests. Billiard sweep (`experiments/2026-11-21-h5-billiards`) anomalous: agent stops being encoded (linear R² −0.27, predictor ≈ copy); not a rendering or probe problem. Ablation `scripts/ablate_billiards.py` (collisions / speed / start placement) pending.
- **M4 part A** (2026-11-21): belief state P0 (`dynamics="mlp"`), filtering + open-loop K-step loss, belief probes. Billiard trap explained: it depends on the random start, and K = 4 prevents it (5/5 seeds; `experiments/2026-11-21-k-trap-seeds`); memory not needed for it. **Default K = 4.** Memory's benefit still untested (the encoder drops the dots, so there's nothing to remember).
- **M4 part B (B1–B2)** (2026-11-21): P1 LRU, P2 selective, P3 invariant (+ innovation input, + selective β) with tests matching theory-notes §4–§5; imagination-drift metrics, 125 tests. H1 (5 seeds): plain P3 inflates as theory §5 predicts and drifts worst; P3 + innovation keeps imagined latents at the right scale but P0 is ≈ 2× more accurate at 16–32 steps (P3 + innovation ahead only at 64, n.s.).
- B3 (5 seeds): on stage 1 planning precision tracks error within the planning horizon, not long-horizon drift; P0 plans best, P3 + innovation second; H3 not supported as stated.
- B4 started: stage 2 environment (two rooms, doorway, contact, wall-reflecting policy, other-room goals).
- Stage 2 H1 (5 seeds): P0 more accurate at every horizon and at least as stable; P3 + innovation's stage 1 edges vanish; memoryless worst at long horizons.
- Stage 2 H3: cost geometry dominates (true-dynamics oracle 71–88% with Euclidean cost); predictor choice barely matters; narrow P3 + innovation edge with latent cost at H ≥ 32, k = 1.
- Avenue C (T = 64 windows): gap narrows, P0 still ahead; P3 left for the memory stages (H2).
- Avenue A: theory §11 + check s11; distance head, training script and planning mode `distance` written and tested.
- Avenue A result: learned distance cost plans at 0.91–1.00 on stage 2 at every horizon (true-dynamics oracle with straight-line cost: 0.71–0.88; 98–100% already at H = 8).
- Maze layout (`serpentine`) added; planning reports success vs true step count.
- Maze: learned cost + true dynamics 94–100% (100% at H = 8); learned world models 0.35–0.62: the bottleneck is now imagination through walls. P3 + innovation ahead at H = 16–32, behind at 64 (3 seeds).
- Ghosting measured: maze models imagine through walls (22% of rollouts at 8 steps, 55% at 32). Data option `reflect_prob` added.
- Collision data (reflect_prob 0.1): ghosting 3–4× lower; maze planning P3 + innovation 0.57–0.69 vs P0 0.36–0.64, ahead at H ≤ 32 in 3/3 seeds (first planning result for P3; needs more seeds).
- Theory §12 (quasimetric) + check s12: asymmetry needed for one-way shortcuts, not for key/door goal reaching.
- 5 seeds, collision data: P3 + innovation ahead at every horizon on average (+0.05–0.13, 16/20 pairs), not significant per horizon.
- Gate/key layout built (one-way gate, locked door, key); asymmetric distance heads; directed ground truth.
- §12 on gate_key: asymmetric distance fixes the one-way-gate direction (+0.17, 18/18) but loses the other (−0.09); max(d_sym, d_asym) gets both on the lattice (one seed).
- max(d_sym, d_asym): gate/key planning 0.92–0.93 overall (right → left ≈ 1.00, left → right 0.84–0.87), best in 6/6 pairs.
- Procedural mazes built (bank of random 5 × 5 mazes per episode, held-out banks), planning/eval on held-out layouts.
- Procedural mazes, first run: encoders learned the layout and dropped the agent (kNN R² ≈ −0.9). Option `loss.sigreg_on = episode_centred` added.
- SIGReg sweep: episode-centred SIGReg at λ = 0.01 keeps the agent (linear R² 0.998, 1-step 0.115 × copy); on frames it needs λ = 0.05 and folds.
- Procedural, centred SIGReg: world models keep the agent, but 5/6 encoders drop the layout (layout probe) and distance heads fail (held-out ρ 0.46–0.72). Option `sigreg_on = centred_and_means` added.
- centred_and_means doesn't keep the layout (SIGReg asks for spread, and the agent's average position supplies it). Held-out planning so far: all learned planners 0.28–0.45 < true dynamics + straight line 0.58–0.74.
- Layout-conditioned distance head built (`train_distance --layout`; planner reads the layout from the real frame).
- Layout heads: held-out ρ 0.74, greedy 0.44 (plain 0.46–0.72 / 0.17–0.39), identical across encoders; planning unchanged (0.33–0.42 vs oracle 0.58–0.74).
- Masked-patch JEPA (theory-notes §13) built: patch-grid ViT encoder, masked predictor with σ (temperature), per-position SIGReg, mask-ratio dial; `scripts/masked_patches.py`. §13 check: position alone can't satisfy SIGReg in either mode; SIGReg asks for ~D factors.
- Masked-patch step 1, global attention: walls dropped in both SIGReg modes; latents are a scrambled global function of the agent's position, which SIGReg accepts (§13 check 5). Long horizons (H 64/96): oracle 0.82/0.84, P0 ≈ 0.35, P3+ 0.44/0.46 (3/3 seeds > P0 at H 96).
- Local encoder (radius 0): walls kept (1-NN 0.99); masked predictor learns only the position prior. GIF: `experiments/2026-11-23-demo-masked`.
- Hierarchical JEPA (H-JEPA, Zhang et al. 2026: SIGReg per level, AntMaze 18% -> 73%) noted as a later option; not started (owner: keep in mind).
- Step 2 built: `scripts/grid_world_model.py` (local patch encoder + grid dynamics; wall-crossing test of decoded imagination on held-out mazes vs a wall-blind replay).
- Step 2 result: grid world model's imagination respects held-out walls (3% vs 14% wall-blind episodes cross in 32 steps; pos err 0.09 vs 0.22 at k = 32). Trains with remat (2.5 GiB).
- Step 3 built: `scripts/grid_planning.py` (grid distance head + PlanningSuite via an adapter; same episodes as the earlier procedural planning, oracle alongside).
- Step 3 so far: H = 16 (replan every 4): grid model + head 0.26 vs oracle 0.66; the head misread imagined grids (ρ 0.62 vs 0.87 real). Imagination-aware head (`--imag-steps 8`): imagined 0.72, real 0.84 (`experiments/2026-11-24-grid-planning-5`).
- H-JEPA paper notes incl. theory appendix: `docs/papers/zhang2026-h-jepa.md` (marginal SIGReg can't exclude slow-feature collapse; time pooled into SIGReg's sample axis inflates it, as our grid model does).
- Whole-maze head test: both grid heads ρ 0.16–0.18 with BFS, greedy 3–6% (< straight line 23%): they learned only local distances (33-frame clips). Imagination-aware head plans no better (≈ 0.22 at 32/128). Fix: head on 256-step episodes.
- Grid MLP head (256-step episodes, 20k steps, cached latents): whole-maze ρ 0.81 (was 0.30), greedy 0.19 (straight line 0.23), imagined ρ 0.76 (`experiments/2026-11-24-grid-planning-8`); planning with it: 0.41 at H = 16, k = 4 (old grid heads 0.26, oracle 0.66), goals 16–32 steps away 0.16 (was 0) (`experiments/2026-11-24-grid-planning-9`).
- Grid-P3 built (`--dynamics vp`, theory-notes §14) + LeHami-style collapse ratios in the evaluation. Grid-P0 baseline: imagined motion 0.67× real at k = 1, 0.83–0.90× at 4–16.
- Push-T ready for later: official wrapper (`uv sync --group pusht`) and a pure-JAX version matching it to 2.6 px after 25 contact-heavy steps (diverges only after wall pinning); `docs/environment-spec.md`.
- Grid-P3 seed 0: tied with grid-P0, small long-rollout edges (latent err k32 0.365 vs 0.400, motion contraction k16 0.91 vs 0.89); 1-step averaging unchanged (0.70 vs 0.67).
- DGX Spark set up (docs/spark.md): `scripts/queue_spark.sh` runs the four seed runs in parallel and publishes results/weights to GitHub. The repo needs a GitHub remote first.
- Grid-P3 planning (own head): H 16 0.477 vs grid-P0 0.406 (+0.07, ≈ 1.1 SE, suggestive); 16–32-step goals 0.27 vs 0.16; H 32 0.461 (`experiments/2026-11-24-grid-planning-11`). Planning now saves per-episode outcomes.
- Grid planning by horizon (replan every 4): P0 0.41 / 0.43 / 0.42, P3 0.48 / 0.46 / 0.41 at H 16 / 32 / 64; oracle 0.66 / 0.73 / 0.82. Paired H 64: McNemar p = 1.0. P3's edge shrinks with horizon (against H3); neither learned model uses longer look-ahead (theory-notes §14).
- Diagnostics built: `grid_planning.py --modes true_head probe_steps` (true dynamics + learned head; learned dynamics + true steps via a patch position probe, 0.07 steps error).
- P3 rotation generators don't commute in any of 31 runs (`experiments/2026-11-25-p3-commute`); post-hoc angle form loses about half the rotation's benefit.
- Hierarchy draft: theory-notes §15 (low level = grid-P3 + local head; top level must sample reachable subgoals; levels mix by rotations, not convex blending; `scripts/checks/s15_stream_mixing.py`). Papers: ID-WM, HWM, Hi-LeWM, cmHC in `docs/papers/`.
- Factorial at H 16 (same 128 episodes): learned dyn + head 0.41, learned dyn + true steps 0.48, true dyn + head 0.68 (oracle 0.66): imagination is the bigger bottleneck. Paired P3 vs P0 at H 16: 14 vs 5, p = 0.064.
- Hierarchy v1 built (theory-notes §15 implementation): `scripts/hier_train.py`, `scripts/hier_planning.py`, `planning/hierarchical.py`, `models/hierarchy.py`; tests in `tests/models/test_hierarchy.py`.
- **Next:** train the top level (free and vp), plan with it, paired against the flat runs; seeds on the Spark.
