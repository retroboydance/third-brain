# Decisions

Newest first within each section. Each entry has the decision and the reason.

## Decided

| Decision | Reason |
|---|---|
| `loss.sigreg_on = "episode_centred"` option: SIGReg on z minus its episode mean | Procedural mazes: the encoder learned the layout and dropped the agent (kNN R² −0.9) because layout variety alone satisfies SIGReg; centring makes the required spread come from within-episode change. A 150-step CPU test collapsed with λ = 0.01, so λ needs a sweep |
| Procedural mazes: 5 × 5 spanning-tree mazes + 1 extra opening, bank of 512 training layouts, held-out banks by seed; walls are per-episode state (inactive segments parked off the arena); distance heads train on within-episode pairs only | 4 × 4 left only 7 walls (median detour 1.17×); 5 × 5 gives 1.44× with corridors still 1.6 agent diameters; 6 × 6 halves exploration. Pairs across episodes are different mazes: not connected, so not pairs to push apart |
| Planning cost max(d_sym, d_asym) (`MaxHead`, `m4_planning --distance-heads2`) | §11–§12: both heads are feasible distances, so both are ≤ d_G; their max is still feasible and a tighter lower bound. On the lattice (P0 s0) it kept the asymmetric head's right → left (0.98) and most of the symmetric head's left → right (0.95) |
| §12 test environment: stage 2 layout `gate_key` (one-way gate + locked door + key in the far room); asymmetric distance head (`--asym`, ‖Δφ‖ + max relu(Δψ)) with a saturating pair term (`--cap`) | The s12 check showed key/door alone doesn't need asymmetry for goal reaching; a one-way shortcut does (symmetric greedy 0% vs asymmetric 100%). Gate + key makes right → left need the key while the gate looks like a shortcut |
| Ghosting metric (`probes/ghosting.py`) and data option `reflect_prob` (OU policy reflects a push into a wall with this probability; eval sets keep 1.0) | Maze planning failures were imagined routes through walls; ghost rate 22% at 8 steps, 55% at 32 (`experiments/2026-11-22-ghosting`). The reflecting policy removes "push into wall → no motion" from training data; reflect_prob < 1 puts it back without returning to the 45% pinning of no reflection. reflect_prob = 1 is bit-identical to before (separate key stream) |
| Maze for avenue A: stage 2 layout "serpentine" (3 walls, alternating 0.2 openings); planning reports success by true step count (BFS, evaluation only); planning on 3 seeds × (P0, P3 + innovation), replanning every step, H ∈ {8, 16, 32, 64}, T = 120 | Detours ≈ 3× the straight line (vs stage 2's +1 step on average); models barely mattered on stage 2, so fewer seeds/models keep the run ≈ 2 h |
| Avenue A: learned step distance d = ‖φ(z) − φ(z′)‖₂, MLP head on the frozen encoder; trained by maximising random-pair distance with d ≤ 1 on observed transitions (Lagrangian, dual ascent with tolerance 1e-3, μ may relax); planning mode `distance` with cost d_H + mean d | theory-notes §11 (largest metric with d ≤ 1 per step = shortest path). ℓ2 over ℓ∞ (smooth for descent). One-way dual ascent blew μ up on the initial transient and froze d at ≈ 2 steps; two-way with tolerance reaches ρ = 0.87 / greedy 100% in 900 CPU steps on a stage 2 encoder (straight line 7%, latent 0%) |
| Avenue C (fair test of P3): stage 2, training windows T = 64 × 8 episodes vs the usual 16 × 32 (same frames per step, K = 4 unchanged); P0 vs P3 + innovation, 5 seeds | MLP recurrences' known weakness is backprop through long sequences, which T = 16 never exercises; holding frames per step fixed keeps compute and SIGReg batch size equal. Tests trainability over long windows, not memory (stage 2 needs none) |
| Stage 2 = one dividing wall at x = 0.5 with a 0.25-wide doorway; moves stop at contact (bisection); data policy reflects off interior walls; planning goals in the other room | Simplest layout that forces a detour; contact avoids the agent stopping up to a step short of a wall; reflection cuts wall-pinning 14% → 2% at the cost of fewer room crossings (54% → 33% of episodes); other-room goals make every planning episode need the doorway |
| Claude's VM runs use `UV_PROJECT_ENVIRONMENT=$HOME/.venv-vm` | Running `uv` in the VM on the shared folder rebuilt the project's `.venv` for the VM's Python, breaking the owner's environment (twice) |
| Planning with P3 applies R(a)b by conjugate gradients on (I − A²)x = (I + A)²b (`cayley_apply_cg`), iterations from the bound κ = 1 + (Σ‖K_i‖)² (≥ 8); training keeps the exact solve | First B3 run: P3 cells took ≈ 40× longer than P0 (batched 64×64 LU per sample per step); CG uses shared GEMMs, matches the exact rollout to 2e-5 over 32 imagined steps |
| Belief planning (B3): start = (s_t, z_t); the belief is filtered on every real frame during the episode; imagination is the same open loop as training (`ẑ ← predict(s, ẑ, a)`, `s ← update(s, ẑ, a)`). New `replan_every = k` executes k actions open loop per plan | Planner sees exactly the drift H1 measured (tested against `belief_multistep`). With k = 1, MPC corrects model error every step, so stage 1 may not separate models; k = 8 makes multi-step accuracy matter. k = 1 reproduces M3's episodes bit for bit |
| P3 rotations via the Cayley transform instead of `expm` | Exactly orthogonal like `expm`, but one linear solve per sample instead of a matrix exponential; only rotations by exactly π are excluded |
| Drift metrics (H1): 4 filtered frames, then 64 imagined steps; SIGReg + ‖ẑ‖/√D + open-loop error ÷ copy at k = 1…64, plus imagined ‖b̃‖ | SIGReg saturates for runaway latents (≈ 180 at N = 2048), so the norm is the necessary companion |
| Default prediction horizon K = 4 (was 1) | Billiard-dot trap: K = 1 trapped 2/5 seeds (+1 partly), K = 4 0/5 with tight cross-seed spread; also 30× better long rollouts (experiments/2026-11-21-k-trap-seeds). Earlier runs pass K explicitly and are unaffected |
| GPU runs are close but not bit-identical across repeats; `XLA_FLAGS=--xla_gpu_deterministic_ops=true` for exact reproducibility | Seen in k-trap vs k-trap-seeds (SIGReg 16.5 vs 16.3) |
| H5 v2: billiard dots with an optional direction cue; sweep cue on/off | Random dots were ignored (unpredictable from one frame). Billiards are predictable from one frame only with the cue: the pair tests the mechanism and gives H5 a fair test (owner's idea + cue) |
| Free dots for H5: `EnvParams.n_dots`, AR(1) velocity, reflecting, under the agent; `n_dots = 0` bit-identical to before | Tests whether more independent factors ease the SIGReg/geometry tension (research-plan H5) without touching earlier results |
| Working λ = 0.01 for stage 1 (was 0.05) | λ sweep: linear readout collapses between 0.01 and 0.03; 0.01 keeps R² ≈ 0.98 with some Gaussian pressure. Re-tune per stage (H5) |
| Residual one-step predictor ẑ = z + MLP([z, a]) by default | Plain MLP was worse than copying z_t after 100 steps (0.125 vs 0.060); with residual it beats copying by 7× (M2 run) |
| **Open (M2 → M3):** latent distance plateaus beyond ≈ 0.15 arena units; linear position R² sits near its 3/π ceiling | theory-notes §10, experiments/2026-11-20-m2-cpu-check. Decide how to proceed before M3 (owner) |
| CUDA JAX as a default dependency group (`gpu`, `[tool.uv] default-groups`), replacing the `cuda` extra | With an extra, plain `uv sync`/`uv run` silently re-sync to CPU-only JAX ("CUDA-enabled jaxlib is not installed"). Non-GPU machines: `uv sync --no-group gpu` |
| Data policy: reflecting OU (ρ = 0.9, σ = 0.6, p_iid = 0.1) | Plain OU pins the agent to edges in 48% of frames; reflecting OU explores 2× more than i.i.d. per episode with uniform coverage (environment-spec.md) |
| `EnvParams` is a plain frozen dataclass (jit-static), `EnvState`/`GroundTruth` are `flax.struct` pytrees | Params decide shapes and the draw list, so they must be static; state must flow through scan/vmap |
| Ground truth has all stages' fields from stage 1, with placeholders | One shape for every stage keeps probes and logging stage-agnostic |
| SIGReg = reference-library Epps–Pulley: t ∈ [0, 3], 17 points, trapezoid with symmetric doubling, w(t) = φ(t) = e^{−t²/2}, statistic × N; M = 256 directions, fresh each step | Matches github.com/rbalestr-lab/lejepa (c293d29). The paper's pseudocode uses [−5, 5] with 17 points (coarser); null mean 1.059 vs 1.052, otherwise immaterial. Paper suggests 1024 slices at D = 512; 256 at D = 64 keeps the same slices-per-dimension ratio order |
| Loss weighting (proposed, confirm at M2): `(1 − λ)·L_pred + λ·SIGReg`, λ = 0.05 | Paper's pseudocode form and recommended λ. The paper's Eq. 9 writes L_pred + λ·SIGReg instead; the two differ only by rescaling λ and the learning rate |
| Drift metrics add axis-aligned Epps–Pulley (per coordinate, top PCA directions) next to SIGReg | SIGReg is blind to i.i.d. non-Gaussian coordinates at D = 64 (theory-notes §0); a SIGReg-only H1 metric could miss real drift |
| **Open issue for M4:** P3 is not N(0, I)-preserving when fed correlated observations: stationary variance s(θ) = 1 + 2aρ(cos θ − aρ)/(1 − 2aρ cos θ + a²ρ²), up to 12.7 at β = 0.1, ρ = 0.9 | Derived and checked in theory-notes §5. Options: inject innovations, per-direction β, or measure ρ on real latents first. Decide before building P3 |
| Theory checks: one script per section in `scripts/checks/`, figures committed to `docs/figures/checks/` and embedded in theory-notes; `tests/checks/` runs fast versions in pytest | Owner is a visual learner; pytest keeps the formulas honest as code changes |
| MPPI normalises cost gaps by std(c) before the softmax by default (`normalize_costs=True`, λ = 0.1) | With raw costs a fixed λ flattens the weights as the plan improves (ESS 3 → 133 of 256 on the toy problem) and refinement stalls; a unitless λ also survives changes in D and latent scale. Textbook version kept behind the flag |
| `pyproject.toml`: deps pinned at ≥ current versions (2026-11-20); CUDA as the `cuda` extra (`uv sync --extra cuda`); pytest in the `dev` group; hatchling build | One lockfile for CPU and GPU machines. The GPU extra is resolved in `uv.lock` but not yet installed on real hardware |
| Planning visualiser `scripts/viz/watch_planner.py` with toy scenarios open / wall / trap; planners get `record=True` to expose every iteration (`info.trace`) | Owner is a visual learner; the trace adds no cost when `record=False` (static flag) |
| Exploration noise is AR(1) along the horizon, `noise_corr = 0.8` by default | With i.i.d. noise, samples drift only 0.12 in 6 steps, so both planners got stuck on the wall scenario (CEM 0/4 seeds); with ρ = 0.8, 4/4 (docs/planning.md, Exploration) |
| Default cost `running_weight = 1.0` (was 0.1) | Terminal-only cost makes MPC lag; with correlated noise, w_run = 0.1 also let plans loop away from the goal and back (agent wandered 0.44 from goal); 1.0 holds within ~0.15 |
| `include_mean = True`: the current plan is always one candidate | Standard in iCEM; no measurable effect on toy problems; cheap |
| Planners are pure JAX and model-agnostic: `rollout_fn(model, start, actions)` and `cost_fn(latents, actions, goal)` passed as static jit args | Planner testable without the world model; any predictor variant P0–P3 plugs in unchanged |
| Claude writes the planner (`planning/`), with a guide in `docs/planning.md` (reverses the earlier "owner writes the planner") | Owner's request: planning is new to them; guidance on structure wanted |
| Hardware: NVIDIA RTX 4070 Laptop (8 GB VRAM) → `jax[cuda12]` | Owner's machine. 8 GB is ample for 64×64 obs and D=64; set `XLA_PYTHON_CLIENT_PREALLOCATE=false` (JAX otherwise grabs 75% of VRAM up front) and size batches to fit |
| Version control: git, initialised in repo root with `.gitignore` | Reproducibility; experiments and checkpoints excluded |
| Latent size D = 64 | Small enough to iterate fast; large enough for shell concentration (theory-notes §1) |
| Testing: pytest (+ `chex` assertions if useful) | Standard |
| Logging: local `metrics.jsonl` + matplotlib; W&B optional | No account needed; easy to analyse in R or pandas |
| Config: frozen dataclasses + tyro | Typed, minimal, no magic |
| Data generated on the fly from seeds; cached held-out eval set | Cheap env makes storage unnecessary |
| Actions: continuous 2D, [-1, 1]² | CEM/MPPI work naturally; smoother dynamics |
| Observations: 64×64 RGB pixels; GT logged separately | Pixels make SIGReg/representation learning non-trivial |
| Packaging: uv, `pyproject.toml`, `src/` layout, Python 3.12 | Fast, reproducible lockfile |
| Flax API: NNX | Flax's recommended API for new code; more Pythonic, closer to PyTorch |
| Environment implementation: pure JAX (jit/vmap/scan) | Generates data on GPU in seconds; no dataset files; one stack |
| JAX + Flax + Optax + Orbax | Owner's chosen stack |
| Custom environment ("key and door"), staged | Need known ground truth, controllable nuisance and memory demands |
| SIGReg as the only anti-collapse mechanism (no EMA teacher) by default | Matches LeJEPA; keeps the latent distribution the object of study |
| Ground truth used for evaluation only | It's self-supervised learning; using GT in losses would invalidate results |

## Open

(none — all Stage 0 decisions confirmed 2026-11-20)
