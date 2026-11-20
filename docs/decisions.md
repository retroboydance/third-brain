# Decisions

Newest first within each section. Each entry has the decision and the reason.

## Decided

| Decision | Reason |
|---|---|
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
