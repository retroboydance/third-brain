# Decisions

Newest first within each section. Each entry has the decision and the reason.

## Decided

| Decision | Reason |
|---|---|
| Owner writes the planner (`planning/cem.py`, `planning/mppi.py`) | Owner's choice; Claude provides stubs, interface spec and tests only |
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
