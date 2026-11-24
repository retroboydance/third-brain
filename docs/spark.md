# Running on the DGX Spark

The Spark (GB10: Blackwell GPU sm_121 + 20-core ARM CPU, 128 GB unified memory, CUDA 13) trains the grid
world models in parallel and publishes results and weights to GitHub (decisions.md, 2026-11-24).

## Once: put the repo on GitHub (on the laptop)

If `git remote -v` shows nothing yet:

```bash
gh auth login                                   # once per machine
gh repo create third-brain --private --source . --push
```

Large files stay out of git as before (`.gitignore`); checkpoints travel as release assets, not commits.

## Once: set up the Spark

```bash
git clone https://github.com/<you>/third-brain.git && cd third-brain
gh auth login                                   # lets the Spark push results and upload weights
uv sync --no-group gpu --group gpu13            # JAX built for CUDA 13 on ARM (the default `gpu` group is CUDA 12)
uv run --no-sync python -c "import jax; print(jax.devices()); jax.print_environment_info()"   # must list a CUDA device
uv run --no-sync pytest -q                      # the test suite
```

If JAX lists only `CpuDevice`, the JAX and CUDA versions don't match (NVIDIA's troubleshooting: reinstall JAX with
CUDA support). NVIDIA's DGX Spark JAX playbook (build.nvidia.com/spark/jax) is the fallback (a Docker container).

**Time one step before trusting estimates:** `uv run --no-sync python scripts/grid_world_model.py --steps 200 --log-every 100`
prints seconds per step; the laptop's RTX 4070 does ≈ 0.44 (grid-P0) and 0.57 (grid-P3) s/step.

## Each time: run and publish

```bash
git pull
bash scripts/queue_spark.sh        # seeds 1–2 of grid-P0 and grid-P3, all four in parallel
```

Every run, when it finishes, is published by `scripts/publish_run.sh`:
- results (config, metrics, README, eval, plots) → committed and pushed to the branch `results/spark`
  (from a separate worktree, `../third-brain-results`, so the training checkout is never switched);
- weights (`checkpoint/`, `head/`) → `<run>.tar.gz` on the GitHub Release `weights-<date>`.

Problems (network, auth) are logged to `publish.log`, never stop the queue; rerun
`bash scripts/publish_run.sh experiments/<run>` to retry. Training logs: `logs/<job>.log`.

## On the laptop: fetch

```bash
bash scripts/fetch_weights.sh weights-<date>          # merges results/spark, unpacks every run's weights into experiments/
bash scripts/fetch_weights.sh weights-<date> '*vp*'   # only runs matching a pattern
```
