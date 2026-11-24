#!/usr/bin/env bash
# Seeds 1 and 2 of grid-P0 and grid-P3 (§14), one after another (≈ 2.5–3 h each, ≈ 11 h in total).
# Same held-out evaluation episodes for every run, so the final evaluations compare directly.
#   bash scripts/queue_seeds.sh          (log: ~/third-brain/run_seeds.log)
set -e
cd "$(dirname "$0")/.."
for s in 1 2; do
  uv run python scripts/grid_world_model.py --seed "$s" 2>&1 | tee -a run_seeds.log
  uv run python scripts/grid_world_model.py --dynamics vp --seed "$s" 2>&1 | tee -a run_seeds.log
done
