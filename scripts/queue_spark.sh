#!/usr/bin/env bash
# The seed runs on the DGX Spark, in parallel (128 GB unified memory; a grid world model needs ≈ 2.5 GiB),
# each published to GitHub when it finishes (scripts/publish_run.sh).
#   bash scripts/queue_spark.sh            (logs: logs/<job>.log; publishing: publish.log)
set -u
cd "$(dirname "$0")/.."
mkdir -p logs
export XLA_PYTHON_CLIENT_PREALLOCATE=false  # several JAX processes share the GPU: allocate on demand
# run `uv sync --no-group gpu --group gpu13` once first (docs/spark.md); --no-sync keeps the parallel jobs from re-syncing

run_and_publish() {
  local job=$1; shift
  echo "$(date '+%T') start $job"
  uv run --no-sync python "$@" > "logs/$job.log" 2>&1
  local dir
  dir=$(grep -o '^-> .*' "logs/$job.log" | tail -1 | cut -c4-)
  if [ -n "$dir" ]; then bash scripts/publish_run.sh "$dir"; else echo "$(date '+%T') $job: no run folder (see logs/$job.log)" | tee -a publish.log; fi
  echo "$(date '+%T') done $job"
}

for s in 1 2; do
  run_and_publish "grid-p0-s$s" scripts/grid_world_model.py --seed "$s" &
  run_and_publish "grid-p3-s$s" scripts/grid_world_model.py --dynamics vp --seed "$s" &
done
wait
echo "all done"
