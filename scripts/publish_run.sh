#!/usr/bin/env bash
# Publish finished runs from this machine (e.g. the DGX Spark) to GitHub.
#   results (small files: config, metrics, README, eval, plots) -> committed and pushed to branch results/spark
#   weights (the run's checkpoint/ and head/ folders)            -> <run>.tar.gz on the GitHub Release "weights-<date>"
#
#   bash scripts/publish_run.sh experiments/<run> [experiments/<run> ...]
#
# Needs a GitHub remote "origin" and `gh auth login` (once). The results branch lives in a separate git worktree
# (../third-brain-results), so the working tree you train from is never switched or touched. Never fails the
# caller: problems go to publish.log, and the same command can be rerun later (uploads overwrite, commits skip
# when nothing changed).
set -u
cd "$(dirname "$0")/.."
REPO_ROOT=$(pwd)
BRANCH="${PUBLISH_BRANCH:-results/spark}"
TAG="${PUBLISH_TAG:-weights-$(date +%Y-%m-%d)}"
WT="${PUBLISH_WORKTREE:-$REPO_ROOT/../third-brain-results}"
LOG="$REPO_ROOT/publish.log"
log() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }

[ $# -ge 1 ] || { echo "usage: $0 experiments/<run> [...]"; exit 0; }

# the results worktree (created once; based on the current commit so the branch merges cleanly into main)
if [ ! -d "$WT/.git" ] && [ ! -f "$WT/.git" ]; then
  git fetch -q origin "$BRANCH" 2>/dev/null && git worktree add -q "$WT" "origin/$BRANCH" -B "$BRANCH" \
    || git worktree add -q "$WT" -b "$BRANCH" HEAD \
    || { log "ERROR: could not create worktree $WT"; exit 0; }
fi

for RUN in "$@"; do
  RUN=${RUN%/}
  [ -d "$RUN" ] || { log "ERROR: no run folder $RUN"; continue; }
  NAME=$(basename "$RUN")
  # 1. results -> branch
  mkdir -p "$WT/experiments/$NAME"
  for f in config.json metrics.jsonl README.md eval.json summary.json recon_probe.json; do
    [ -f "$RUN/$f" ] && cp "$RUN/$f" "$WT/experiments/$NAME/"
  done
  find "$RUN" -maxdepth 1 -name '*.png' -exec cp {} "$WT/experiments/$NAME/" \;
  ( cd "$WT" && git add "experiments/$NAME" \
      && { git diff --cached --quiet || git commit -q -m "Results: $NAME (from $(hostname))"; } \
      && git push -q origin "$BRANCH" ) \
    && log "results pushed: $NAME -> $BRANCH" || log "ERROR: pushing results of $NAME failed (rerun this script later)"
  # 2. weights -> release asset
  PARTS=$(cd "$RUN" && ls -d checkpoint head 2>/dev/null | tr '\n' ' ')
  if [ -n "$PARTS" ]; then
    TAR="/tmp/$NAME.tar.gz"
    tar -czf "$TAR" -C "$RUN" $PARTS \
      && { gh release view "$TAG" >/dev/null 2>&1 \
           || gh release create "$TAG" --title "$TAG" --notes "Checkpoints from $(hostname); unpack with scripts/fetch_weights.sh $TAG" >/dev/null; } \
      && gh release upload "$TAG" "$TAR" --clobber >/dev/null \
      && log "weights uploaded: $NAME.tar.gz -> release $TAG ($(du -h "$TAR" | cut -f1))" \
      || log "ERROR: uploading weights of $NAME failed (rerun this script later)"
    rm -f "$TAR"
  fi
done
