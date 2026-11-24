#!/usr/bin/env bash
# Bring results and weights published by scripts/publish_run.sh onto this machine.
#   bash scripts/fetch_weights.sh weights-<date> [run-name-pattern]
# Results: merged from origin/results/spark into the current branch (only adds experiments/ files).
# Weights: every <run>.tar.gz asset of the release (or those matching the pattern) unpacked into experiments/<run>/.
set -eu
cd "$(dirname "$0")/.."
TAG=${1:?usage: $0 weights-<date> [pattern]}
PAT=${2:-*}
git fetch -q origin results/spark && git merge --no-edit origin/results/spark
TMP=$(mktemp -d)
gh release download "$TAG" --pattern "$PAT.tar.gz" --dir "$TMP"
for f in "$TMP"/*.tar.gz; do
  NAME=$(basename "$f" .tar.gz)
  mkdir -p "experiments/$NAME"
  tar -xzf "$f" -C "experiments/$NAME"
  echo "unpacked $NAME"
done
rm -rf "$TMP"
