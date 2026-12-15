#!/bin/bash
# pull_rollouts.sh — rsync the grid's banked rollouts from the Isambard node to this Mac.
# Run this ON YOUR MAC (it SSHes to the node via your clifton host alias).
#
#   analysis/pull_rollouts.sh <ssh-host-alias>
#   e.g.  analysis/pull_rollouts.sh a6ab.aip2.isambard
#
# Find your alias with:  grep -iE 'Host .*isambard' ~/.ssh/config   (or `clifton ssh-config write` first)
# Pulls only rollout JSONL (the step_<N>/ tree), skips the big merged models + checkpoints.
set -euo pipefail
HOST="${1:?usage: pull_rollouts.sh <ssh-host-alias>}"
REMOTE="${REMOTE_DIR:-training-for-vea/runs/breadth_32b_600/rollouts/}"
LOCAL="$(cd "$(dirname "$0")/.." && pwd)/runs/breadth_32b_600/rollouts/"
mkdir -p "$LOCAL"
echo "pulling  $HOST:$REMOTE  ->  $LOCAL"
rsync -avz --prune-empty-dirs \
  --include='*/' --include='step_*/***' --exclude='*' \
  "$HOST:$REMOTE" "$LOCAL"
echo "--- local cells now present ---"
find "$LOCAL" -name '*.jsonl' ! -name '*.judged.jsonl' | sed -E 's#.*/(step_[0-9]+)/.*#\1#' | sort | uniq -c
echo "next:  OPENAI_API_KEY=... python analysis/judge_density.py   &&   python analysis/plot_vea_vs_step.py"
