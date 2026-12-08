#!/bin/bash
# watch_vea.sh — live view of the VEA Slurm jobs: queue state, then tail every log.
#
# Usage (on the Isambard login node, from the repo root):
#   scripts/watch_vea.sh            # show the queue once, then tail -F all job logs
#   scripts/watch_vea.sh --queue    # just refresh `squeue --me` every 20s (no tailing)
#
# tail -F follows by name and retries, so logs that don't exist yet (jobs still
# PENDING) are picked up the moment their job starts writing. Ctrl-C to stop — it
# does NOT touch the jobs (cancel those with `scancel <jobid>` or `scancel -u $USER`).
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
command -v squeue >/dev/null || { echo "squeue not found — run this on the Isambard login node" >&2; exit 1; }

QFMT='%.10i %.16j %.2t %.10M %.11l %.4D %R'   # id, name, state, elapsed, limit, nodes, reason/nodelist
echo "=== your jobs ($(date -u +%H:%M:%SZ)) ===  PD=pending R=running CG=completing"
squeue --me -o "$QFMT"
echo

if [ "${1:-}" = "--queue" ]; then
  exec watch -n 20 "squeue --me -o '$QFMT'"
fi

# Driver logs live in logs/ (RL + eval); the real per-stage output is in $HOME.
LOGS=(logs/vea_rungs_*.log logs/vea_evalonly_*.log
      "$HOME"/vea_breadth_k*.log "$HOME"/vea_eval.log "$HOME"/vea_merge.log "$HOME"/vea_judge.log)
echo "=== tailing logs (Ctrl-C to stop; new logs appear as jobs start) ==="
tail -n 25 -F "${LOGS[@]}" 2>/dev/null
