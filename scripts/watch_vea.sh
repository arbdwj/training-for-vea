#!/bin/bash
# watch_vea.sh — live view of the VEA Slurm jobs: queue state, then tail every log.
#
# Usage (on the Isambard login node, from the repo root):
#   scripts/watch_vea.sh            # queue, then tail THIS launch's logs (logs/.vea_last_jobs)
#   scripts/watch_vea.sh 9171786 .. # tail only these job ids
#   scripts/watch_vea.sh --all      # tail every vea log in logs/ (includes old runs)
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

# Decide which driver logs to follow. The per-stage ~/vea_*.log files are reused
# (truncated) each run, so they're always current and we always include them.
STAGE_LOGS=("$HOME"/vea_breadth_k*.log "$HOME"/vea_eval.log "$HOME"/vea_merge.log "$HOME"/vea_judge.log)
JIDS=(); TAILN=0   # forward-only by default: the reused ~/vea_*.log hold the PREVIOUS run's
                   # content until a new job truncates them, so dumping their tail = stale noise.
if [ "${1:-}" = "--all" ]; then
  DRIVER=(logs/vea_rungs_*.log logs/vea_evalonly_*.log); TAILN=50
  echo "=== tailing ALL vea logs (old runs included) ==="
elif [ "$#" -gt 0 ]; then
  JIDS=("$@")
elif [ -s logs/.vea_last_jobs ]; then
  mapfile -t JIDS < logs/.vea_last_jobs
fi
if [ "${#JIDS[@]}" -gt 0 ]; then
  DRIVER=(); for j in "${JIDS[@]}"; do DRIVER+=("logs/vea_rungs_$j.log" "logs/vea_evalonly_$j.log"); done
  echo "=== tailing this launch: jobs ${JIDS[*]} (driver logs appear once a job starts) ==="
elif [ "${1:-}" != "--all" ]; then
  DRIVER=(logs/vea_rungs_*.log logs/vea_evalonly_*.log)
  echo "=== no logs/.vea_last_jobs — tailing ALL vea logs (old runs included) ==="
fi
echo "    (Ctrl-C stops watching; it does NOT cancel the jobs)"
# tail -F follows by name and retries, so not-yet-created driver logs are picked up on start,
# and a reused stage log is re-followed from 0 when its new job truncates it.
tail -n "$TAILN" -F "${DRIVER[@]}" "${STAGE_LOGS[@]}" 2>/dev/null
