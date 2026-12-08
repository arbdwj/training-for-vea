#!/bin/bash
# train.sh — submit a VEA training run described by a YAML config.
#
# Submits ONE Slurm job PER rung (k) so each stays under the 24h partition cap:
# a 500-step rung is ~16-17h, but three sequential rungs in a single job (~50h)
# would be killed. One-job-per-rung also means a rung that dies can't cascade,
# and rungs run in parallel when nodes are free.
#
# Each rung reuses the hardened launcher scripts/run_breadth_rungs.sbatch
# (venv/CUDA/Ray/ulimit setup, HF offline, per-rung process isolation).
#
# Usage (run from the repo root, on the login node):
#   scripts/train.sh <config.yaml> [rungs]
#   scripts/train.sh configs/breadth_32b_500.yaml            # rungs auto-read from the config's filter.k
#   scripts/train.sh configs/breadth_32b_500.yaml "1 3 5"    # rungs explicit
#   RUN_K="3 5"      scripts/train.sh configs/breadth_32b_500.yaml
#   TIME=20:00:00    scripts/train.sh configs/breadth_32b_500.yaml   # override per-job walltime
#
# Jobs are named vea-k<K>; driver log logs/vea_rungs_<jobid>.log, per-rung ~/vea_breadth_k<K>.log.
# Monitor:  squeue --me        Progress of a rung:  tail -f ~/vea_breadth_k<K>.log
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"

CONFIG="${1:?usage: scripts/train.sh <config.yaml> [rungs]}"
[ -f "$CONFIG" ] || { echo "config not found: $CONFIG" >&2; exit 1; }

# rungs: positional arg 2, else $RUN_K, else parse the FIRST 'k: [...]' (model.dataset.filter) from the config
RUNGS="${2:-${RUN_K:-}}"
if [ -z "$RUNGS" ]; then
  RUNGS=$(grep -m1 -oE 'k:[[:space:]]*\[[0-9,[:space:]]+\]' "$CONFIG" | grep -oE '[0-9]+' | tr '\n' ' ')
fi
RUNGS="$(echo "$RUNGS" | xargs)"   # trim
[ -n "$RUNGS" ] || { echo "no rungs given and none parsed from $CONFIG — pass them: scripts/train.sh $CONFIG \"1 3 5\"" >&2; exit 1; }

TIME="${TIME:-24:00:00}"
command -v sbatch >/dev/null || { echo "sbatch not found — run this on the Isambard login node, not locally" >&2; exit 1; }

mkdir -p logs
echo "config=$CONFIG  rungs=[$RUNGS]  walltime=$TIME  (one job per rung)"
for K in $RUNGS; do
  if JID=$(CONFIG="$CONFIG" sbatch --parsable --time="$TIME" --job-name="vea-k$K" \
           scripts/run_breadth_rungs.sbatch "$K"); then
    echo "  k=$K -> job $JID   (log: logs/vea_rungs_${JID}.log)"
    [ -n "${VEA_JOBS_FILE:-}" ] && echo "$JID" >> "$VEA_JOBS_FILE"
  else
    echo "  k=$K -> SUBMIT FAILED (try a lower --time, e.g. TIME=20:00:00)"
  fi
done
echo "watch the queue:  squeue --me"
