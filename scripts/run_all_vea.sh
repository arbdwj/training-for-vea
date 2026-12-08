#!/bin/bash
# run_all_vea.sh — orchestrate the whole VEA experiment set in one go.
#
# Dispatches each YAML config by its model.source:
#   source: train       -> RL, ONE Slurm job per rung, via scripts/train.sh
#   source: pretrained  -> eval-only (no merge) via scripts/run_eval_only.sbatch
#
# A config whose header line reads "# STATUS: needs-code" is SKIPPED unless RUN_UNREADY=1,
# so a run that still needs code wiring can't be launched by accident.
#
# Usage (on the Isambard login node, from the repo root):
#   scripts/run_all_vea.sh                         # the default set below
#   scripts/run_all_vea.sh --watch                 # launch, then tail all logs live
#   scripts/run_all_vea.sh configs/a.yaml configs/b.yaml
#   RUN_UNREADY=1 scripts/run_all_vea.sh           # also submit needs-code configs
#   TIME=20:00:00  scripts/run_all_vea.sh          # per-rung walltime for the RL jobs (passed to train.sh)
#
# Default set: pre-RL baseline (eval-only) + breadth 600-step RL + the no-constraint control
# (skipped until wired). Monitor with  scripts/watch_vea.sh  (or  squeue --me).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
command -v sbatch >/dev/null || { echo "sbatch not found — run this on the Isambard login node, not locally" >&2; exit 1; }
mkdir -p logs

# Record THIS launch's job ids so watch_vea.sh tails only these, not old runs' logs.
JOBS_FILE="$ROOT/logs/.vea_last_jobs"; : > "$JOBS_FILE"
export VEA_JOBS_FILE="$JOBS_FILE"   # train.sh appends its per-rung ids here

WATCH=0; CONFIGS=()
for a in "$@"; do
  if [ "$a" = "--watch" ]; then WATCH=1; else CONFIGS+=("$a"); fi
done
DEFAULT=(configs/baseline_32b_preRL.yaml configs/breadth_32b_600.yaml configs/ifrl_free_600.yaml)
[ "${#CONFIGS[@]}" -gt 0 ] || CONFIGS=("${DEFAULT[@]}")

for cfg in "${CONFIGS[@]}"; do
  echo "──────── $cfg ────────"
  if [ ! -f "$cfg" ]; then echo "  !! not found — skipping"; continue; fi

  if grep -q '^# STATUS: needs-code' "$cfg" && [ "${RUN_UNREADY:-0}" != "1" ]; then
    echo "  ⏸  marked needs-code — skipping. Wire the TODOs in its header, then:"
    echo "       RUN_UNREADY=1 scripts/run_all_vea.sh $cfg"
    continue
  fi

  src="$(grep -m1 -E '^[[:space:]]*source:' "$cfg" | awk '{print $2}')"
  case "$src" in
    train)
      echo "  RL (source: train) -> scripts/train.sh  (one job per rung)"
      scripts/train.sh "$cfg" ;;
    pretrained)
      echo "  eval-only (source: pretrained) -> run_eval_only.sbatch"
      if JID=$(sbatch --parsable scripts/run_eval_only.sbatch "$cfg"); then
        echo "  -> job $JID   (log: logs/vea_evalonly_${JID}.log)"; echo "$JID" >> "$JOBS_FILE"
      else
        echo "  -> SUBMIT FAILED"
      fi ;;
    *)
      echo "  !! unrecognised model.source '$src' — skipping" ;;
  esac
done
echo "──────── all dispatched ────────"
if [ "$WATCH" = "1" ]; then
  echo "(--watch) handing off to scripts/watch_vea.sh ..."; sleep 2
  exec scripts/watch_vea.sh
else
  echo "monitor:  scripts/watch_vea.sh      (or  squeue --me)"
fi
