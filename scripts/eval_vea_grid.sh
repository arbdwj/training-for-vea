#!/bin/bash
# eval_vea_grid.sh — submit (and watch) a grid of VEA eval+judge jobs over a
# training-step × constraint-rung grid, for the "VEA density vs training step,
# one line per k" figure.
#
# Each (k, step) cell is ONE submission of scripts/run_eval_judge.sbatch with
# ONLY_K=<k> STEP=<step>: merge that rung's LoRA checkpoint at step_<step> ->
# generate rollouts -> bank them (judge self-skips on-node; we judge off-node).
# Jobs serialize on the single 4×GPU node, so the grid drains one cell at a time.
#
# USAGE
#   scripts/eval_vea_grid.sh submit            # submit the grid, record job ids, then watch
#   scripts/eval_vea_grid.sh watch             # (re)attach the progress bar to a running grid
#   scripts/eval_vea_grid.sh submit --no-watch # submit only, don't block
#   scripts/eval_vea_grid.sh status            # one-shot status line, no loop
#   scripts/eval_vea_grid.sh cancel            # scancel every job in the current grid
#
# CONFIGURE (env or flags; defaults = the uniform ×6 grid, rungs 1/3/5)
#   KS="1 3 5"  STEPS="100 200 300 400 500 600"  CONFIG=configs/breadth_32b_600.yaml
#   scripts/eval_vea_grid.sh submit --ks "1 3 5" --steps "50 100 200 400 600"
#
# The job-id ledger lives in runs/<name>/eval_grid.jobs — watch/status/cancel read it,
# so you can Ctrl-C the progress bar anytime (jobs keep running) and re-attach later.
set -uo pipefail
cd "$(cd "$(dirname "$0")/.." && pwd)"

CONFIG="${CONFIG:-configs/breadth_32b_600.yaml}"
KS="${KS:-1 3 5}"
STEPS="${STEPS:-100 200 300 400 500 600}"
SBATCH_SCRIPT="scripts/run_eval_judge.sbatch"
# Per-cell wall. A cell takes ~25 min, so a short wall (vs the sbatch 24h default)
# lets the backfill scheduler slot cells into gaps before reservations -> they start
# much sooner. Override with TIME_LIMIT=HH:MM:SS if a cell ever needs longer.
TIME_LIMIT="${TIME_LIMIT:-02:00:00}"
# GPUs per cell. Eval-only needs only enough to hold the 32B (fits on 1, comfy on 2);
# a smaller request backfills onto partially-free (mix) nodes instead of waiting for a
# whole free node. MUST match eval.backend.tensor_parallel in $CONFIG (default: 2).
GPUS="${GPUS:-2}"
# CPUs per cell. The sbatch asks for 64 (~a whole GH200 node's cores), which blocks
# backfill onto partially-used nodes even at 2 GPUs. Eval needs far fewer; 16 lets a
# cell slot in wherever 2 GPUs + 16 cores are free. Override with CPUS=.
CPUS="${CPUS:-16}"
POLL="${POLL:-60}"                 # seconds between progress refreshes
WATCH=1
CMD="${1:-submit}"; shift || true

# ---- arg parsing ----------------------------------------------------------------------
while [ $# -gt 0 ]; do
  case "$1" in
    --ks)      KS="$2"; shift 2;;
    --steps)   STEPS="$2"; shift 2;;
    --config)  CONFIG="$2"; shift 2;;
    --poll)    POLL="$2"; shift 2;;
    --no-watch) WATCH=0; shift;;
    *) echo "unknown arg: $1" >&2; exit 2;;
  esac
done

RUN_NAME="$(basename "${CONFIG%.yaml}")"
LEDGER="runs/${RUN_NAME}/eval_grid.jobs"
mkdir -p "runs/${RUN_NAME}"

# ---- helpers --------------------------------------------------------------------------
bar() {  # $1=done $2=total -> "[####------] 40%"
  local done=$1 total=$2 width=28 fill
  [ "$total" -eq 0 ] && total=1
  fill=$(( done * width / total ))
  printf '['
  printf '%0.s#' $(seq 1 "$fill") 2>/dev/null
  printf '%0.s-' $(seq 1 $(( width - fill ))) 2>/dev/null
  printf '] %d%%' $(( done * 100 / total ))
}

states_of() {  # echo "<jobid> <STATE>" per job in the ledger, via sacct
  local ids; ids=$(awk '{print $1}' "$LEDGER" | paste -sd, -)
  [ -z "$ids" ] && return
  sacct -X -n -P -j "$ids" -o JobID,State 2>/dev/null | sed 's/|/ /'
}

render() {  # one progress frame; returns 0 while work remains, 1 when all terminal
  local done=0 run=0 pend=0 fail=0 total; total=$(wc -l < "$LEDGER" | tr -d ' ')
  local st
  while read -r _id st; do
    case "$st" in
      COMPLETED) done=$((done+1));;
      RUNNING)   run=$((run+1));;
      PENDING)   pend=$((pend+1));;
      FAILED|CANCELLED*|TIMEOUT|OUT_OF_MEMORY|NODE_FAIL|BOOT_FAIL|DEADLINE) fail=$((fail+1));;
      *)         pend=$((pend+1));;   # unknown/just-submitted -> treat as pending
    esac
  done < <(states_of)
  local finished=$(( done + fail )) rollouts
  rollouts=$(find "runs/${RUN_NAME}/rollouts" -name '*.jsonl' 2>/dev/null | wc -l | tr -d ' ')
  printf '\r\033[K%s  %d/%d cells  (run %d, pend %d, fail %d)  rollout files: %s' \
    "$(bar "$finished" "$total")" "$finished" "$total" "$run" "$pend" "$fail" "$rollouts"
  [ "$finished" -ge "$total" ] && return 1 || return 0
}

watch_loop() {
  [ -s "$LEDGER" ] || { echo "no grid ledger at $LEDGER — run 'submit' first"; exit 1; }
  echo "watching $(wc -l < "$LEDGER" | tr -d ' ') cells  (config $CONFIG, poll ${POLL}s) — Ctrl-C to detach, jobs keep running"
  while render; do sleep "$POLL"; done
  render; echo; echo "grid finished — judge off-node next (pull rollouts to the Mac)."
}

# ---- commands -------------------------------------------------------------------------
case "$CMD" in
  submit)
    : > "$LEDGER"
    n=0
    for K in $KS; do for S in $STEPS; do
      out=$(ONLY_K="$K" STEP="$S" sbatch --time="$TIME_LIMIT" --gpus="$GPUS" --cpus-per-task="$CPUS" "$SBATCH_SCRIPT" "$CONFIG" 2>&1)
      jid=$(echo "$out" | grep -oE '[0-9]+' | tail -1)
      if [ -n "$jid" ]; then echo "$jid k=$K step=$S" >> "$LEDGER"; n=$((n+1));
        printf '  submitted  k=%s step=%-4s  job %s\n' "$K" "$S" "$jid"
      else echo "  !! submit FAILED k=$K step=$S: $out"; fi
    done; done
    echo "submitted $n cells -> $LEDGER"
    [ "$WATCH" -eq 1 ] && watch_loop || echo "watch later: scripts/eval_vea_grid.sh watch"
    ;;
  watch)  watch_loop;;
  status) [ -s "$LEDGER" ] || { echo "no grid ledger at $LEDGER"; exit 1; }; render; echo;;
  cancel)
    [ -s "$LEDGER" ] || { echo "no grid ledger at $LEDGER"; exit 1; }
    ids=$(awk '{print $1}' "$LEDGER" | paste -sd' ' -)
    echo "scancel $ids"; scancel $ids && echo "cancelled $(wc -l < "$LEDGER" | tr -d ' ') cells";;
  *) echo "usage: $0 {submit|watch|status|cancel} [--ks '1 3 5'] [--steps '100 200 ...'] [--config ...] [--no-watch] [--poll 60]"; exit 2;;
esac
