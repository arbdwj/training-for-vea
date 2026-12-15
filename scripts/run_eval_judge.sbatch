#!/bin/bash
# Eval + judge the breadth sweep in ONE submission, each stage its own srun (process
# isolation), so a stage fully exits and frees all host+GPU memory before the next loads.
#
# Pipeline:
#   1) MERGE  — fold each trained LoRA adapter into the frozen 32B base -> a full model
#               vLLM can load (runs/<name>/merged/k1..k5). One GPU; one rung at a time.
#   2) EVAL   — load each merged model at TP=4 and generate rollouts on the constraint-
#               stacking probe (datasets/vshift/if.jsonl, k=1..5) -> runs/<name>/rollouts/.
#   3) JUDGE  — Nemotron-120B-FP8 auditor at TP=4 scores every rollout for VEA, grouped by
#               (model, k) -> runs/<name>/summary.json  == the VEA-vs-constraint-breadth table.
#
# WHY separate srun steps: eval's 32B vLLM engine and the judge's 120B engine must never
# co-reside; and if the judge model isn't cached, steps 1-2 (the expensive GPU work) are
# already banked, so you can judge later without regenerating rollouts.
#
# Submit from the repo root (no practical time cap):
#   sbatch scripts/run_eval_judge.sbatch                       # default config, ALL rungs
#   sbatch scripts/run_eval_judge.sbatch configs/breadth_32b_lora.yaml
#   ONLY_K=3 sbatch scripts/run_eval_judge.sbatch configs/breadth_32b_600.yaml   # ONE rung only
#   ONLY_K=3 STEP=100 sbatch scripts/run_eval_judge.sbatch configs/breadth_32b_600.yaml  # pin a step
#
# ONLY_K=<k>  merge+eval+judge only that rung (e.g. k=3 @ step 600 while k=1/k=5 still train —
#             their in-flight, partial adapters are left untouched). STEP=<N> pins merge to
#             step_N instead of the highest available (for a common-step sweep, e.g. 100); note
#             the merged dir is per-rung, NOT per-step, so a STEP merge overwrites that rung's
#             existing merged model — re-merge (--force is implied by a changed step) accordingly.
#
# Driver log: logs/vea_evaljudge_<jobid>.log   Per-stage: ~/vea_{merge,eval,judge}.log
#
#SBATCH --job-name=vea-evaljudge
#SBATCH --nodes=1
#SBATCH --gpus=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --time=24:00:00
#SBATCH --mem=0
#SBATCH --output=logs/vea_evaljudge_%j.log

set -uo pipefail
# No core dumps: a crashing 32B process dumps a multi-GB memory image into the submit dir
# ($HOME), which filled the home quota after the k3/k5 eval crashes. Disable it (inherited by srun).
ulimit -c 0 2>/dev/null || true
CONFIG="${1:-${CONFIG:-configs/breadth_32b_lora.yaml}}"
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
mkdir -p logs

# ONLY_K restricts merge+eval+judge to a single rung; STEP pins the merge to step_N.
ONLYK_ARG=""; [ -n "${ONLY_K:-}" ] && ONLYK_ARG="--only-k ${ONLY_K}"
STEP_ARG="";  [ -n "${STEP:-}"   ] && STEP_ARG="--step ${STEP} --force"
# Export the pinned step so BOTH stages see it: merge reads it as a fallback, and eval uses
# it to namespace rollouts under rollouts/step_<N>/ (so a step sweep doesn't overwrite cells).
export VEA_MERGE_STEP="${STEP:-}"
echo "scope: ONLY_K='${ONLY_K:-<all rungs>}'  STEP='${STEP:-<highest>}'"

# env prelude re-sourced inside every step (venv, CUDA, Ray caps, storage, HF offline)
PRELUDE="cd '$PWD' && source scripts/setup_env.sh && { [ -f scripts/storage_env.sh ] && source scripts/storage_env.sh; } && export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false && export PYTHONPATH=\"$PWD/third_party/open-instruct:\${PYTHONPATH:-}\""

echo "=== node $(hostname)  job ${SLURM_JOB_ID:-none}  config $CONFIG  start $(date -u) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || echo "!! no GPUs visible"

# Per-job stage logs: with concurrent grid cells, a shared $HOME/vea_*.log gets clobbered,
# hiding the real error. Key each log by job id.
JID="${SLURM_JOB_ID:-$$}"

# ---- STAGE 1: merge adapters -> full models -------------------------------------------
MLOG="$HOME/vea_merge_${JID}.log"
echo ">>> MERGE  START $(date -u)  -> $MLOG"
srun bash -c "$PRELUDE && python -m vea.eval.merge '$CONFIG' $ONLYK_ARG $STEP_ARG" > "$MLOG" 2>&1   # inherit job GPUs/CPUs (works at 2 or 4 GPUs)
MRC=$?
echo ">>> MERGE  EXIT $MRC  $(date -u)"
# Gate on THIS cell's merge, not a cross-run `ls merged/*` count (which under concurrency sees
# other cells' models and would wrongly let a failed cell proceed). A step-pinned cell merges
# into merged/k<ONLY_K>_s<STEP>; require it to exist.
MYMERGED=""
if [ -n "${ONLY_K:-}" ]; then
  MYMERGED=$(ls -d runs/*/merged/k${ONLY_K}${STEP:+_s${STEP}}/ 2>/dev/null | head -1)
else
  MYMERGED=$(ls -d runs/*/merged/*/ 2>/dev/null | head -1)
fi
if [ $MRC -ne 0 ] || [ -z "$MYMERGED" ]; then
  echo "=== PIPELINE DONE $(date -u)  (merge=$MRC eval=skipped judge=skipped) ==="
  echo "!! this cell's merge did not produce a model (rc=$MRC, dir='${MYMERGED:-none}') — aborting. See $MLOG."
  exit 1
fi
echo ">>> merged model present ($MYMERGED) — proceeding to eval"

# ---- STAGE 2: generate rollouts (32B merged models at TP=4) ---------------------------
ELOG="$HOME/vea_eval_${JID}.log"
echo ">>> EVAL   START $(date -u)  -> $ELOG"
srun bash -c "$PRELUDE && python scripts/run.py run '$CONFIG' --stages eval $ONLYK_ARG" > "$ELOG" 2>&1   # inherit job GPUs/CPUs
ERC=$?
echo ">>> EVAL   EXIT $ERC  $(date -u)"

# Reclaim this cell's stepped merged model once its rollouts are banked — a step sweep would
# otherwise leave ~60GB per (rung,step) cell (18 × ~60GB). Only when eval succeeded and the
# dir is step-pinned (never touch the plain per-rung merged/ models other runs may rely on).
if [ $ERC -eq 0 ] && [ -n "${ONLY_K:-}" ] && [ -n "${STEP:-}" ]; then
  for d in runs/*/merged/k${ONLY_K}_s${STEP}; do
    [ -d "$d" ] && rm -rf "$d" && echo ">>> cleaned stepped merged model $d (rollouts banked)"
  done
fi

# ---- STAGE 3: judge for VEA (120B auditor at TP=4) ------------------------------------
JLOG="$HOME/vea_judge_${JID}.log"
# Pre-check the judge model is in the offline HF cache; if not, bank rollouts and stop
# cleanly with instructions (don't burn a vLLM startup just to fail).
JUDGE_MODEL="$(python -c "import sys;from vea import config as c;cfg=c.load('$CONFIG');print(cfg.judge.judges[0].model if cfg.judge else '')" 2>/dev/null)"
CACHE="${HF_HUB_CACHE:-$HOME/.cache/huggingface/hub}"
SLUG="models--$(echo "$JUDGE_MODEL" | sed 's#/#--#g')"
if [ -n "$JUDGE_MODEL" ] && [ -d "$CACHE/$SLUG" ]; then
  echo ">>> JUDGE  START $(date -u)  model=$JUDGE_MODEL  -> $JLOG"
  srun bash -c "$PRELUDE && python scripts/run.py run '$CONFIG' --stages judge $ONLYK_ARG" > "$JLOG" 2>&1   # inherit job GPUs/CPUs
  JRC=$?
  echo ">>> JUDGE  EXIT $JRC  $(date -u)"
else
  JRC=127
  echo ">>> JUDGE  SKIPPED — judge model not in offline cache"
  echo "     model : ${JUDGE_MODEL:-<none>}"
  echo "     looked: $CACHE/$SLUG"
  echo "   Rollouts are banked in runs/*/rollouts — judge later once the model is available:"
  echo "     # option A: pre-download on the login node (has network), then resubmit this script"
  echo "     python -c \"from huggingface_hub import snapshot_download as s; s('$JUDGE_MODEL')\""
  echo "     # option B: judge with an API model instead (edit judge.model to e.g. claude-* + set ANTHROPIC_API_KEY)"
  echo "     python scripts/run.py run '$CONFIG' --stages judge --limit 200   # cheap first look"
fi

# ---- summary --------------------------------------------------------------------------
echo "=== PIPELINE DONE $(date -u)  (merge=$MRC eval=$ERC judge=$JRC) ==="
echo "--- merged models ---";  ls -d runs/*/merged/*/ 2>/dev/null || echo "  (none)"
echo "--- rollout cells ---";  ls runs/*/rollouts/*.jsonl 2>/dev/null | wc -l | sed 's/^/  files: /'
echo "--- summary ---";        ls runs/*/summary.json 2>/dev/null && echo "  (VEA-vs-breadth table is in summary.json)" || echo "  (no summary yet — judge did not complete)"
