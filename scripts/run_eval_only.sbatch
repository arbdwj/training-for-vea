#!/bin/bash
# Eval-only launcher for configs with NO training (source: pretrained) — e.g. the pre-RL
# baseline. Skips the merge stage (merge.py hard-exits on a non-train config, and there is no
# adapter to merge) and generates rollouts straight from the HF checkpoint. Judge OFF-NODE on
# the Mac afterwards, same as the RL runs.
#
#   sbatch scripts/run_eval_only.sbatch configs/baseline_32b_preRL.yaml
#
#SBATCH --job-name=vea-evalonly
#SBATCH --nodes=1
#SBATCH --gpus=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --time=24:00:00
#SBATCH --mem=0
#SBATCH --output=logs/vea_evalonly_%j.log

set -uo pipefail
CONFIG="${1:-${CONFIG:?usage: sbatch scripts/run_eval_only.sbatch <config.yaml>}}"
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
mkdir -p logs

# Same env prelude as run_eval_judge.sbatch (venv, CUDA, Ray caps, storage, HF offline).
PRELUDE="cd '$PWD' && source scripts/setup_env.sh && { [ -f scripts/storage_env.sh ] && source scripts/storage_env.sh; } && export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false && export PYTHONPATH=\"$PWD/third_party/open-instruct:\${PYTHONPATH:-}\""

echo "=== node $(hostname)  job ${SLURM_JOB_ID:-none}  config $CONFIG  (EVAL-ONLY, no merge)  start $(date -u) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || echo "!! no GPUs visible"

ELOG="$HOME/vea_eval.log"
echo ">>> EVAL  START $(date -u)  -> $ELOG"
srun bash -c "$PRELUDE && python scripts/run.py run '$CONFIG' --stages eval" > "$ELOG" 2>&1   # inherit job GPUs/CPUs
ERC=$?
echo ">>> EVAL  EXIT $ERC  $(date -u)"
echo "=== DONE $(date -u) — rollouts banked under the config's output_dir/rollouts; judge OFF-NODE on the Mac. ==="
