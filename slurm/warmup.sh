#!/bin/bash
# Format warmup on ~300 synthetic examples (start point for B3/C3):  sbatch slurm/warmup.sh
#   RUN_NAME=warmup_v2 EPOCHS=20 sbatch slurm/warmup.sh  -> outputs/checkpoints/warmup_v2, log outputs/warmup_v2/
#SBATCH --job-name=deepkat_warmup
#SBATCH --partition=A2V80_ICE56M256_L
#SBATCH --account=gel_rhu285_f26cs667
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=outputs/slurm/%x_%j.log
cd "${SLURM_SUBMIT_DIR:-.}"   # submit from the repo root ($SCRATCH/DeepKat); outputs/ lives there
VENV="${VENV:-$SCRATCH/venvs/satb312}"
MODEL_PATH="${MODEL_PATH:-$SCRATCH/models/Qwen3-0.6B-Base}"
source "$VENV/bin/activate"
set -euo pipefail
# The code loads models/Qwen3-0.6B-Base; point that link at MODEL_PATH.
mkdir -p models && ln -sfn "$MODEL_PATH" models/Qwen3-0.6B-Base
test -f models/Qwen3-0.6B-Base/config.json || { echo "model not found at $MODEL_PATH"; exit 1; }
export PYTHONPATH=. HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

RUN_NAME="${RUN_NAME:-warmup}"
EPOCHS="${EPOCHS:-1}"
MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-8}"
GRAD_ACCUM_STEPS="${GRAD_ACCUM_STEPS:-2}"
LR="${LR:-2e-4}"

echo "host $(hostname)  date $(date)  job ${SLURM_JOB_ID:-local}"
python src/warmup.py --epochs "${EPOCHS}" --micro_batch_size "${MICRO_BATCH_SIZE}" \
    --grad_accum_steps "${GRAD_ACCUM_STEPS}" --lr "${LR}" --output_dir "outputs/checkpoints/${RUN_NAME}" --log_dir "outputs/${RUN_NAME}"
echo "done $(date)"
