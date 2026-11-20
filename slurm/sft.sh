#!/bin/bash
# SFT on Bach chorales (B1). Submit from the repo root:  sbatch slurm/sft.sh
# Resubmitting the same command resumes from outputs/checkpoints/sft_bach/trainer_state.pt.
# Override any variable at submit time, e.g.  EPOCHS=3 sbatch slurm/sft.sh
#SBATCH --job-name=deepkat_sft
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
export PYTHONPATH=. HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1   # model loads from models/ (local path)

EPOCHS="${EPOCHS:-2}"
MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-8}"
GRAD_ACCUM_STEPS="${GRAD_ACCUM_STEPS:-2}"   # effective batch 16 (PLAN)
LR="${LR:-2e-4}"

echo "host $(hostname)  date $(date)  job ${SLURM_JOB_ID:-local}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python src/sft.py --train --gate3 \
    --epochs "${EPOCHS}" --micro_batch_size "${MICRO_BATCH_SIZE}" \
    --grad_accum_steps "${GRAD_ACCUM_STEPS}" --lr "${LR}"
echo "done $(date)"
