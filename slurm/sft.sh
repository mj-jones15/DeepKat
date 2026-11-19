#!/bin/bash
# -----------------------------------------------------------------------------
# Slurm Job Script: SFT Training (B1 SATB SFT)
# -----------------------------------------------------------------------------
# User Configuration Variables (fill in for your LCC cluster environment)
PARTITION="gpu"
ACCOUNT="your_account"
GPU_GRES="gpu:1"
TIME="04:00:00"

#SBATCH --job-name=deepkat_sft
#SBATCH --partition=${PARTITION}
#SBATCH --account=${ACCOUNT}
#SBATCH --gres=${GPU_GRES}
#SBATCH --time=${TIME}
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=outputs/slurm_sft_%j.log

# Offline environment settings (compute nodes may lack internet)
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTHONPATH=.

# Training parameters (configurable CLI options)
DTYPE="${DTYPE:-bfloat16}"
MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-4}"
GRAD_ACCUM_STEPS="${GRAD_ACCUM_STEPS:-4}"
EPOCHS="${EPOCHS:-1}"
LR="${LR:-2e-4}"
OUTPUT_DIR="outputs/checkpoints/sft_bach"

echo "=== Starting SFT Training on LCC ==="
echo "Host: $(hostname)"
echo "Date: $(date)"
echo "CUDA Available: $(python -c 'import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None")')"
echo "Dtype: ${DTYPE}, MicroBatch: ${MICRO_BATCH_SIZE}, GradAccum: ${GRAD_ACCUM_STEPS}"

# Resume from existing checkpoint if present
RESUME_ARG=""
if [ -d "${OUTPUT_DIR}" ] && [ -f "${OUTPUT_DIR}/adapter_model.safetensors" ]; then
    echo "Found existing checkpoint at ${OUTPUT_DIR}. Resuming..."
    RESUME_ARG="--resume_from_checkpoint ${OUTPUT_DIR}"
fi

python src/sft.py \
    --train \
    --dtype "${DTYPE}" \
    --micro_batch_size "${MICRO_BATCH_SIZE}" \
    --grad_accum_steps "${GRAD_ACCUM_STEPS}" \
    --epochs "${EPOCHS}" \
    --lr "${LR}" \
    ${RESUME_ARG}

echo "=== SFT Training Completed: $(date) ==="
