#!/bin/bash
# -----------------------------------------------------------------------------
# Slurm Job Script: Warmup Training (B3/C3 Synthetic Format Warmup)
# -----------------------------------------------------------------------------
# User Configuration Variables (fill in for your LCC cluster environment)
PARTITION="gpu"
ACCOUNT="your_account"
GPU_GRES="gpu:1"
TIME="01:00:00"

#SBATCH --job-name=deepkat_warmup
#SBATCH --partition=${PARTITION}
#SBATCH --account=${ACCOUNT}
#SBATCH --gres=${GPU_GRES}
#SBATCH --time=${TIME}
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=outputs/slurm_warmup_%j.log

# Offline environment settings
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTHONPATH=.

# Training parameters
DTYPE="${DTYPE:-bfloat16}"
MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-4}"
GRAD_ACCUM_STEPS="${GRAD_ACCUM_STEPS:-4}"
EPOCHS="${EPOCHS:-1}"
LR="${LR:-2e-4}"
OUTPUT_DIR="outputs/checkpoints/warmup"

echo "=== Starting Warmup Training on LCC ==="
echo "Host: $(hostname)"
echo "CUDA Available: $(python -c 'import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None")')"

python src/warmup.py \
    --dtype "${DTYPE}" \
    --micro_batch_size "${MICRO_BATCH_SIZE}" \
    --grad_accum_steps "${GRAD_ACCUM_STEPS}" \
    --epochs "${EPOCHS}" \
    --lr "${LR}" \
    --output_dir "${OUTPUT_DIR}"

echo "=== Warmup Training Completed: $(date) ==="
