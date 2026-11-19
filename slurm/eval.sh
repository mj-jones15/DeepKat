#!/bin/bash
# -----------------------------------------------------------------------------
# Slurm Job Script: Evaluation on Held-Out Test Melodies
# -----------------------------------------------------------------------------
# User Configuration Variables (fill in for your LCC cluster environment)
PARTITION="gpu"
ACCOUNT="your_account"
GPU_GRES="gpu:1"
TIME="01:00:00"

#SBATCH --job-name=deepkat_eval
#SBATCH --partition=${PARTITION}
#SBATCH --account=${ACCOUNT}
#SBATCH --gres=${GPU_GRES}
#SBATCH --time=${TIME}
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=outputs/slurm_eval_%j.log

# Offline environment settings
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTHONPATH=.

CHECKPOINT="${CHECKPOINT:-outputs/checkpoints/sft_bach}"
SPLIT="${SPLIT:-test}"  # "test" or "essen"
DTYPE="${DTYPE:-bfloat16}"
TEMPERATURE="${TEMPERATURE:-0.7}"

echo "=== Starting Evaluation on LCC ==="
echo "Checkpoint: ${CHECKPOINT}"
echo "Split: ${SPLIT}, Dtype: ${DTYPE}, Temp: ${TEMPERATURE}"

CHECKPOINT_ARG=""
if [ -n "${CHECKPOINT}" ] && [ -d "${CHECKPOINT}" ]; then
    CHECKPOINT_ARG="--checkpoint ${CHECKPOINT}"
fi

python src/eval.py \
    ${CHECKPOINT_ARG} \
    --split "${SPLIT}" \
    --dtype "${DTYPE}" \
    --temperature "${TEMPERATURE}"

echo "=== Evaluation Completed: $(date) ==="
