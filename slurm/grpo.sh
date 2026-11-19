#!/bin/bash
# -----------------------------------------------------------------------------
# Slurm Job Script: GRPO RL Training (B2, B3, C2, C3)
# -----------------------------------------------------------------------------
# User Configuration Variables (fill in for your LCC cluster environment)
PARTITION="gpu"
ACCOUNT="your_account"
GPU_GRES="gpu:1"
TIME="08:00:00"

#SBATCH --job-name=deepkat_grpo
#SBATCH --partition=${PARTITION}
#SBATCH --account=${ACCOUNT}
#SBATCH --gres=${GPU_GRES}
#SBATCH --time=${TIME}
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=outputs/slurm_grpo_%j.log

# Offline environment settings
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTHONPATH=.

# GRPO parameters
RUN_NAME="${RUN_NAME:-b2_rules}"
REWARD_TYPE="${REWARD_TYPE:-rules}"   # "rules" or "custom"
INITIAL_CHECKPOINT="${INITIAL_CHECKPOINT:-}" # e.g. outputs/checkpoints/warmup for B3/C3
DTYPE="${DTYPE:-bfloat16}"
GROUP_SIZE="${GROUP_SIZE:-8}"
MAX_STEPS="${MAX_STEPS:-200}"
LR="${LR:-1e-5}"
OUTPUT_DIR="outputs/checkpoints/${RUN_NAME}"

echo "=== Starting GRPO Run: ${RUN_NAME} ==="
echo "Host: $(hostname)"
echo "Reward: ${REWARD_TYPE}, Dtype: ${DTYPE}, GroupSize: ${GROUP_SIZE}, MaxSteps: ${MAX_STEPS}"
echo "CUDA Available: $(python -c 'import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None")')"

# Resume or Initial checkpoint logic
CHECKPOINT_ARGS=""
if [ -d "${OUTPUT_DIR}" ] && [ -f "${OUTPUT_DIR}/adapter_model.safetensors" ]; then
    echo "Found existing run checkpoint at ${OUTPUT_DIR}. Resuming..."
    CHECKPOINT_ARGS="--resume_from_checkpoint ${OUTPUT_DIR}"
elif [ -n "${INITIAL_CHECKPOINT}" ]; then
    echo "Using initial checkpoint: ${INITIAL_CHECKPOINT}"
    CHECKPOINT_ARGS="--initial_checkpoint ${INITIAL_CHECKPOINT}"
fi

python src/grpo.py \
    --train \
    --run_name "${RUN_NAME}" \
    --reward_type "${REWARD_TYPE}" \
    --dtype "${DTYPE}" \
    --group_size "${GROUP_SIZE}" \
    --max_steps "${MAX_STEPS}" \
    --lr "${LR}" \
    ${CHECKPOINT_ARGS}

echo "=== GRPO Run ${RUN_NAME} Completed: $(date) ==="
