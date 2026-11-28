#!/bin/bash
# GRPO runs. RUN_NAME, REWARD_TYPE and INITIAL_CHECKPOINT are required:
#   B2: RUN_NAME=b2_rules         REWARD_TYPE=rules  INITIAL_CHECKPOINT=outputs/checkpoints/sft_bach sbatch slurm/grpo.sh
#   B3: RUN_NAME=b3_warmup_rules  REWARD_TYPE=rules  INITIAL_CHECKPOINT=outputs/checkpoints/warmup   sbatch slurm/grpo.sh
#   C2: RUN_NAME=c2_custom        REWARD_TYPE=custom INITIAL_CHECKPOINT=outputs/checkpoints/sft_bach sbatch slurm/grpo.sh
#   C3: RUN_NAME=c3_warmup_custom REWARD_TYPE=custom INITIAL_CHECKPOINT=outputs/checkpoints/warmup   sbatch slurm/grpo.sh
# Resubmitting the same command resumes from outputs/checkpoints/$RUN_NAME/trainer_state.pt.
# FORK_FROM=<run>: start RUN_NAME as a copy of a finished run (checkpoint, log, samples) and continue
#   it to MAX_STEPS, leaving the original untouched, e.g. RUN_NAME=c2_custom_400 FORK_FROM=c2_custom MAX_STEPS=400
# INITIAL_CHECKPOINT is also the frozen KL reference, so pass it on resubmits too.
#SBATCH --job-name=deepkat_grpo
#SBATCH --partition=A2V80_ICE56M256_L
#SBATCH --account=gel_rhu285_f26cs667
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=48:00:00
#SBATCH --output=outputs/slurm/%x_%j.log
cd "${SLURM_SUBMIT_DIR:-.}"   # submit from the repo root ($SCRATCH/DeepKat); outputs/ lives there
VENV="${VENV:-$SCRATCH/venvs/satb312}"
MODEL_PATH="${MODEL_PATH:-$SCRATCH/models/Qwen3-0.6B-Base}"
source "$VENV/bin/activate"
set -euo pipefail
# The code loads models/Qwen3-0.6B-Base; point that link at MODEL_PATH.
# Point models/Qwen3-0.6B-Base at MODEL_PATH. Skip if it already does: jobs starting at the same
# moment raced on "ln -sfn" ("File exists") and failed in 1 s. If we lose a race, accept the winner's link.
LINK=models/Qwen3-0.6B-Base
mkdir -p models
[ "$(readlink "$LINK")" = "$MODEL_PATH" ] || ln -sfn "$MODEL_PATH" "$LINK" || [ "$(readlink "$LINK")" = "$MODEL_PATH" ]
test -f models/Qwen3-0.6B-Base/config.json || { echo "model not found at $MODEL_PATH"; exit 1; }
export PYTHONPATH=. HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

: "${RUN_NAME:?set RUN_NAME}" "${REWARD_TYPE:?set REWARD_TYPE}" "${INITIAL_CHECKPOINT:?set INITIAL_CHECKPOINT}"
MAX_STEPS="${MAX_STEPS:-200}"
if [ -n "${FORK_FROM:-}" ] && [ ! -e "outputs/checkpoints/${RUN_NAME}" ]; then
    test -f "outputs/checkpoints/${FORK_FROM}/trainer_state.pt" || { echo "no finished run ${FORK_FROM}"; exit 1; }
    cp -r "outputs/checkpoints/${FORK_FROM}" "outputs/checkpoints/${RUN_NAME}"
    mkdir -p "outputs/${RUN_NAME}" && cp "outputs/${FORK_FROM}"/log.csv "outputs/${FORK_FROM}"/samples_step*.jsonl "outputs/${RUN_NAME}/"
    echo "forked ${RUN_NAME} from ${FORK_FROM}"
fi
GROUP_SIZE="${GROUP_SIZE:-8}"
PROMPTS_PER_STEP="${PROMPTS_PER_STEP:-4}"
LR="${LR:-1e-5}"
BETA_KL="${BETA_KL:-0.02}"

echo "host $(hostname)  date $(date)  job ${SLURM_JOB_ID:-local}  run ${RUN_NAME}"
python src/grpo.py --train --run_name "${RUN_NAME}" --reward_type "${REWARD_TYPE}" \
    --initial_checkpoint "${INITIAL_CHECKPOINT}" --max_steps "${MAX_STEPS}" \
    --group_size "${GROUP_SIZE}" --prompts_per_step "${PROMPTS_PER_STEP}" \
    --lr "${LR}" --beta_kl "${BETA_KL}"
echo "done $(date)"
