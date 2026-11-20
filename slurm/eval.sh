#!/bin/bash
# Evaluate one adapter on held-out melodies. CHECKPOINT empty = base model (B0, zero-shot).
#   METHOD=B0 TWO_SHOT=1 sbatch slurm/eval.sh                              (B0, 2-shot)
#   METHOD=B1 CHECKPOINT=outputs/checkpoints/sft_bach sbatch slurm/eval.sh
#SBATCH --job-name=deepkat_eval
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

CHECKPOINT="${CHECKPOINT:-}"
SPLIT="${SPLIT:-test}"   # test | essen
TEMPERATURE="${TEMPERATURE:-0.7}"
METHOD="${METHOD:-}"
TWO_SHOT="${TWO_SHOT:-}"

echo "host $(hostname)  date $(date)  job ${SLURM_JOB_ID:-local}  checkpoint '${CHECKPOINT}'"
python src/eval.py ${CHECKPOINT:+--checkpoint "$CHECKPOINT"} ${METHOD:+--method "$METHOD"} \
    ${TWO_SHOT:+--two_shot} --split "${SPLIT}" --temperature "${TEMPERATURE}"
echo "done $(date)"
