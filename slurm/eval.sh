#!/bin/bash
# Evaluate one adapter on held-out melodies. CHECKPOINT empty = base model (B0, zero-shot).
#   METHOD=B0 TWO_SHOT=1 sbatch slurm/eval.sh                              (B0, 2-shot)
#   METHOD=B1 CHECKPOINT=outputs/checkpoints/sft_bach sbatch slurm/eval.sh
#   SPLITS="test essen" ...  evaluates each split in turn (one results.csv row per split)
#   REFERENCE=1 SPLITS=bach_val sbatch slurm/eval.sh                     (real Bach: metric ceiling)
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
# Point models/Qwen3-0.6B-Base at MODEL_PATH. Skip if it already does: jobs starting at the same
# moment raced on "ln -sfn" ("File exists") and failed in 1 s. If we lose a race, accept the winner's link.
LINK=models/Qwen3-0.6B-Base
mkdir -p models
[ "$(readlink "$LINK")" = "$MODEL_PATH" ] || ln -sfn "$MODEL_PATH" "$LINK" || [ "$(readlink "$LINK")" = "$MODEL_PATH" ]
test -f models/Qwen3-0.6B-Base/config.json || { echo "model not found at $MODEL_PATH"; exit 1; }
export PYTHONPATH=. HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

CHECKPOINT="${CHECKPOINT:-}"
SPLITS="${SPLITS:-${SPLIT:-test}}"   # space-separated: test essen bach_val
TEMPERATURE="${TEMPERATURE:-0.7}"
METHOD="${METHOD:-}"
TWO_SHOT="${TWO_SHOT:-}"
REFERENCE="${REFERENCE:-}"
N_SAMPLES="${N_SAMPLES:-3}"     # samples per melody (error bars)
BATCH_SIZE="${BATCH_SIZE:-64}"  # generation batch; 64 x ~690 tokens is small for an A100

echo "host $(hostname)  date $(date)  job ${SLURM_JOB_ID:-local}  checkpoint '${CHECKPOINT}'"
for SPLIT in $SPLITS; do
    python src/eval.py ${CHECKPOINT:+--checkpoint "$CHECKPOINT"} ${METHOD:+--method "$METHOD"} \
        ${TWO_SHOT:+--two_shot} ${REFERENCE:+--reference} --split "${SPLIT}" --temperature "${TEMPERATURE}" \
        --n_samples "${N_SAMPLES}" --batch_size "${BATCH_SIZE}"
done
echo "done $(date)"
