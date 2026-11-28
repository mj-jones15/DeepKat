#!/bin/bash
# Evaluate every GRPO snapshot of one run on the test melodies (held-out metrics over training):
#   RUN_NAME=c2_custom_v2 LABEL=C2 sbatch slurm/eval_snapshots.sh  -> results.csv rows "C2@50", "C2@100", ...
#SBATCH --job-name=deepkat_evalsnap
#SBATCH --partition=A2V80_ICE56M256_L
#SBATCH --account=gel_rhu285_f26cs667
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=outputs/slurm/%x_%j.log
cd "${SLURM_SUBMIT_DIR:-.}"   # submit from the repo root ($SCRATCH/DeepKat); outputs/ lives there
VENV="${VENV:-$SCRATCH/venvs/satb312}"
MODEL_PATH="${MODEL_PATH:-$SCRATCH/models/Qwen3-0.6B-Base}"
source "$VENV/bin/activate"
set -euo pipefail
# Point models/Qwen3-0.6B-Base at MODEL_PATH. Skip if it already does: jobs starting at the same
# moment raced on "ln -sfn" ("File exists") and failed in 1 s. If we lose a race, accept the winner's link.
LINK=models/Qwen3-0.6B-Base
mkdir -p models
[ "$(readlink "$LINK")" = "$MODEL_PATH" ] || ln -sfn "$MODEL_PATH" "$LINK" || [ "$(readlink "$LINK")" = "$MODEL_PATH" ]
test -f models/Qwen3-0.6B-Base/config.json || { echo "model not found at $MODEL_PATH"; exit 1; }
export PYTHONPATH=. HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

: "${RUN_NAME:?set RUN_NAME}" "${LABEL:?set LABEL}"
N_SAMPLES="${N_SAMPLES:-3}"
BATCH_SIZE="${BATCH_SIZE:-64}"
echo "host $(hostname)  date $(date)  job ${SLURM_JOB_ID:-local}  run ${RUN_NAME}"
SNAP_DIR="outputs/checkpoints/${RUN_NAME}/snapshots"
for step in $(ls "$SNAP_DIR" | sed 's/^step_//' | sort -n); do
    python src/eval.py --checkpoint "$SNAP_DIR/step_$step" --method "${LABEL}@${step}" --split test \
        --n_samples "${N_SAMPLES}" --batch_size "${BATCH_SIZE}"
done
echo "done $(date)"
