#!/bin/bash
# Reward-term signal check on the C2/C3 starting checkpoints (run before the final chain):
#   sbatch slurm/diagnostics.sh      -> outputs/diagnostics/, printed tables in the log
#SBATCH --job-name=deepkat_diag
#SBATCH --partition=A2V80_ICE56M256_L
#SBATCH --account=gel_rhu285_f26cs667
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=outputs/slurm/%x_%j.log
cd "${SLURM_SUBMIT_DIR:-.}"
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
echo "host $(hostname)  date $(date)  job ${SLURM_JOB_ID:-local}"
for ck in sft_bach warmup_v2; do
    python src/reward_diagnostics.py --checkpoint "outputs/checkpoints/$ck" --label "$ck"
done
echo "done $(date)"
