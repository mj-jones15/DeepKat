#!/bin/bash
# Figures + summary tables from all logs -> outputs/report/   sbatch slurm/report.sh
# (Light work; runs as a job so it can be chained after training with --dependency.)
#SBATCH --job-name=deepkat_report
#SBATCH --partition=A2V80_ICE56M256_L
#SBATCH --account=gel_rhu285_f26cs667
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=outputs/slurm/%x_%j.log
cd "${SLURM_SUBMIT_DIR:-.}"
VENV="${VENV:-$SCRATCH/venvs/satb312}"
source "$VENV/bin/activate"
set -euo pipefail
export PYTHONPATH=.
echo "host $(hostname)  date $(date)  job ${SLURM_JOB_ID:-local}"
python src/report.py
echo "done $(date)"
