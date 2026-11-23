#!/bin/bash
# Figures + summary tables from all logs -> outputs/report/   sbatch slurm/report.sh
#   EXPORT_METHODS="B1 B2 ..." also exports those methods' test samples (MIDI + MusicXML) and builds
#   the blind listening set from LISTENING_METHODS (default: export.py's list).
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
if [ -n "${EXPORT_METHODS:-}" ]; then
    # An export problem must not block the report, so failures are reported and skipped.
    python src/export.py $(printf -- "--method %s " $EXPORT_METHODS) || echo "export failed (see above)"
    python src/export.py --listening ${LISTENING_METHODS:+--methods "$LISTENING_METHODS"} || echo "listening set failed"
fi
python src/report.py
echo "done $(date)"
