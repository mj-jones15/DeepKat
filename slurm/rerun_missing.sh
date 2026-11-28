#!/bin/bash
# Re-run the four evals that failed in final.sh (B0, B3, C2, C2_400: symlink race at job start),
# then rebuild exports, the listening set and the report. Run once on the login node:
#   cd $SCRATCH/DeepKat && bash slurm/rerun_missing.sh
set -euo pipefail
cd "$(dirname "$0")/.."
CK=outputs/checkpoints
for need in b3_warmup_v2_rules c2_custom_v2 c2_custom_v2_400; do
    test -f "$CK/$need/adapter_config.json" || { echo "missing checkpoint: $need" >&2; exit 1; }
done

# The listening set is rebuilt with C2 included; remove the old one so stale clips cannot mix in.
rm -rf outputs/listening

sub() { sbatch --parsable --kill-on-invalid-dep=yes --time=02:00:00 "$@"; }
E_B0=$(METHOD=B0 TWO_SHOT=1 SPLITS="test essen" sub slurm/eval.sh)
E_B3=$(METHOD=B3 CHECKPOINT=$CK/b3_warmup_v2_rules SPLITS="test essen" sub slurm/eval.sh)
E_C2=$(METHOD=C2 CHECKPOINT=$CK/c2_custom_v2 SPLITS="test essen" sub slurm/eval.sh)
E_C2L=$(METHOD=C2_400 CHECKPOINT=$CK/c2_custom_v2_400 SPLITS="test essen" sub slurm/eval.sh)
echo "evals: B0=$E_B0 B3=$E_B3 C2=$E_C2 C2_400=$E_C2L"

REP=$(EXPORT_METHODS="B1 B2 B2_400 B3_v1 B3 C2_v1 C2 C2_400 C3" LISTENING_METHODS="B1,B2,B3,C2,C3" \
      sub --dependency=afterany:$E_B0:$E_B3:$E_C2:$E_C2L slurm/report.sh)
echo "report + exports + listening set: $REP (runs after the 4 evals)"
echo "Check with: squeue -u \$USER   (about 15 min once GPUs are free)"
