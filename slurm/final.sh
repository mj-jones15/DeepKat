#!/bin/bash
# Final runs (Phases 5-7), all chained with Slurm dependencies so nothing needs a human.
# Run ONCE on the login node, from the repo root, AFTER slurm/diagnostics.sh has been reviewed:
#   bash slurm/final.sh
#
#   GRPO (each keeps adapter snapshots every 50 steps)
#     b2_rules_400            B2 continued 200 -> 400 steps (resumes the existing copy)
#     c2_custom_v1            C2 ablation: sft_bach  -> GRPO, custom reward v1 (PLAN 5.2 as written), 200 steps
#     c2_custom_v2            C2: sft_bach  -> GRPO, custom reward v2 (syncopation + sus), 200 steps
#     c2_custom_v2_400        C2 continued 200 -> 400 (fork; mirrors B2_400)
#     c3_warmup_v2_custom_v2  C3: warmup_v2 -> GRPO, custom reward v2, 200 steps
#   EVAL  every method on test + essen (3 samples per melody), the real-Bach reference, and every
#         GRPO snapshot on test (held-out metrics over training). Old-format rows -> results_old<n>.csv.
#   REPORT after everything (success or not): MIDI/MusicXML exports, blind listening set + rating
#         sheet, figures, CI and paired-contrast tables in outputs/report/.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p outputs/slurm

for need in sft_bach b2_rules b3_warmup_rules warmup b3_warmup_v2_rules warmup_v2 b2_rules_400; do
    test -f "outputs/checkpoints/$need/adapter_config.json" || { echo "missing checkpoint: $need" >&2; exit 1; }
done
if [ -e outputs/checkpoints/c2_custom_v2 ]; then
    echo "outputs/checkpoints/c2_custom_v2 exists: this script was already run. Check squeue -u \$USER." >&2
    exit 1
fi

# Fresh results.csv in the current format, created here so parallel eval jobs only ever append.
if [ -f outputs/results.csv ]; then
    n=1; while [ -e "outputs/results_old$n.csv" ]; do n=$((n + 1)); done
    mv outputs/results.csv "outputs/results_old$n.csv"
    echo "previous results.csv kept as outputs/results_old$n.csv"
fi
source "${VENV:-$SCRATCH/venvs/satb312}/bin/activate"
PYTHONPATH=. python -c "import csv; from src.eval import RESULT_FIELDS; csv.writer(open('outputs/results.csv','w')).writerow(RESULT_FIELDS)"

# --kill-on-invalid-dep: if a job fails, its dependents are cancelled instead of pending forever.
sub() { sbatch --parsable --kill-on-invalid-dep=yes "$@"; }
CK=outputs/checkpoints
EVALS=""
ev() {  # ev METHOD CHECKPOINT [sbatch args...]: test + essen
    local m=$1 c=$2 id; shift 2
    id=$(METHOD=$m CHECKPOINT=$c SPLITS="test essen" sub "$@" slurm/eval.sh)
    EVALS="$EVALS:$id"; echo "  eval $m -> job $id"
}
snaps() {  # snaps RUN LABEL [sbatch args...]: every snapshot of RUN on test
    local r=$1 l=$2 id; shift 2
    id=$(RUN_NAME=$r LABEL=$l sub "$@" slurm/eval_snapshots.sh)
    EVALS="$EVALS:$id"; echo "  snapshots $r as $l@<step> -> job $id"
}

echo "GRPO:"
G_B2L=$(RUN_NAME=b2_rules_400 REWARD_TYPE=rules INITIAL_CHECKPOINT=$CK/sft_bach MAX_STEPS=400 sub slurm/grpo.sh)
G_C2V1=$(RUN_NAME=c2_custom_v1 REWARD_TYPE=custom INITIAL_CHECKPOINT=$CK/sft_bach sub slurm/grpo.sh)
G_C2=$(RUN_NAME=c2_custom_v2 REWARD_TYPE=custom_v2 INITIAL_CHECKPOINT=$CK/sft_bach sub slurm/grpo.sh)
G_C2L=$(RUN_NAME=c2_custom_v2_400 FORK_FROM=c2_custom_v2 REWARD_TYPE=custom_v2 INITIAL_CHECKPOINT=$CK/sft_bach \
        MAX_STEPS=400 sub --dependency=afterok:$G_C2 slurm/grpo.sh)
G_C3=$(RUN_NAME=c3_warmup_v2_custom_v2 REWARD_TYPE=custom_v2 INITIAL_CHECKPOINT=$CK/warmup_v2 sub slurm/grpo.sh)
echo "  b2_rules_400=$G_B2L c2_custom_v1=$G_C2V1 c2_custom_v2=$G_C2 c2_custom_v2_400=$G_C2L c3=$G_C3"

echo "Evals:"
ID=$(METHOD=B0 TWO_SHOT=1 SPLITS="test essen" sub slurm/eval.sh); EVALS="$EVALS:$ID"; echo "  eval B0 -> job $ID"
ev B1 $CK/sft_bach
ev B2 $CK/b2_rules
ev B3_v1 $CK/b3_warmup_rules
ev B3 $CK/b3_warmup_v2_rules
ev warmup_v1_check $CK/warmup
ev warmup_v2_check $CK/warmup_v2
ev B2_400 $CK/b2_rules_400 --dependency=afterok:$G_B2L
ev C2_v1 $CK/c2_custom_v1 --dependency=afterok:$G_C2V1
ev C2 $CK/c2_custom_v2 --dependency=afterok:$G_C2
ev C2_400 $CK/c2_custom_v2_400 --dependency=afterok:$G_C2L
ev C3 $CK/c3_warmup_v2_custom_v2 --dependency=afterok:$G_C3
ID=$(METHOD=BACH_ref REFERENCE=1 SPLITS=bach_val sub slurm/eval.sh); EVALS="$EVALS:$ID"; echo "  BACH_ref -> job $ID"
echo "Snapshot evals (test):"
snaps b2_rules_400 B2 --dependency=afterok:$G_B2L
snaps c2_custom_v1 C2_v1 --dependency=afterok:$G_C2V1
snaps c2_custom_v2_400 C2 --dependency=afterok:$G_C2L   # the fork holds snapshots 50..400
snaps c3_warmup_v2_custom_v2 C3 --dependency=afterok:$G_C3

REP=$(EXPORT_METHODS="B1 B2 B2_400 B3_v1 B3 C2_v1 C2 C2_400 C3" LISTENING_METHODS="B1,B2,B3,C2,C3" \
      sub --dependency=afterany$EVALS slurm/report.sh)
echo "Report + exports + listening set -> job $REP (runs after all evals, even if some fail)"
echo "Longest path: C2 v2 200 steps, then 200 more, then snapshot evals: about 5 h if GPUs are free."
echo "Check with: squeue -u \$USER"
