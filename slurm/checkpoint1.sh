#!/bin/bash
# Checkpoint 1: submit every remaining B0-B3 job at once, chained with Slurm dependencies,
# so nothing needs a human until it is all done. Run ONCE on the login node:
#   cd $SCRATCH/DeepKat && bash slurm/checkpoint1.sh
#
#   eval B2 (200 steps)                       -> results.csv row "B2"
#   eval B3 from the 1-epoch warmup           -> row "B3_v1"   (reward-hacking example)
#   warmup_v2 (20 epochs) -> eval             -> row "warmup_v2_check"
#                         -> GRPO b3_warmup_v2_rules (200 steps) -> eval -> row "B3"
#   GRPO b2_rules_400 (B2 continued to 400 steps) -> eval -> row "B2_400"
#   report (after everything, success or not) -> outputs/report/
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p outputs/slurm

if [ -e outputs/checkpoints/b2_rules_400 ] || [ -e outputs/checkpoints/warmup_v2 ]; then
    echo "b2_rules_400 or warmup_v2 already exists: this script was already run. Check squeue -u \$USER." >&2
    exit 1
fi
test -f outputs/checkpoints/b2_rules/trainer_state.pt || { echo "missing b2_rules checkpoint" >&2; exit 1; }

# B2 continuation: copy the 200-step checkpoint + log, then grpo.py resumes from step 200.
cp -r outputs/checkpoints/b2_rules outputs/checkpoints/b2_rules_400
mkdir -p outputs/b2_rules_400 && cp outputs/b2_rules/log.csv outputs/b2_rules_400/log.csv

# --kill-on-invalid-dep: if a job fails, cancel the jobs waiting on it (else they pend forever
# with DependencyNeverSatisfied and block the afterany report job).
sub() { sbatch --parsable --kill-on-invalid-dep=yes "$@"; }

E_B2=$(METHOD=B2 CHECKPOINT=outputs/checkpoints/b2_rules sub slurm/eval.sh)
E_B3V1=$(METHOD=B3_v1 CHECKPOINT=outputs/checkpoints/b3_warmup_rules sub slurm/eval.sh)

W2=$(RUN_NAME=warmup_v2 EPOCHS=20 sub slurm/warmup.sh)
E_W2=$(METHOD=warmup_v2_check CHECKPOINT=outputs/checkpoints/warmup_v2 sub --dependency=afterok:$W2 slurm/eval.sh)
G_B3=$(RUN_NAME=b3_warmup_v2_rules REWARD_TYPE=rules INITIAL_CHECKPOINT=outputs/checkpoints/warmup_v2 \
       sub --dependency=afterok:$W2 slurm/grpo.sh)
E_B3=$(METHOD=B3 CHECKPOINT=outputs/checkpoints/b3_warmup_v2_rules sub --dependency=afterok:$G_B3 slurm/eval.sh)

G_B2L=$(RUN_NAME=b2_rules_400 REWARD_TYPE=rules INITIAL_CHECKPOINT=outputs/checkpoints/sft_bach MAX_STEPS=400 \
        sub slurm/grpo.sh)
E_B2L=$(METHOD=B2_400 CHECKPOINT=outputs/checkpoints/b2_rules_400 sub --dependency=afterok:$G_B2L slurm/eval.sh)

REP=$(sub --dependency=afterany:$E_B2:$E_B3V1:$E_W2:$E_B3:$E_B2L slurm/report.sh)

echo "Submitted: eval_B2=$E_B2 eval_B3_v1=$E_B3V1 warmup_v2=$W2 eval_warmup_v2=$E_W2"
echo "           grpo_B3=$G_B3 eval_B3=$E_B3 grpo_B2_400=$G_B2L eval_B2_400=$E_B2L report=$REP"
echo "Expected wall time if GPUs are free: about 4 hours. Check with: squeue -u \$USER"
