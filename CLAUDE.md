# CLAUDE.md — DeepKat (SATB post-training project, CS 667)

At the start of every session read, in order: **1) PLAN.md** (the spec; source of truth), **2) README.md** (current status, results, how to run, open issues). Then continue from its "Status and next steps" section unless the user says otherwise.

## Working rules
1. One task at a time. Stop at every GATE and print real numbers (never "should work").
2. Smoke-test before any long run; report seconds/step and memory first.
3. Do not change PLAN.md Section 1 (fixed design decisions) without asking. If something in PLAN.md is wrong, say so and propose the change.
4. **Git:** the user handles commits and pushes. Never push, never `git init`, never change remotes. Tell the user when a milestone is worth committing, with a suggested message. You may commit locally yourself only for simple bug fixes. Never commit weights, checkpoints, or `data/nottingham/`.
5. **Compute:** develop and smoke-test on the Mac (MPS). All full training runs on LCC (A100, Slurm). Do not start long jobs on the Mac. You cannot reach LCC: give the user exact copy-pasteable commands, and they paste the output back.
6. Code must run on **Python 3.10 and torch 2.6** (LCC) and be device-agnostic (cuda, then mps, then cpu). `SEED = 2026`.
7. No data subsetting or step caps to save time. No work outside PLAN.md (no DPO unless asked).
8. Keep code simple and readable; the user must explain it in a write-up. Short comments on the why.
9. If blocked more than ~30 minutes, stop and summarize the options.

## Style
The user is behind schedule. Be concise and direct. End each report with: what changed, the real numbers, and exactly what you need from the user.