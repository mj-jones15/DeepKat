# HANDOFF.md — context snapshot (2026-11-19)

## Project in one line
Post-train Qwen3-0.6B-Base to harmonize an 8-bar melody (given as Soprano) into SATB, compare Bach-SFT / format-warmup + GRPO under a rules-only reward vs. a custom style reward. Full spec: PLAN.md. Repo: github.com/mj-jones15/DeepKat (user handles git).

## Status by phase
| Phase | State |
|---|---|
| 0 Setup | done (M2 16 GB, MPS) |
| 1a Melody data | **regenerated** after pickup/repeat fix (numbers below); needs the checks in A4–A6 |
| 1b Bach SFT windows | done: 371 chorales, 257 contributing, 708 base windows, 231/26 train/val chorales, 3,116 examples (2,777 train / 339 val) after ±2 semitone augmentation |
| 2 Tokenizer | done, round-trip tests pass (Gate 1) |
| 3 Rewards/metrics | done; Gate 2 passed: mean rules_reward on Bach val = 0.9811 (format 1.0, range 1.0, parallels 0.9369, melody 1.0). `custom_reward` is an **unreviewed prototype** |
| 4 B0/B1 | `src/sft.py` written, only locally smoke-tested; **B0 and full B1 not run; Gate 3 not reached** |
| 5 GRPO | `src/grpo.py` (custom loop, not TRL), `src/warmup.py`, `src/eval.py`, `slurm/*.sh` written; GRPO ran 1 step on MPS (reward 0.0, base model); step 2 not completed |
| 6, 7 | not started |

## Data (data/processed/)
- Nottingham windows: 1,933 raw -> 1,921 (4/4) -> 1,848 (grid) -> 1,848 (tuplets) -> 1,811 (range) -> **1,018 after dedup**. Split by tune: **963 rl_train / 55 test**.
- Essen (secondary test only): 74 -> 68 -> 68 -> 51 -> 51 unique.
- Pickup/repeat fix confirmed: leading pickup skipped, final partial bar padded with rests, section-aware windowing (plain repeats and 1st/2nd endings handled).
- Token format: 49 added tokens (46 pitches MIDI 36-81, `_`, `.`, `|`); vocab 151,666 -> 151,715; completion = 263 tokens; new embeddings initialized from the mean of their spelling's subword embeddings.

## Environment facts
- Mac: torch 2.15.0, MPS. SafeEvent patch (src/config.py) is guarded to MPS only; MPS vs CPU greedy decoding and left-padded batches matched.
- Mac timings (fp32, MPS): batched generation 8x265 tokens in 18.8 s (113 tok/s); SFT smoke 124 s/step at micro-batch 2 (full 151k embedding matrix being trained); GRPO step 1 = 133 s at G=4. The Mac is too slow for full runs, which is why training goes to LCC. The agent's "<40 min/epoch on A100" figure is an **unmeasured estimate**.
- LCC: see PLAN.md Section 2.6 (host, account, partition, A100 80GB, bf16, Python 3.10.12, torch 2.6.0+cu124, compute nodes have internet). Venv `~/venvs/satb` has torch + huggingface_hub only; model is downloaded to `~/satb-models/Qwen3-0.6B-Base`. The repo is not yet cloned there.
- requirements.txt pins transformers==5.22.2, trl==1.17.1, peft==0.21.2 (from the Mac). **Untested on LCC**: they might need a newer torch/Python than 3.10 + torch 2.6.0.
- User runs everything on LCC and pastes output back. User handles git.

## Decisions already made (do not relitigate)
SATB not TTBB; melody = Soprano; Qwen3-0.6B-Base with added pitch tokens; LoRA r=32 alpha=64; 4/4 only, 8th-note grid; split by tune; no data subsetting or step caps; DPO is stretch only; all full training on LCC; user handles all commits.

## Known issues / verify before trusting (priority order)
1. **EOS masking in SFT.** Qwen's pad token is likely the same as EOS (`<|endoftext|>`, id 151643). If pad == EOS and padding is masked in the loss, the model never learns to stop. Verify EOS is in the labels, and that real generations terminate.
2. **PEFT `modules_to_save` on tied embed/lm_head.** Currently trains the whole 151,715 x 1,024 matrix (2.5 GB+ of AdamW state) and may untie the weights. Test: save the adapter, reload in a fresh process, and compare logits with the in-memory model. Consider `trainable_token_indices` (train only the 49 new rows) if the pinned peft supports it; ask the user before changing.
3. **GRPO loop is custom, not TRL** (PLAN.md said to try `GRPOTrainer` and tell the user before falling back). Review `src/grpo.py` and add tests: all-equal rewards give zero loss; KL is 0 at init; padding and post-EOS tokens are masked; gradients flow only through LoRA/new-token params. Then decide with the user whether to keep it. The smoke run had reward 0.0 because it started from the raw base model: smoke-test GRPO from an SFT/warmup adapter.
4. **Dedup dropped 793 of 1,811 windows (44%)**, up from 12% before the fix. Print within-tune vs cross-tune duplicates and confirm identical melodies never appear in both rl_train and test.
5. **Test split is 55 melodies (5.4%).** PLAN says about 10%: re-split tune-level to roughly 100 test melodies, report the number of test tunes.
6. **Essen fell from 83 to 51 and now has 17 pitch-range drops (was 0).** Looks like a regression (is transposition applied?). Low priority.
7. Slurm scripts contain `HF_HUB_OFFLINE=1`. Fine while the model loads from a local path; compute nodes do have internet.
8. Unknown: Checkpoint 1 deadline. Ask the user.

## Next steps
**Part A — on the Mac, no training (target about 1 hour):** A1 = issue 1, A2 = issue 2, A3 = issue 3, A4 = issue 4, A5 = issue 5, A6 = issue 6. Run `pytest` after each change. Then set the Slurm variable defaults (PARTITION=A2V80_ICE56M256_L, ACCOUNT=gel_rhu285_f26cs667, GPU_GRES=gpu:1, 8 CPUs, 32 GB, TIME 24:00:00 for SFT and 48:00:00 for GRPO), make bf16 the default when supported, and report. Then give the user the exact LCC commands for Part B.

**Part B — LCC (user runs, pastes output):**
- B1. Clone, `pip install -r requirements.txt` (first `--dry-run`; if it would replace torch, stop), `pytest` on an A100 node via `srun`.
- B2. 20-step SFT smoke test on the A100 (bf16): report s/step and memory.
- B3. 5-step GRPO smoke test from the smoke-SFT adapter: report s/step, memory, mean reward.
- B4. Launch full SFT (B1), run B0 evaluation, and the warmup for B3. Stop at Gate 3 (format-valid >= 90% on 50 val melodies at T=0.7).
- Then Phases 5-7 per PLAN.md.