# HANDOFF.md — context snapshot (2026-11-19)

## Project in one line
Post-train Qwen3-0.6B-Base to harmonize an 8-bar melody (given as Soprano) into SATB, compare Bach-SFT / format-warmup + GRPO under a rules-only reward vs. a custom style reward. Full spec: PLAN.md. Repo: github.com/mj-jones15/DeepKat (user handles git).

## Status by phase
| Phase | State |
|---|---|
| 0 Setup | done (M2 16 GB, MPS) |
| 1a Melody data | done. Verified 2026-11-19 (Part A4-A6), deterministic regeneration |
| 1b Bach SFT windows | done: 371 chorales, 257 contributing, 708 base windows, 231/26 train/val chorales, 3,116 examples (2,777 train / 339 val) |
| 2 Tokenizer | done, round-trip tests pass (Gate 1) |
| 3 Rewards/metrics | Gate 2 passed (Bach val rules_reward 0.9811). `custom_reward` is an **unreviewed prototype** (review before C2/C3) |
| 4 B0/B1 | code ready (sft.py: resumable, Gate 3 on 50 Bach val melodies). **Not run on LCC yet** |
| 5 GRPO | custom loop reviewed, rewritten, unit-tested, `--train` implemented (log.csv, samples, resume). **Not run on LCC yet** |
| 6, 7 | not started (eval.py writes results.csv rows + per-sample JSONL; export.py not written) |

## Data (data/processed/), verified numbers
- Nottingham: 1,034 tunes, 537 in 4/4 -> 1,222 candidate windows (218 sections dropped for length) -> drops: chords 24, tuplets 130, grid 17, range 9 -> 1,042 -> **1,018 after dedup** (24 dups: 7 within-tune, 17 cross-tune). The old "1,933 -> ... -> 1,018, 44% dedup" funnel in this file was wrong.
- Split by tune (10%): **test 102 windows / 46 tunes; rl_train 916 / 370 tunes**; 0 shared tunes, 0 exact and 0 transposition-invariant melody overlaps (tests/test_data.py).
- Essen (secondary test): 74 candidate windows (80 sections dropped for length) -> 23 grid drops (16ths / off-grid), **0 range drops** -> 51 unique; rows now have ids. The "17 range drops" claim was wrong; the 83 -> 51 drop is the section-aware length filter.
- Token budget: completion = **525 Qwen tokens + EOS** (spaces/newlines are separate tokens; 263 counted only music tokens). Prompt = 150 tokens. `MAX_COMPLETION_TOKENS = 540` in config.py (user decision: keep text format).
- 49 music tokens: 46 new pitch tokens + `_` `.` `|` which already existed in Qwen's vocab. Vocab 151,669 -> 151,715.

## Part A results (2026-11-19)
- A1 EOS: pad == EOS (id 151643). SFT labels contain EOS and mask padding explicitly (tests/test_sft_data.py). GRPO previously masked EOS out (`!= pad`); fixed with an EOS-inclusive completion mask. Eval reports `eos_rate`. Real termination still to be checked after SFT (Gate 3 prints it).
- A2: `modules_to_save` reloaded exactly but trained 331M params as untied copies (3.8 GB adapters). Switched (user decision) to `trainable_token_indices` on the 49 music ids: 20.2M trainable (3.3%), tied, 81 MB adapter, exact reload (tests/test_adapter.py). peft keeps adapter weights fp32 on a bf16 base.
- A3 GRPO (custom loop kept): fixed EOS masking; KL estimator k1 -> k3 (k1 has zero expected gradient); KL reference = frozen starting checkpoint (user decision; previously raw base); C2/C3 previously optimized the rules reward (wrong dict key); batched P prompts x G samples; chunked backward. Tests: zero loss on equal rewards, KL 0 at init, masked positions ignored, chunked == full, grads only on LoRA + token rows, end-to-end step on a tiny model (tests/test_grpo.py).
- SFT: resumable checkpoints every 50 steps (resume == uninterrupted, tests/test_sft_resume.py), default 2 epochs, Gate 3 uses Bach val melodies (not test).
- Slurm scripts rewritten: `#SBATCH` lines were after shell code and used `${VAR}`, so sbatch ignored them all. Now literal values; bf16 default on capable GPUs.
- Base-model 2-shot check (2 melodies, Mac): format-valid 0, eos 0, reward 0.165, 28.8 s/melody on MPS. Note: garbage completions still earn ~0.16 rules reward (format credit for `_ _ _ _` lines + parallels 0.5); watch for this in RL.

## Environment facts
- Mac: torch 2.15.0, MPS. SafeEvent patch (src/config.py) is guarded to MPS only.
- Mac timings (fp32, MPS, old 331M-trainable setup): SFT smoke 124 s/step at micro-batch 2; GRPO step 1 = 133 s at G=4. A100 timings: unmeasured.
- LCC: see LCC_SETUP.md (source of truth). Everything in `$SCRATCH` (10 GB home quota): venv `$SCRATCH/venvs/satb312` (Python 3.13.3, torch 2.6.0+cu124), model `$SCRATCH/models/Qwen3-0.6B-Base`, repo `$SCRATCH/DeepKat`. Old glibc: wheels only; trl/datasets/pyarrow not installed (unused).
- requirements.txt pins transformers==5.22.2, peft==0.21.2 (verified installed on LCC); trl/datasets moved to requirements-optional.txt. pytest.ini sets pythonpath so plain `pytest` works.

## Decisions already made (do not relitigate)
Added 2026-11-19: music-token rows trained via trainable_token_indices (tied); keep the spaced text format with MAX_COMPLETION_TOKENS=540; GRPO KL reference = frozen starting checkpoint; keep the custom GRPO loop. SATB not TTBB; melody = Soprano; Qwen3-0.6B-Base with added pitch tokens; LoRA r=32 alpha=64; 4/4 only, 8th-note grid; split by tune; no data subsetting or step caps; DPO is stretch only; all full training on LCC; user handles all commits.

## Open issues
1. Checkpoint 1 deadline unknown. Ask the user.
2. `custom_reward` unreviewed (Phase 6); `export.py` not written (Phase 7).
3. GRPO step budget (MAX_STEPS, PROMPTS_PER_STEP) to be chosen from the A100 smoke timing.

## Next steps
**Part B on LCC (user runs, pastes output):** B1 clone + install + pytest on an A100 node; B2 SFT smoke; B3 GRPO smoke from `sft_smoke`; B4 submit full SFT (+Gate 3), warmup, B0 eval. Stop at Gate 3. Then Phases 5-7 per PLAN.md.
