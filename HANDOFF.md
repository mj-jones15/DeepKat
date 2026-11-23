# HANDOFF.md — context snapshot (2026-11-23)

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
| 4 B0/B1 | **done on LCC 2026-11-20.** Gate 3 PASSED (see results below) |
| 5 GRPO | B2 and B3 (200 steps each) done 2026-11-20. Checkpoint-1 follow-up chain (`slurm/checkpoint1.sh`) submitted over the weekend |
| 6, 7 | code done 2026-11-23 (custom reward fixed + tested, eval v2, export.py, listening set). `slurm/final.sh` runs C2/C3 + all evals + exports + report |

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

## LCC results (2026-11-20)
- SFT (B1): 2 epochs = 348 steps, 0.85 s/step (~5 min). Val loss 0.53 -> 0.29, still slowly falling, train ~ val (no overfitting).
- **Gate 3 PASSED** (50 Bach val, T=0.7): format-valid 0.92, EOS 1.00, mean 525.0 tokens, rules 0.829, melody 0.944, 26.6 s/melody.
- Test set (102 melodies, T=0.7):

| method | rules | valid | EOS | melody | parallels | final chord |
|---|---|---|---|---|---|---|
| B0 base 2-shot | 0.040 | 0.00 | 0.01 | 0.016 | 0.088 | 0.00 |
| B1 Bach SFT | 0.846 | 0.873 | 1.00 | 0.955 | 0.532 | 0.255 |
| warmup (1 epoch) | 0.583 | 0.00 | 0.70 | 0.161 | 0.833 | 0.049 |

- Warmup (1 epoch = 19 steps, loss 0.92) did **not** learn the format (0% valid, melody 0.16).
- GRPO, last 5 of 200 steps (training samples, T=1.0), ~30 s/step:
  - B2 (from sft_bach): reward ~0.90, parallels ~0.80 (B1 test 0.53), valid 0.66-0.84, melody 0.82-0.95, KL ~0.07. Learning.
  - B3 (from 1-epoch warmup): reward ~0.74 but valid 0-6% and melody 0.2-0.4. **Reward hacking**: format+range+parallels (70% of r_rules) pay without doing the task. Keep as a write-up finding; relabelled `B3_v1`.
- Schedule (user, 2026-11-20): Checkpoint 1 due Mon 2026-11-23. Mon: ~3 h coding for the remaining runs (C2/C3, final eval, export). Mon-Sat 2026-11-28: all remaining training.

## Weekend chain (`bash slurm/checkpoint1.sh`, submitted 2026-11-20)
Decision (user approved): re-run warmup with 20 epochs as `warmup_v2` (PLAN said ~1 epoch; it did not learn the format), then B3 = GRPO from warmup_v2. Also continue B2 to 400 steps as `b2_rules_400` (copy of b2_rules, resumed). Jobs: eval B2, eval B3_v1, warmup_v2 -> {eval warmup_v2_check, GRPO b3_warmup_v2_rules -> eval B3}, GRPO b2_rules_400 -> eval B2_400, then report. `src/report.py` (job `slurm/report.sh`) writes `outputs/report/` figures (loss curves, per-run GRPO panels, all-run comparison, test bar chart), `results_table.csv`, `grpo_summary.csv`, `summary.md`. If warmup_v2_check is still < 0.90 valid, B3 is again a reward-hacking run: decide Monday.

## Weekend outcome + Monday fixes (2026-11-23)
- Weekend chain: everything ran except GRPO `b2_rules_400`, which crashed on resume: trainer_state.pt was loaded with
  map_location=cuda, and torch.set_rng_state needs a CPU tensor. Fixed (`restore_trainer_state`, loads on CPU;
  regression test runs on MPS). Its eval then pended forever (DependencyNeverSatisfied) and blocked the report:
  chains now use `--kill-on-invalid-dep=yes`.
- custom_reward review (PLAN 5.2) found and fixed: root taken as the bass (inverted 7ths missed, V4/2 checked the
  wrong voice); "resolves to a chord tone" check was always true; only the first dissonant voice checked; soprano
  (given melody) counted in the stuck-note penalty; repeat penalty skipped when the gate was off. Now: template
  chord-root analysis, resolution = step down 1-2 semitones onto a triad tone of the next beat's chord. All four
  required anti-hacking tests added (tests/test_rewards.py). Calibration on 74 Bach val windows: rules 0.982,
  r_rhythm 0.884, r_spicy 0.347, r_repeat 0.000, gate 1.00, custom 1.386 (max possible 1.7).
- eval.py v2: batched generation (all prompts are exactly 150 tokens, so no padding; batched == unbatched greedy,
  checked on the real model); adds custom-reward components, `bach_bigram_jsd` (corpus-level Jensen-Shannon,
  bits, between transposition-invariant chord bigrams and Bach train; the per-sample KL in metrics.py was never
  called), `train_steps`, `--split bach_val --reference` (real Bach = metric ceiling). Old-format results.csv is
  moved aside, not corrupted.
- Metric definition changes (decided 2026-11-23, apply to every method because all are re-evaluated):
  mean_leap_size over A/T/B only (soprano is given); final-chord sanity on the last beat (step 62), not step 63.
- BACH_ref on bach_val: rules 0.982, parallels 0.939, final chord 0.824, leap 2.26, crossing 0.041,
  spacing 0.013, bigram JSD 0.219 (finite-sample floor: a model near 0.22 is as Bach-like as this metric can tell).
- export.py: completion -> music21 -> .mid/.musicxml (MusicXML round-trips exactly); listening set = 6 test
  melodies x {B1,B2,B3,C2,C3}, random 6-hex file names, key.json with the answer key and any unrenderable gaps.
  B0 is excluded (never renders).

## A cappella review (2026-11-23, user approved; Bradley-Terry deferred)
- Reward v2 (PLAN 5.2 v2): banded syncopation r_sync replaces saturated r_rhythm; resolved 4-3 sus counts in
  r_spicy_v2. Bach val: r_rhythm 1.0 on 80% of windows; sync_frac mean 0.025 (median 0); r_sync 0.165;
  r_spicy 0.347 -> r_spicy_v2 0.441; custom_v1 1.386, custom_v2 1.208. GRPO reward_type: rules | custom (v1) | custom_v2.
- `src/reward_diagnostics.py` (`sbatch slurm/diagnostics.sh`): within-group std and % zero-variance groups for
  every term on sft_bach and warmup_v2 (32 GRPO prompts x G=8, T=1.0). Run BEFORE final.sh; set SYNC_BAND
  (src/rewards.py) from its sync_frac percentiles if needed.
- Eval v3: 3 samples/melody, exact-melody rate, held-out metrics over valid outputs only (`valid_*`, `n_valid`),
  held-out onset density + rhythmic independence, Bach JSD and bigram diversity on exactly 30 valid outputs
  (blank if fewer). BACH_ref: JSD floor 0.268, diversity 0.327, independence 0.431, onset density 0.542.
- Report: bootstrap 95% CIs over melodies (ci_table.csv, ci_test.png), paired contrasts (paired_contrasts.csv),
  GRPO snapshots every 50 steps evaluated on test (results_snapshots.csv, snapshots_test.png).
- Listening: ratings.csv (10 listeners, shuffled per listener), INSTRUCTIONS.md; analysis `python src/listening.py`
  (CIs over listeners, favorites, pairwise).

## Weekend results (old eval format, test, 1 sample, T=0.7; superseded by final.sh re-evals)
| method | rules | valid | melody | parallels | crossing | leap | final chord |
|---|---|---|---|---|---|---|---|
| B1 sft_bach | 0.846 | 0.873 | 0.955 | 0.532 | 0.036 | 2.23 | 0.255 |
| B2 (200) | 0.952 | 0.971 | 0.987 | 0.854 | 0.044 | 1.82 | 0.206 |
| B3_v1 (1-ep warmup) | 0.828 | 0.422 | 0.470 | 0.998 | 0.620 | 4.54 | 0.010 |
| warmup_v2 (20 ep) | 0.917 | 0.696 | 0.766 | 0.975 | 0.574 | 5.47 | 0.059 |
| B3 (warmup_v2) | 0.992 | 0.980 | 0.987 | 0.988 | 0.592 | 4.50 | 0.078 |
(leap here includes the soprano; spacing was mis-normalized: see below.) Finding: B3 beats B2 on the rules
reward but its inner voices cross ~60% of the time (Bach 4%) and leap ~2x as far: reward hacking visible only
in held-out metrics. warmup_v2 reached 70% valid (< 90% target) but GRPO lifted B3 to 98% valid.

## Reward diagnostics (2026-11-23, 32 prompts x G=8, T=1.0)
- sft_bach: valid 0.43 at T=1. r_rhythm mean 0.414 ~= valid rate: it is ~1 whenever the output parses, so v1's
  rhythm term is effectively a second validity bonus (write-up point). sync_frac p90 0.032, max 0.129: the whole
  SFT distribution sits on r_sync's rising ramp (no saturation); r_sync within-group std 0.124, 15.6% zero-var
  groups. r_spicy_v2 within std 0.135, 0% zero-var. r_repeat never fires (94% zero-var): a guard, not a signal.
- warmup_v2: sync_frac bimodal (median 0, p75 0.45, p90 0.52: random warmup inner voices), so the band's upper
  side (falls to 0 at 0.70) is active for C3. r_spicy 28% zero-var.
- Decision: keep SYNC_BAND = (0.15, 0.35, 0.70); no other reward change.
- Fixed: spacing_violations_rate denominator (all-4-sounding steps) let it exceed 1 when the bass rests;
  now steps where S, A, T sound. report.sh time limit 2 h (exports ~4 min locally).

## Final chain (`bash slurm/final.sh`, after the diagnostics)
GRPO b2_rules_400 (resume), c2_custom_v1 (200, ablation), c2_custom_v2 (200), c2_custom_v2_400 (fork, 400),
c3_warmup_v2_custom_v2 (200); evals of B0, B1, B2, B2_400, B3_v1, B3, warmup checks, C2_v1, C2, C2_400, C3 on test
+ essen, BACH_ref, snapshot evals; then report.sh with exports + listening set. Old rows -> results_old1.csv.

## Environment facts
- Mac: torch 2.15.0, MPS. SafeEvent patch (src/config.py) is guarded to MPS only.
- Mac timings (fp32, MPS, old 331M-trainable setup): SFT smoke 124 s/step at micro-batch 2; GRPO step 1 = 133 s at G=4. A100 timings: unmeasured.
- LCC: see LCC_SETUP.md (source of truth). Everything in `$SCRATCH` (10 GB home quota): venv `$SCRATCH/venvs/satb312` (Python 3.13.3, torch 2.6.0+cu124), model `$SCRATCH/models/Qwen3-0.6B-Base`, repo `$SCRATCH/DeepKat`. Old glibc: wheels only; trl/datasets/pyarrow not installed (unused).
- requirements.txt pins transformers==5.22.2, peft==0.21.2 (verified installed on LCC); trl/datasets moved to requirements-optional.txt. pytest.ini sets pythonpath so plain `pytest` works.

## Decisions already made (do not relitigate)
Added 2026-11-19: music-token rows trained via trainable_token_indices (tied); keep the spaced text format with MAX_COMPLETION_TOKENS=540; GRPO KL reference = frozen starting checkpoint; keep the custom GRPO loop. SATB not TTBB; melody = Soprano; Qwen3-0.6B-Base with added pitch tokens; LoRA r=32 alpha=64; 4/4 only, 8th-note grid; split by tune; no data subsetting or step caps; DPO is stretch only; all full training on LCC; user handles all commits.

## Open issues
1. If warmup_v2 is still not format-valid, B3 and C3 are reward-hacking runs (the rules reward pays ~0.7 for
   invalid output). Report it as a finding (PLAN 6).
2. Optional, if time allows: 2-setting sweep of the custom bonus weights (PLAN Phase 6 allows at most 2); a second
   seed for B2/C2.
3. LCC's `tail` needs `-n N` with multiple files (`tail -18 a b` errors).

## Next steps
After final.sh finishes: user pastes `cat outputs/report/summary.md`. Check Gate 4 (B0-B3 on test), Gate 5 (C2/C3
curves + numbers), Gate 6 (results table + listening files). Then write-up material: copy outputs/report and
outputs/listening to the Mac (scp), render with MuseScore.
