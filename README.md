# DeepKat: post-training a small LLM to write SATB a cappella harmony

DeepKat post-trains **Qwen3-0.6B-Base** to harmonize an 8-bar melody for four voices
(soprano, alto, tenor, bass). The melody is given as the soprano; the model writes the alto, tenor and
bass. We compare two ways to start (imitating **Bach chorales** vs. a **format-only warmup**) and two
reinforcement-learning (GRPO) rewards: a **rules-only** reward (classic voice-leading rules) and a
**custom a cappella style** reward (syncopation and resolved dissonance on top of the rules).

CS 667 course project. Spec: [PLAN.md](PLAN.md). Cluster setup: [LCC_SETUP.md](LCC_SETUP.md).

**Status (2026-11-29): training and evaluation are complete.** All results below are final; the
report and presentation are being written from `outputs/report/`.

---

## 1. Results at a glance

Nottingham test melodies (102 eight-bar windows from 46 tunes never seen in training), 3 samples per
melody at temperature 0.7. Columns marked * are **held-out metrics**: no reward ever saw them, so they
are our check for reward hacking. Real Bach is scored on Bach's own (validation) melodies as a reference.

| Method | Start → training | Rules reward | Valid | Syncopation | Voices cross* | Leap* | Rhythmic indep.* | JSD from Bach* |
|---|---|---|---|---|---|---|---|---|
| Real Bach | (reference) | 0.98 | 100% | 0.025 | 4% | 2.3 | 0.43 | 0.27 (floor) |
| B0 | base model, 2-shot prompt | 0.04 | 0% | – | – | – | – | – |
| B1 | Bach SFT | 0.83 | 87% | 0.010 | 4% | 2.1 | 0.33 | 0.48 |
| B2 | Bach SFT → GRPO rules (200) | **0.95** | 98% | 0.011 | 5% | 1.6 | 0.30 | 0.67 |
| B2_400 | … continued to 400 steps | 0.95 | 98% | 0.025 | 4% | 1.8 | 0.47 | 0.74 |
| B3_v1 | 1-epoch warmup → GRPO rules | 0.82 | 39% | 0.031 | 66% | 7.2 | 0.92 | 0.99 |
| B3 | 20-epoch warmup → GRPO rules | 0.99 | 99% | 0.29 | **63%** | **6.8** | 0.95 | **0.98** |
| C2_v1 | Bach SFT → GRPO custom v1 | 0.92 | 98% | 0.046 | 4% | 1.8 | 0.45 | 0.65 |
| **C2** | Bach SFT → GRPO custom v2 (200) | 0.90 | 99% | **0.13** | 6% | 2.1 | **0.58** | 0.65 |
| **C2_400** | … continued to 400 steps | 0.93 | 98% | **0.19** | 6% | 2.0 | **0.63** | 0.74 |
| C3 | 20-epoch warmup → GRPO custom v2 | 0.99 | 97% | 0.26 | 56% | 7.7 | 0.95 | 0.99 |

**Findings** (95% bootstrap CIs over melodies, paired on the same melodies; full tables in
`outputs/report/paired_contrasts.csv`):

1. **SFT learns the task; the base model cannot.** B0 never produces a valid harmonization; Bach SFT
   is valid 87% of the time with Bach-like voice crossing and leap size.
2. **RL with the rules reward improves on imitation, at a stylistic cost.** B2 − B1: rules reward
   +0.13 [+0.11, +0.14], parallel fifths/octaves score +0.36, validity 87% → 98%, smoother lines
   (leap −0.59). But the final chord gets worse (−0.12 [−0.17, −0.07]) and the harmony moves away from
   Bach's vocabulary (JSD 0.48 → 0.67).
3. **Imitation is what keeps RL honest (reward hacking).** Runs started from the format warmup
   (B3, C3) score the *highest* reward of all (0.99), yet their inner voices cross 56–63% of the time
   (Bach: 4%), leap three times as far, and share almost no chord progressions with Bach (JSD 0.98).
   The reward is satisfied; the music is not. Only the held-out metrics reveal it.
4. **The a cappella reward works, and the held-out metrics confirm it.** C2 − B2: syncopation
   +0.117 [+0.107, +0.128] (≈11× B2, 5× Bach), and the held-out rhythmic-independence metric +0.28
   (0.30 → 0.58), with validity unchanged (99%) and voice crossing near Bach (6%). The cost is the
   predicted trade-off between rule-following and style: parallels score −0.18, rules reward −0.05.
5. **Reward design mattered.** Custom v1's rhythm term turned out to measure *validity*, not rhythm
   (see §3.4); C2_v1 barely syncopates (0.046). Custom v2 fixed this (+0.08 syncopation over v1).
6. **More steps help the custom reward but not the rules reward.** B2 → B2_400: rules reward flat
   (+0.001, n.s.) while exact-melody copying drops 8 points. C2 → C2_400: rules +0.025, parallels
   +0.08, syncopation +0.06, resolved dissonance +0.10 (0.42, Bach 0.44); cost: final chord −0.07.
   **C2_400 is the strongest a cappella model.**
7. **It generalizes.** The same pattern holds on the Essen folk corpus (51 melodies, never trained on).
8. **No mode collapse.** Chord-progression diversity rises with RL (B1 0.53 → C2_400 0.85).

Key figures (`outputs/report/figures/`): `ci_test.png` (all methods with CIs and the Bach reference),
`snapshots_test.png` (held-out metrics over GRPO training), `grpo_compare.png` (training curves),
`results_{test,essen}_{rules,style}.png`, per-run `grpo_<run>.png`, `sft_bach_loss.png`.

---

## 2. Data

| Data | Role | Split |
|---|---|---|
| Bach chorales (music21 corpus): 371 chorales, 257 usable in 4/4 → 708 eight-bar windows | SFT targets (real SATB) | **by chorale**: 231 train / 26 val chorales; ±2 semitone transpositions → 2,777 train / 339 val examples |
| Nottingham folk tunes: 1,034 tunes, 537 in 4/4 → 1,222 windows → filters (chords, tuplets, off-grid, range) → **1,018** after de-duplication | melodies only (no harmony): GRPO prompts + main test set | **by tune, 10% test**: test 102 windows / 46 tunes; RL train 916 / 370 tunes |
| Essen folk melodies: 51 windows | second test set (different corpus) | evaluation only |

Splitting by whole tune/chorale prevents leakage between overlapping windows; `tests/test_data.py`
checks there is no exact or transposed melody overlap between splits. Nottingham test melodies have no
"correct" harmonization, which is why the real-Bach reference row uses Bach val melodies.
Several windows can share one melody id (a 16- or 32-bar section yields 2–4 windows); exports name
files `<id>_w<j>` and confidence intervals resample by id (66 test sections), which is conservative.

## 3. Method

### 3.1 Format and model
- 8 bars of 4/4 on an 8th-note grid = 64 steps. Each step is one line `S A T B` of pitch tokens
  (`C4`, `F#5`, …), `_` (hold) or `.` (rest); `|` between bars. A completion is 525 Qwen tokens + EOS.
- 46 new pitch tokens (MIDI 36–81) are added to Qwen's vocabulary (151,669 → 151,715).
- LoRA r=32, α=64 on all linear projections, plus the 49 music-token embedding rows
  (`trainable_token_indices`, tied embeddings): 20.2M trainable parameters (3.3%), 81 MB adapters.
- bf16 on the A100; seed 2026 everywhere.

### 3.2 Starting points
- **Bach SFT (B1):** 2 epochs, 348 optimizer steps (~5 min on an A100); val loss 0.53 → 0.29.
  Gate 3 (≥ 90% valid on 50 Bach val melodies): **92%**, EOS 100%.
- **Format warmup:** synthetic examples (real melody as soprano, random in-range A/T/B) teach only the
  format. 1 epoch (19 steps) did not learn it (0% valid), so `warmup_v2` uses 20 epochs (380 steps;
  69% valid). B3/C3 start from `warmup_v2`; B3_v1 is the 1-epoch version.

### 3.3 GRPO (custom loop, `src/grpo.py`)
4 prompts × 8 samples per step at temperature 1.0; rewards standardized within each group of 8;
one gradient step per batch; k3 KL penalty (β = 0.02) to the frozen starting checkpoint; lr 1e-5;
200 steps (~1.7 h on an A100, ~30 s/step), and 400 for B2/C2 continuations. Adapter snapshots every
50 steps are evaluated on the test set to track held-out quality during training.

### 3.4 Rewards (`src/rewards.py`)
- **Rules:** `0.2·format + 0.2·range + 0.3·parallels + 0.3·melody`. Parallels are checked on quarter-note
  beats; melody = fraction of steps where the soprano matches the given melody.
- **Custom:** `rules + gate·(0.3·rhythm + 0.4·spicy) − 0.3·repeat`, with `gate = [rules ≥ 0.8]` so broken
  output earns no style bonus.
  - *spicy:* a 7th/9th above the chord's identified root (v2: also the 4th of a sus4) counts only if
    that voice then steps down 1–2 semitones onto a chord tone, capped at 6 per 8 bars.
  - *repeat:* penalty for reusing chord progressions beyond half the bars and for an inner voice stuck
    re-attacking one note.
  - *v1 rhythm:* fraction of off-beats where an inner voice moves. A pre-training diagnostic
    (`src/reward_diagnostics.py`) showed it equals 1 whenever the output parses (it saturates on 80%
    of real Bach), so it rewarded validity, not rhythm.
  - *v2 rhythm (`r_sync`):* fraction of off-beats where an inner voice attacks and holds across the
    next beat (syncopation; Bach 2.5%), **banded**: full credit at 15–35%, zero again at 70%, so
    "syncopate everything" earns nothing.
  - Anti-hacking unit tests: unresolved 7ths score 0; a repeated spicy trick is capped and penalized;
    syncopation on every off-beat earns nothing; a plain chorale gets ≈ the rules reward.

### 3.5 Evaluation (`src/eval.py`, `src/metrics.py`, `src/report.py`)
- **Reward-side:** rules reward and components, exact-melody rate, format-valid and EOS rates, custom
  reward terms.
- **Held-out (never in a reward), on valid outputs only:** voice crossing, spacing (> an octave between
  upper voices), mean leap (A/T/B), final-chord sanity, onset density, rhythmic independence,
  Jensen–Shannon divergence of transposition-invariant chord bigrams from Bach (Bach-likeness), and
  chord-bigram diversity (both on exactly 30 outputs so methods are comparable).
- **Statistics:** 95% cluster-bootstrap CIs over melodies and paired comparisons on the same melodies
  (`src/stats.py`); 2,000 resamples, seeded.

### 3.6 Methods
| ID | Start | RL reward | Purpose |
|---|---|---|---|
| B0 | base model, 2-shot | – | floor |
| B1 | Bach SFT | – | imitation only |
| B2 / B2_400 | Bach SFT | rules | does RL improve on imitation? |
| B3_v1 / B3 | format warmup (1 / 20 epochs) | rules | does imitation help RL? |
| C2_v1 | Bach SFT | custom v1 | reward-design ablation |
| C2 / C2_400 | Bach SFT | custom v2 | the a cappella reward |
| C3 | format warmup (20 epochs) | custom v2 | does imitation help RL (custom)? |

---

## 4. Repository layout
```
src/   config.py  data_prep.py  tokenizer.py  rewards.py  metrics.py  sft.py  warmup.py  grpo.py
       eval.py  report.py  stats.py  export.py  reward_diagnostics.py  listening.py (future work)
slurm/ sft.sh  warmup.sh  grpo.sh  eval.sh  eval_snapshots.sh  diagnostics.sh  report.sh
       checkpoint1.sh  final.sh  rerun_missing.sh   (the chains that produced the results)
tests/ 62 pytest tests (data, tokenizer, rewards incl. anti-hacking, GRPO loop, resume, eval, report, export)
data/processed/   melodies.jsonl, essen_melodies.jsonl, bach_windows.jsonl
outputs/          results.csv, eval_samples/, <run>/log.csv, report/, exports/ (checkpoints not committed)
```

## 5. Reproducing

### 5.1 Mac (development, tests, analysis)
```bash
python3 -m venv venv && source venv/bin/activate
pip install torch torchvision torchaudio && pip install -r requirements.txt
python -m pytest -q                      # 62 tests, ~1 min
```

### 5.2 LCC cluster (all training; Slurm, A100)
Everything lives in `$SCRATCH` (10 GB home quota); the OS is old (glibc 2.17), so install wheels only
with `uv`. Full notes in [LCC_SETUP.md](LCC_SETUP.md).
```bash
# one time
S=$SCRATCH; mkdir -p $S/bin $S/venvs $S/models $S/.cache
export PATH=$S/bin:$PATH UV_CACHE_DIR=$S/.cache/uv          # uv binary copied to $S/bin
cd $S && GIT_SSH_COMMAND="ssh -i ~/.ssh/id_ed25519_lcc" git clone git@github.com:mj-jones15/DeepKat.git
cd DeepKat && git config core.sshCommand "ssh -i ~/.ssh/id_ed25519_lcc"
hf download Qwen/Qwen3-0.6B-Base --local-dir $S/models/Qwen3-0.6B-Base
uv venv $S/venvs/satb312 --python 3.13.3 && source $S/venvs/satb312/bin/activate
uv pip install torch==2.6.0 --extra-index-url https://download.pytorch.org/whl/cu124
uv pip install --only-binary :all: -r requirements.txt
```
Pipeline (submit from `$SCRATCH/DeepKat`; every training job checkpoints and resumes on resubmit):
```bash
sbatch slurm/sft.sh                                       # B1 + Gate 3
RUN_NAME=warmup_v2 EPOCHS=20 sbatch slurm/warmup.sh       # format warmup
RUN_NAME=b2_rules REWARD_TYPE=rules INITIAL_CHECKPOINT=outputs/checkpoints/sft_bach sbatch slurm/grpo.sh
RUN_NAME=b3_warmup_v2_rules REWARD_TYPE=rules INITIAL_CHECKPOINT=outputs/checkpoints/warmup_v2 sbatch slurm/grpo.sh
sbatch slurm/diagnostics.sh                               # reward-signal check before C runs
bash slurm/final.sh      # B2_400, C2_v1, C2, C2_400, C3 + every eval + snapshots + exports + report
```
Monitoring: `squeue -u $USER`; logs in `outputs/slurm/`; failed jobs: `sacct -u $USER -S <date>`.

### 5.3 Analysis on the Mac
```bash
# download results (resumable; re-run if the connection drops)
rsync -avP --exclude checkpoints --exclude slurm --exclude exports \
  msjo242@lcc.uky.edu:/mnt/gpfs2_4m/scratch/msjo242/DeepKat/outputs/ ./outputs/
python -m src.report                                      # figures + tables -> outputs/report/
python -m src.export --method B1 --method C2_400          # MIDI + MusicXML -> outputs/exports/<method>/
python -m src.export --audition                           # one melody, every method + real Bach
open -a "MuseScore 4" outputs/audition/*/*.musicxml       # parts are SATB voices (choir playback)
```

---

## 6. Limitations and future work
- **One training seed per method.** CIs cover melody and sampling variation, not run-to-run variation.
- **Final-chord sanity is low for every model on folk windows** (0.18–0.34 vs 0.82 for Bach on Bach),
  likely because 8-bar windows do not always end on a cadence; use it to compare methods only.
- **Training length.** C2's reward was still rising at 400 steps, but its held-out Bach-likeness and
  final chord were slowly declining; all runs used a fixed, equal budget for a fair comparison.
- **Future work:** a blind listening study with singers (tooling ready: `src/export.py --listening`,
  `src/listening.py`); learning the style weights from pairwise preferences (Bradley–Terry); more seeds
  and longer runs; vocal percussion and syllables (needs new tokens).

## 7. Engineering notes (decisions and fixes worth knowing)
- Music tokens are trained via `trainable_token_indices` (tied, 81 MB) instead of `modules_to_save`
  (331M untied parameters, 3.8 GB adapters).
- GRPO: EOS-inclusive completion mask; k3 KL estimator (k1 has zero expected gradient); KL reference =
  frozen starting checkpoint; resume loads trainer state on CPU (RNG state must be a CPU tensor).
- Custom reward review fixed: bass-as-root chord analysis, a resolution check that always passed, the
  given soprano counted in the stuck-note penalty.
- Eval: batched generation (all prompts are exactly 150 tokens, so no padding; batched == unbatched
  greedy, verified); held-out metrics on valid outputs only; spacing rate denominator fixed.
- Slurm: chains use `--kill-on-invalid-dep=yes`; the model symlink step is race-safe (simultaneous job
  starts used to fail in 1 s with "File exists"); LCC's `tail` needs `-n N` with several files.
- Git: the user commits and pushes; never commit weights, checkpoints or `data/nottingham/`.
