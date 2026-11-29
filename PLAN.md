# PLAN.md — Post-Training a Small LLM for SATB A Cappella Harmonization

> **FOR THE CODING AGENT:** Read this entire file before writing code. Work one phase at a time. At every **GATE**, stop, print the requested numbers, and wait for the user. Do **not** change anything under "Fixed design decisions" without asking. If something here is wrong or impossible (e.g. a library behaves differently on Apple Silicon), say so and propose a change instead of silently working around it.

---

## 0. Goal and Requirements

**Course:** CS 667 Sequential Decision Making (half-semester project; topic: post-training an LLM).

**Goal:** Post-train a small LLM to turn an **8-bar single-line melody** into **four-part SATB writing** in a rhythmic, colorful, a cappella-inspired style. The melody is assigned to the **Soprano** line; the model writes Alto, Tenor, Bass.

**What the project compares** (all evaluated on the same held-out melodies):

| ID | Method | Reward during RL | Role |
|----|--------|------------------|------|
| B0 | Base model, no post-training | n/a | floor |
| B1 | Bach SFT only | n/a | imitation-only baseline |
| B2 | Bach SFT -> GRPO | rules-only | standard pipeline (Checkpoint 1) |
| B3 | Format-warmup only -> GRPO (no Bach) | rules-only | does imitation help or hurt? (Checkpoint 1) |
| C2 | Bach SFT -> GRPO | **custom style reward** | my contribution |
| C3 | Format-warmup only -> GRPO | **custom style reward** | my contribution |
| (stretch) B4 | Bach SFT -> DPO | n/a (preference pairs) | baseline; professor said DPO is not traditional RL; **do not build unless told** |

**Expected findings to look for (report honestly, including negatives):** reward hacking, trade-offs between rule-following and stylistic novelty, whether imitation (Bach SFT) helps or hurts RL.

**Deliverables:** working repo, `outputs/results.csv` (all methods x all metrics), exported MIDI + MusicXML samples, short write-up material.

**Priority order (cut from the bottom if time runs out):**
1. Data + tokenizer with lossless round trip
2. Rules reward + held-out metrics
3. B0, B1, B2, B3
4. Custom reward + C2, C3
5. Eval and export (MIDI + MusicXML)
6. Stretch: B4 (DPO)

---

## 1. Fixed design decisions (do not relitigate)

- **Time signature:** 4/4 only. **Grid:** 8th notes. **8 bars = 64 steps.**
- **Melody = Soprano.** The model must output all four voices (S included), and the S line must match the melody (this is a rules-reward component).
- **Seed:** `SEED = 2026` everywhere. One run per configuration (course norm). Interpret differences cautiously.
- **Model:** `Qwen/Qwen3-0.6B-Base` (smallest Qwen3; ~0.6B params). Reasons: base model avoids Qwen3's thinking-mode chat template; we use a plain-text prompt format. **Optional later swap** (only if the user asks): `Qwen/Qwen3.5-0.8B-Base` (hybrid Gated DeltaNet architecture; riskier on Apple Silicon).
- **No chat template.** Plain-text prompt/completion. SFT loss on the completion only.
- **Training library:** Hugging Face `transformers` + `trl` + `peft` (LoRA). **No Ollama, no vLLM, no bitsandbytes** (not available/usable on Mac). Ollama is inference-only and is not part of this project.
- **Compute split:** develop and smoke-test locally on the user's MacBook M2 (MPS backend, 16 GB). **Full training runs (SFT, GRPO) run on UK LCC (CUDA)**, pulled from a private GitHub repo, because measured M2 speeds make the full pipeline too slow locally (see 2.6). All code must be device-agnostic (cuda > mps > cpu).
- **Rewards are computed in pure Python directly on the token sequence** (fast). MuseScore is **only** used at the end to render samples; never call it inside training.

---

## 2. Resources or Instructions

### 2.1 Environment (macOS, Apple Silicon)
- Python venv already exists with `music21` installed. Add: `torch transformers trl peft datasets accelerate numpy pandas pytest tqdm huggingface_hub`.
- Device: `torch.device("mps")` if `torch.backends.mps.is_available()` else CPU. Set `PYTORCH_ENABLE_MPS_FALLBACK=1` in every entry point.
- Avoid: `torch.compile`, flash-attn, bitsandbytes/QLoRA, vLLM (`use_vllm=False`), `dataloader_num_workers>0`. Use `attn_implementation="sdpa"`.
- Dtype: start with **float32** for smoke tests; try **bfloat16** afterwards and keep it only if loss/outputs stay sane.
- **First action:** run `sysctl hw.memsize` and `python -c "import torch; print(torch.__version__, torch.backends.mps.is_available())"` and report RAM + MPS status.
- Use **LoRA** (rank 32, alpha 64, all linear projection layers), not full fine-tuning, to fit memory.

### 2.2 Model location
Download once into the project (gitignored) and load by path so paths are deterministic:
```
huggingface-cli download Qwen/Qwen3-0.6B-Base --local-dir models/Qwen3-0.6B-Base
```
(Verify the exact repo id on huggingface.co first; if `-Base` does not exist, use `Qwen/Qwen3-0.6B` with plain-text prompts and report that.)

### 2.6 Compute split and LCC workflow
- **Why LCC:** measured on the M2: SFT about 11.8 s/example; batched generation about 19 s per group of 8 samples. By estimate (not measured), one GRPO step is about 2 minutes, so each GRPO run is roughly 7 h and the four GRPO runs (B2, B3, C2, C3) would take over 30 h locally. A CUDA GPU should be an order of magnitude faster.
- **Repo:** private GitHub repo with `requirements.txt` (pin `transformers`, `trl`, `peft` to the exact versions working in the local venv, via `pip freeze`; list `music21`, `datasets`, `accelerate`, `numpy`, `pandas`, `tqdm`, `matplotlib`, `pytest`, `huggingface_hub`; leave **`torch` out**, since the Mac and LCC CUDA builds differ, and document the per-machine torch install in README.md). Clone `nottingham-dataset` only if a script needs to regenerate data; otherwise use the committed processed files.
- **Device-agnostic code:** device = cuda if available, else mps, else cpu. The SafeEvent patch is MPS-only (keep it guarded). Dtype: bf16 on GPUs that support it (A100 or newer), otherwise fp16 with grad scaling or fp32. Batch size, gradient accumulation, and dtype are CLI/config options, not hardcoded.
- **Slurm:** put job scripts in `slurm/` (one each for SFT, warmup, GRPO, eval) with checkpointing and resume-from-checkpoint so a walltime limit does not lose work. Download model weights on a node with internet access before submitting jobs. Log all runs to `outputs/<run_name>/`.
- **LCC specifics (confirmed 2026-11-19):** login `ssh msjo242@lcc.uky.edu` (campus network or UK VPN); Slurm; GPU account `gel_rhu285_f26cs667`; partition `A2V80_ICE56M256_L` (A100 80GB PCIe, 2 GPUs per node, driver 550.54.14, bf16 supported); alternates `H8V141_SAP112M2000_L` (probably H200) and `V4V32_CAS40M192_L` (V100 32GB, no bf16); `_L` GPU partitions allow at most 3 days. Compute nodes **have internet** (huggingface.co reachable). Python 3.10.12, torch 2.6.0+cu124, venv `~/venvs/satb`, model at `~/satb-models/Qwen3-0.6B-Base` (symlink to `models/Qwen3-0.6B-Base`). Repo: `git@github.com:mj-jones15/DeepKat.git` (read-only deploy key on LCC). Never run pytest or training on the login node; use `srun`/`sbatch`.
- **Workflow:** smoke-test every script locally (20 SFT steps, 5 GRPO steps) before submitting; then run on LCC; then copy results (`log.csv`, adapter weights, samples) back for evaluation and plotting.

### 2.3 Data sources
| Source | Location | Use |
|--------|----------|-----|
| **Nottingham** (ABC) | `data/nottingham/` (already cloned from github.com/jukedeck/nottingham-dataset). **Use ALL 14 files in `ABC_cleaned/`** (ashover, hpps, jigs, morris, playford, reelsa-c, reelsd-g, reelsh-l, reelsm-q, reelsr-t, reelsu-z, slip, waltzes, xmas). Glob them; do not hardcode one file. Never modify raw files. | RL prompts + eval |
| **Essen Folksong** | bundled in music21: `[r for r in corpus.search('essen') if 'essenFolksong' in str(r.sourcePath)]` (~415 tunes). Mostly not 4/4; a bonus source. | RL prompts + eval |
| **Bach chorales** | bundled in music21 (`corpus.chorales.Iterator()` or `corpus.getBachChorales()`; verify which works). No separate download. | SFT data |

### 2.4 Final-stage tooling
MuseScore 4 (installed by user). CLI (verify path/flags with `--help`):
`/Applications/MuseScore\ 4.app/Contents/MacOS/mscore -o out.mp3 in.musicxml`

### 2.5 Repo layout
```
satb-rl/
  PLAN.md
  requirements.txt
  models/            # HF weights (gitignored)
  data/
    nottingham/      # raw clone (read-only)
    processed/       # melodies.jsonl, bach_windows.jsonl, splits.json
  src/
    config.py        # SEED, ranges, grid constants, paths, device helper
    tokenizer.py     # music21 <-> token strings
    data_prep.py     # Nottingham/Essen -> melody prompts; Bach -> 8-bar windows
    rewards.py       # rules_reward(), custom_reward(), component scores
    metrics.py       # held-out metrics (never used in any reward)
    sft.py
    grpo.py          # TRL GRPOTrainer wrapper (+ fallback loop if needed)
    dpo.py           # STRETCH only
    eval.py          # generate on held-out melodies, score, write results.csv
    export.py        # tokens -> MIDI + MusicXML (sung SATB voices)
  tests/             # pytest: tokenizer round trip, reward unit tests
  outputs/           # checkpoints, logs, samples, results.csv
```

---

## 3. Token format (spec)

- One line per 8th-note step: `S A T B` (four space-separated tokens).
- Pitch token = note name with octave, **sharps only** (e.g. `C5`, `F#3`); flats are normalized to sharps (known limitation; MusicXML will show sharps).
- `_` = hold previous pitch in that voice (continuation, not a new attack). `.` = rest. Step 0 of a voice cannot be `_`.
- A single line `|` is inserted after every 8 steps (bar lines) so the model can count bars. 64 step lines + 7 bar lines.
- **Prompt (plain text):**
```
MELODY
<8 bars of single tokens, one per line, with | after each bar>
HARMONY
```
- **Completion:** the 64 step lines (with `|` bars) followed by the tokenizer's EOS token.
- **Ranges (inclusive, MIDI-based):** S C4–A5, A F3–D5, T C3–A4, B C2–D4.

**GATE 0 (token budget):** measure mean completion length in Qwen tokens on 100 Bach windows. Target <= ~450 tokens. If over, switch to **added special tokens** (one new vocabulary token per pitch, plus `_`, `.`, `|`, newline-free format), with LoRA `modules_to_save` for the embedding/output layers. Report which mode was chosen and why, then continue.

---

## 4. Phases

### Phase 0 — Setup
1. Create venv deps, repo layout, `config.py` (constants above), `.gitignore` (`models/`, `data/nottingham/`, `outputs/checkpoints/`, `__pycache__/`). **Commit the small processed files** (`data/processed/*.jsonl`, `splits.json`) so LCC runs use identical data.
2. Download model; smoke test: load on MPS, generate 20 tokens, print speed.
3. **GATE:** report RAM, MPS status, tokens/sec for generation.

### Phase 1 — Data (starts from raw Nottingham clone, nothing filtered yet)
**1a. Melody prompts (Nottingham + Essen):**
1. Inventory: parse every tune in all 14 Nottingham ABC files (each file is an `Opus`; iterate `opus.scores`) and the Essen list. Print counts per file and per time signature.
2. Keep only tunes whose **time signature is 4/4** (exclude jigs/6-8, waltzes/3-4, etc. automatically by this filter; do not exclude files by name).
3. Extract the single melodic line (first part, flattened). Drop tunes with simultaneous notes, tuplets/triplets, or onsets/durations not representable on the 8th grid (after rounding, drop if more than a few percent of notes are altered; report how many were dropped and why).
4. **Anacrusis (pickup) handling:** if the first measure is partial, drop it so windows start on a full downbeat. In a tune with a pickup, the final written measure is also partial (pickup + final measure = one bar), so **treat that final partial measure as a full final bar and pad it with rests**. A 16-bar tune with a pickup therefore has 16 bars, not 15. (Likely cause of the 14- and 15-bar sections seen in the section-length histogram, **to be verified first**: print written-measure durations in quarterLengths for 3 such tunes. If the hypothesis is wrong, report what the real cause is before fixing anything.)
5. **Section-aware windowing (never use raw written measures):** split each tune at repeat barlines; a repeated section with alternate endings gives one reading per ending (body + ending 1, body + ending 2; never both endings in one window); never straddle a section boundary. A section of 8, 16, 24, or 32 bars is cut into consecutive 8-bar windows; any other length is dropped and reported with a histogram of section lengths.
6. Transpose each melody by the smallest shift (preferring whole octaves) that fits Soprano range C4–A5; drop if impossible.
7. **Deduplicate** (hash of the token sequence; Nottingham has near-duplicate tunes).
8. **Split by tune, not by window** (both halves of a tune stay together): `test` (about 10%, minimum 50 melodies, never touched during RL training) / `rl_train` (rest). Save `data/processed/melodies.jsonl` + `splits.json`.
9. **GATE:** report total tunes parsed, kept after each filter, final `rl_train` / `test` counts, and 3 printed example prompts.

**1b. Bach SFT windows:**
1. Load all 4-part chorales; keep 4/4 only; require exactly 4 parts mapped to S, A, T, B.
2. Quantize to the 8th grid. Discard windows containing notes shorter than an 8th or triplets (report how many chorales/windows survive).
3. Slide 8-bar windows aligned to barlines (stride 2 bars). Skip a pickup measure.
4. Augment by transposing −2..+2 semitones **only if all four voices stay in range**.
5. Split by **chorale** into train/val (90/10).
6. Build SFT examples (prompt = melody from the S line, completion = full 4-voice text). Save `bach_windows.jsonl`.
7. **GATE:** report number of chorales, windows, and examples after augmentation.

### Phase 2 — Tokenizer + round trip (`tokenizer.py`)
- `score_to_tokens` / `tokens_to_score` (music21), plus `parse_completion(text)` that returns a structured result or specific parse errors (needed by the reward).
- `tests/test_tokenizer.py`: round trip 20 Bach windows and 20 melodies (tokens -> score -> tokens equal; MIDI pitches and onsets preserved, ignoring the sharps-only spelling).
- **GATE 1:** all round-trip tests pass.

### Phase 3 — Rewards and metrics (`rewards.py`, `metrics.py`; see Section 5)
- Implement `rules_reward(melody_tokens, completion_text) -> dict` returning the scalar and each component. Implement `custom_reward(...)`.
- Unit tests with hand-built examples: a clean chorale passes; deliberate parallel 5ths score low; out-of-range notes score low; wrong soprano scores low; malformed text scores 0.
- **GATE 2:** mean `rules_reward` on Bach val windows >= 0.9 (Bach should satisfy the rules). If not, the reward is wrong; fix before any training.

### Phase 4 — B0 and B1 (SFT)
- B0: evaluate the untouched base model with a 2-shot prompt (two Bach examples in the prompt) on the test melodies (zero-shot will just produce 0; report both if cheap).
- `sft.py`: TRL `SFTTrainer`, prompt/completion format, completion-only loss, LoRA (r=32, alpha=64), lr 2e-4, effective batch 16 via gradient accumulation, max length per Gate 0, 2–3 epochs or a step cap (see below). Log train/val loss.
- **Smoke test first (locally, 20 steps):** report seconds/step and peak memory. **Do not subset or cap the data to save time:** use all augmented SFT examples for 2–3 epochs. Run the full SFT on LCC (Section 2.6). Measured on the M2: about 11.8 s per example (about 9 h per epoch), so it is not run locally.
- **GATE 3:** after SFT, on 50 val melodies sample at T=0.7: **format-valid rate >= 90%**. If not, debug data/format before any RL.
- Save the adapter at `outputs/checkpoints/sft_bach/`.

### Phase 5 — GRPO baselines B2, B3 (rules-only reward)
- Warmup for B3: build **~300 synthetic format-valid examples** (take `rl_train` melodies, set S = melody, fill A/T/B with random in-range pitches/holds; purely teaches the format, no musical content). Short SFT (~1 epoch) -> `outputs/checkpoints/warmup/`.
- `grpo.py`: TRL `GRPOTrainer`, `use_vllm=False`, reward function = `rules_reward` scalar. Starting config: group size 8, temperature 1.0, lr 1e-5 (LoRA), KL coefficient beta 0.02 (reference = adapter-disabled base of the starting checkpoint), prompts drawn from `rl_train`. Max completion length from Gate 0.
- **Smoke test first:** 5 GRPO steps; report seconds/step, peak memory, and mean reward. Then choose group size/steps from the smoke-test timing and report the estimated wall time per run; runs execute on LCC (Section 2.6).
- **Fallback rule:** if `GRPOTrainer` does not work on MPS after reasonable effort, write a compact custom GRPO loop (sample G completions per prompt, standardize rewards within group, clipped policy-gradient loss with token-level log-probs, KL to reference). Do not spend more than ~1 hour fighting TRL; tell the user first.
- Log every N steps: mean reward, each reward component, format-valid rate, mean completion length, KL.
- **GATE 4:** B2 and B3 learning curves exist (reward vs step). Print final mean reward on `test` melodies for B0, B1, B2, B3.

### Phase 6 — Custom reward runs C2, C3
- Same as Phase 5 with `custom_reward`. Same step budget as B2/B3 for a fair comparison. At most a 2-setting sweep of the bonus weights; otherwise leave them.
- Save a few raw samples from early, mid, and late training for each run (reward-hacking evidence is a result).
- **GATE 5:** curves + final numbers for C2, C3.

### Phase 7 — Evaluation and export (`eval.py`, `export.py`)
- For each method B0–C3: generate on all `test` melodies (T=0.7, 1 sample each, SEED 2026). Compute reward components and **held-out metrics** (Section 5.3). Append one row per method to `outputs/results.csv`.
- `export.py`: tokens -> music21 -> `.mid` and `.musicxml` (parts are SATB voices, so MuseScore plays them as a choir). An audition set puts one test melody harmonized by every method next to a real Bach chorale, for qualitative listening by the user.
- **GATE 6:** results table printed; exports exist.

### Stretch — DPO (B4): do not start unless the user says so.

---

## 5. Reward and metric specs

### 5.1 Rules-only reward (used by B2, B3 and inside the custom reward)
Parse the completion; steps that cannot be parsed count as violations. Final score in [0,1]:

`r_rules = 0.2*format + 0.2*range + 0.3*parallels + 0.3*melody`

- **format:** fraction of the 64 expected step lines that are valid (4 valid tokens, `_` not at step 0 of a voice). If nothing parses, `r_rules = 0` and stop.
- **range:** fraction of sounding notes (attacks and holds) inside each voice's range.
- **parallels:** sample the chord at each **quarter-note beat** (even steps; checking every 8th would falsely flag normal passing tones). For each of the 6 voice pairs and each consecutive beat pair: violation if both voices moved (similar motion) and the interval class mod 12 is 7 at both beats (parallel 5ths) or 0 at both beats (parallel octaves/unisons, distinct from a held unison). Score = `1 - min(1, violations / 8)`.
- **melody:** fraction of 64 steps where the S token equals the prompt melody token.

### 5.2 Custom style reward (my contribution)
`r_custom = r_rules + gate * (0.3*r_rhythm + 0.4*r_spicy) - 0.3*r_repeat`, where `gate = 1 if r_rules >= 0.8 else 0` (no style bonus for broken music).

- **r_rhythm:** over off-beat steps (odd indices), fraction where at least one of A/T/B attacks a **new pitch** (different from that voice's previous sounding pitch); re-attacking the same pitch does not count. Capped: `min(1, fraction / 0.35)`.
- **r_spicy:** count "spicy" chords at beats (a chord containing a 7th or 9th above its identified root; use music21 chord methods or a small pitch-class template table), but credit one **only if it resolves**: at the next beat, the voice holding the 7th/9th moves **down by step (1–2 semitones)** to a chord tone of the next chord. Score = `min(1, resolved_spicy / 6)` (cap).
- **r_repeat:** penalty for repetition: fraction of chord bigrams (consecutive beat pitch-class sets) that already appeared earlier in the 8 bars, minus 0.5, floored at 0; plus penalty if any voice re-attacks the same pitch on more than 3 consecutive steps.
- **Required unit tests (anti-hacking):** all-7th chords with no resolution score low; re-attacking one note every step scores low; one repeated spicy chord cannot exceed its cap; a plain consonant chorale scores about `r_rules` with near-zero bonus.

**v2 (approved by the user 2026-11-23; v1 above is kept as the C2_v1 ablation).** Same formula and weights, two changes:
`r_custom_v2 = r_rules + gate * (0.3*r_sync + 0.4*r_spicy_v2) - 0.3*r_repeat`
- **r_sync** replaces r_rhythm, which saturates (= 1.0) on 80% of real Bach windows and so gives GRPO no signal from a Bach start. `sync_frac` = fraction of off-beats where an A/T/B voice attacks and holds across the next beat (Bach: 2.5%). Banded, not "more is better": rises 0 -> 1 up to 15%, 1 until 35%, back to 0 at 70% (no credit for syncopation without a pulse).
- **r_spicy_v2** also credits a resolved 4-3 suspension (the 4th of a sus4 chord stepping down 1-2 semitones to a chord tone).
- Chosen after a within-group reward-variance check on the C2/C3 starting checkpoints (`src/reward_diagnostics.py`). Held-out metrics stay out of every reward; held-out rhythm descriptors (onset density, rhythmic independence) were added to check r_sync.

### 5.3 Held-out metrics (NEVER used in any reward; report next to reward components, which are labeled as "reward-side")
- Voice crossing rate and spacing violations (adjacent upper voices more than an octave apart).
- Mean absolute leap size per voice (voice-leading smoothness).
- Final-chord sanity: last beat is a consonant triad containing the final soprano note.
- Chord-bigram divergence from the Bach chorale distribution (Bach-likeness; lower = more Bach-like).
- Format-valid rate and mean completion length.

---

## 6. Monitoring or Feedback

- Every run writes `outputs/<run_name>/log.csv` (per-step reward components, format-valid rate, loss, KL, sec/step) and one row to `outputs/results.csv` (method, reward type, seed, steps, reward components, held-out metrics).
- Plot reward vs. step per run (`matplotlib`) into `outputs/plots/`.
- **If reward rises but held-out metrics worsen, that is reward hacking: keep the plots and samples; it is a finding, not a bug.**
- **Ask the user before:** adding dependencies beyond Section 2.1, changing any Section 1 decision, changing Gate thresholds, or starting DPO.

## 7. Rules of engagement for the agent
1. One phase at a time; stop at each GATE and report real numbers (no "should work").
2. Smoke-test before every long run; report seconds/step and memory first.
3. Write pytest tests for tokenizer and rewards; run them before training.
4. **Git:** the user created the GitHub repo and handles commits and pushes. Do not commit at the end of each phase and never push. Tell the user when a milestone is worth committing (what changed, suggested message). You may make a local commit yourself only for a simple bug fix. Never run `git init` or change remotes; if the folder is not connected to the user's repo, say so. Never commit model weights or checkpoints (small processed data files are committed on purpose).
5. Keep all randomness seeded (`SEED=2026`) and record the seed in every log.
6. Keep code simple and readable; the user will explain it in a write-up.
7. If blocked more than ~30 minutes on one problem, stop and summarize the options for the user.

## 8. Future work (beyond this project)
- **Blind listening study with singers.** Rate each method's harmonizations (musicality, singability, a cappella feel) without knowing which method made them. Tooling is in the repo (`python src/export.py --listening` builds randomly named clips, an answer key and a shuffled rating sheet; `python src/listening.py` analyzes the ratings with CIs over listeners).
- **Learned style weights (Bradley-Terry).** Fit the custom-reward weights from pairwise preferences instead of hand-setting them.
- **More seeds and longer runs** (C2's custom reward was still rising at 400 steps).
- **Vocal percussion / syllables**, which would need new tokens or a percussion track.
