import os
import glob
import json
import hashlib
import random
from collections import Counter, defaultdict
from typing import List, Dict, Tuple, Optional

from music21 import converter, corpus, stream, note, chord, meter, pitch, harmony, spanner, bar

from src.config import (
    SEED, TIME_SIGNATURE, STEPS_PER_BAR, TOTAL_BARS, TOTAL_STEPS,
    STEP_QUARTER_LENGTH, VOICE_RANGES, NOTTINGHAM_ABC_DIR,
    PROCESSED_DIR
)

# Sharp-based pitch names
PITCH_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

def midi_to_token(midi_val: int) -> str:
    """Convert MIDI number to note name with octave, sharps only."""
    name = PITCH_NAMES[midi_val % 12]
    octave = (midi_val // 12) - 1
    return f"{name}{octave}"

def token_to_midi(token: str) -> Optional[int]:
    """Convert token like 'C#4' to MIDI number. Returns None for '.', '_' or '|'."""
    if token in (".", "_", "|"):
        return None
    try:
        p = pitch.Pitch(token)
        return p.midi
    except Exception:
        return None

def get_time_signature(score: stream.Score) -> Optional[str]:
    """Extract time signature string from score (e.g. '4/4', '6/8')."""
    ts_list = score.recurse().getElementsByClass(meter.TimeSignature)
    if len(ts_list) > 0:
        return ts_list[0].ratioString
    return None

def format_melody_prompt(tokens_64: List[str]) -> str:
    """
    Format 64 tokens into:
    MELODY
    <8 bars of single tokens, one per line, with | after each bar>
    HARMONY
    (64 step lines + 7 bar lines | = 71 lines between MELODY and HARMONY)
    """
    lines = ["MELODY"]
    for bar_idx in range(TOTAL_BARS):
        bar_tokens = tokens_64[bar_idx * STEPS_PER_BAR : (bar_idx + 1) * STEPS_PER_BAR]
        for tok in bar_tokens:
            lines.append(tok)
        if bar_idx < TOTAL_BARS - 1:
            lines.append("|")
    lines.append("HARMONY")
    return "\n".join(lines) + "\n"

def format_completion(voices_tokens_64: List[List[str]]) -> str:
    """
    Format 4 voices into 64 step lines of 'S A T B' with | bar lines after every 8 steps.
    """
    lines = []
    for bar_idx in range(TOTAL_BARS):
        for step_in_bar in range(STEPS_PER_BAR):
            step_idx = bar_idx * STEPS_PER_BAR + step_in_bar
            s = voices_tokens_64[0][step_idx]
            a = voices_tokens_64[1][step_idx]
            t = voices_tokens_64[2][step_idx]
            b = voices_tokens_64[3][step_idx]
            lines.append(f"{s} {a} {t} {b}")
        if bar_idx < TOTAL_BARS - 1:
            lines.append("|")
    return "\n".join(lines) + "\n"

# Test split: about 10% of melody windows (PLAN 1a.8), whole tunes only, at least 50.
TEST_FRACTION = 0.10
MIN_TEST = 50


def melody_hash(tokens: List[str]) -> str:
    return hashlib.md5(" ".join(tokens).encode("utf-8")).hexdigest()


def dedup_windows(windows: List[Dict]) -> Tuple[List[Dict], Dict]:
    """
    Keep the first window for each exact token sequence. Records whether each dropped
    window duplicated a window of the same tune (e.g. the shared body of 1st/2nd-ending
    readings) or of a different tune (Nottingham near-duplicate tunes).
    """
    first_seen = {}
    kept, within, cross = [], 0, 0
    for w in windows:
        h = melody_hash(w["tokens"])
        if h in first_seen:
            if first_seen[h]["tune_id"] == w["tune_id"]:
                within += 1
            else:
                cross += 1
            continue
        w["hash"] = h
        first_seen[h] = w
        kept.append(w)
    return kept, {"dropped": within + cross, "within_tune": within, "cross_tune": cross}


def split_by_tune(windows: List[Dict], test_fraction: float, min_test: int) -> Tuple[List[Dict], List[Dict]]:
    """Shuffle tunes (seeded) and move whole tunes into test until it holds ~test_fraction of windows."""
    tune_to_w = defaultdict(list)
    for w in windows:
        tune_to_w[w["tune_id"]].append(w)
    tunes = sorted(tune_to_w)
    random.Random(SEED).shuffle(tunes)
    target = max(min_test, round(test_fraction * len(windows)))
    test, train = [], []
    for tid in tunes:
        (test if len(test) < target else train).extend(tune_to_w[tid])
    return test, train


def process_nottingham() -> Dict:
    """
    Section-aware Nottingham processing:
    - Split each tune at repeat barlines.
    - Slices sections of 8, 16, 24, 32 bars into consecutive 8-bar windows.
    - If alternate endings exist, linearizes into body + ending 1 and body + ending 2 (as separate windows).
    - Drops sections of any other length.
    - Filters: no chords in melody, no tuplets, 8th-grid aligned, Soprano range.
    - Deduplicates by hash of token sequence.
    - Tune-level split: test ~10% of windows (>= 50), whole tunes only.
    """
    random.seed(SEED)
    abc_files = sorted(glob.glob(os.path.join(NOTTINGHAM_ABC_DIR, "*.abc")))

    total_parsed = 0
    kept_4_4_tunes = 0
    dropped_non_4_4 = 0

    candidate_windows = []
    dropped_sections_length = 0

    for f in abc_files:
        fname = os.path.basename(f)
        op = converter.parse(f)
        for tune_idx, sc in enumerate(list(op.scores)):
            total_parsed += 1
            tune_id = f"{fname}_{tune_idx}"
            ts = sc.recurse().getElementsByClass(meter.TimeSignature)
            if not ts or ts[0].ratioString != "4/4":
                dropped_non_4_4 += 1
                continue
            kept_4_4_tunes += 1

            p = sc.parts[0] if sc.parts else sc
            raw_m = list(p.getElementsByClass("Measure"))
            if not raw_m:
                raw_m = list(sc.getElementsByClass("Measure"))
            if not raw_m:
                continue

            brackets = list(sc.recurse().getElementsByClass(spanner.RepeatBracket))
            m_to_bracket = {}
            for b in brackets:
                b_num = str(b.number)
                for el in b.getSpannedElements():
                    m_to_bracket[el] = b_num

            # Segment into sections based on repeat barlines and endings
            raw_sections = []
            curr_sec = []
            for i, m in enumerate(raw_m):
                curr_sec.append(m)
                is_boundary = False
                b_num = m_to_bracket.get(m)
                if b_num == "2":
                    if i + 1 == len(raw_m) or m_to_bracket.get(raw_m[i+1]) != "2":
                        is_boundary = True
                elif b_num != "1":
                    rb = m.rightBarline
                    if rb is not None:
                        if isinstance(rb, bar.Repeat) and rb.direction == "end":
                            is_boundary = True
                        elif hasattr(rb, "type") and rb.type in ("double", "final"):
                            is_boundary = True
                    if not is_boundary and i + 1 < len(raw_m):
                        next_lb = raw_m[i+1].leftBarline
                        if next_lb is not None and isinstance(next_lb, bar.Repeat) and next_lb.direction == "start":
                            is_boundary = True
                if is_boundary or i == len(raw_m) - 1:
                    raw_sections.append(curr_sec)
                    curr_sec = []

            for sec in raw_sections:
                if not sec:
                    continue
                # If section starts with a pickup measure (quarterLength < 4.0), drop pickup
                if sec[0].quarterLength < 3.99:
                    sec = sec[1:]
                if not sec:
                    continue

                sec_brackets = set(m_to_bracket.get(m) for m in sec if m in m_to_bracket)
                if "1" in sec_brackets and "2" in sec_brackets:
                    body = [m for m in sec if m_to_bracket.get(m) not in ("1", "2")]
                    end1 = [m for m in sec if m_to_bracket.get(m) == "1"]
                    end2 = [m for m in sec if m_to_bracket.get(m) == "2"]
                    r1 = body + end1
                    r2 = body + end2
                    for r, tag in [(r1, "end1"), (r2, "end2")]:
                        if len(r) in (8, 16, 24, 32):
                            for k in range(0, len(r), 8):
                                candidate_windows.append({
                                    "tune_id": tune_id,
                                    "file": fname,
                                    "measures": r[k:k+8],
                                    "tag": f"{tag}_part{k//8}"
                                })
                        else:
                            dropped_sections_length += 1
                else:
                    if len(sec) in (8, 16, 24, 32):
                        for k in range(0, len(sec), 8):
                            candidate_windows.append({
                                "tune_id": tune_id,
                                "file": fname,
                                "measures": sec[k:k+8],
                                "tag": f"simple_part{k//8}"
                            })
                    else:
                        dropped_sections_length += 1

    # Filter candidate windows
    dropped_chords = 0
    dropped_tuplets = 0
    dropped_grid = 0
    dropped_range = 0
    valid_windows = []

    for win in candidate_windows:
        chunk_m = win["measures"]
        notes_and_rests = [el for m in chunk_m for el in m.notesAndRests if not isinstance(el, harmony.ChordSymbol)]
        if any(el.isChord and not isinstance(el, harmony.ChordSymbol) for el in notes_and_rests):
            dropped_chords += 1
            continue
        if any(el.duration.tuplets for el in notes_and_rests):
            dropped_tuplets += 1
            continue

        grid_fail = False
        step_events = []
        for m_i, m in enumerate(chunk_m):
            m_off = m_i * 4.0
            for el in m.notesAndRests:
                if isinstance(el, harmony.ChordSymbol) or el.duration.isGrace:
                    continue
                el_off = m_off + float(el.offset)
                el_ql = float(el.quarterLength)
                step_start = round(el_off / 0.5)
                step_dur = round(el_ql / 0.5)
                if abs(el_off - step_start * 0.5) > 0.08 or abs(el_ql - step_dur * 0.5) > 0.08:
                    grid_fail = True
                    break
                midi = el.pitch.midi if el.isNote else -1
                step_events.append((step_start, step_dur, midi))
            if grid_fail:
                break

        if grid_fail or not step_events:
            dropped_grid += 1
            continue

        tokens_64 = ["."] * 64
        for s_start, s_dur, midi in step_events:
            if s_start >= 64:
                continue
            tok = "." if midi == -1 else midi
            tokens_64[s_start] = tok
            for st in range(s_start + 1, min(64, s_start + s_dur)):
                tokens_64[st] = "_" if midi != -1 else "."

        sounding_midis = [t for t in tokens_64 if isinstance(t, int)]
        if not sounding_midis:
            dropped_grid += 1
            continue

        min_m, max_m = min(sounding_midis), max(sounding_midis)
        s_low, s_high = VOICE_RANGES["S"]
        if (max_m - min_m) > (s_high - s_low):
            dropped_range += 1
            continue

        octave_shifts = [0, 12, -12, 24, -24]
        best_shift = None
        for sh in octave_shifts:
            if min_m + sh >= s_low and max_m + sh <= s_high:
                best_shift = sh
                break
        if best_shift is None:
            valid_shifts = [sh for sh in range(-36, 37) if min_m + sh >= s_low and max_m + sh <= s_high]
            if valid_shifts:
                valid_shifts.sort(key=lambda x: (abs(x), -x))
                best_shift = valid_shifts[0]

        if best_shift is None:
            dropped_range += 1
            continue

        final_tokens = [midi_to_token(t + best_shift) if isinstance(t, int) else t for t in tokens_64]
        win_id = f"{win['tune_id']}_{win['tag']}"
        valid_windows.append({
            "id": win_id,
            "tune_id": win["tune_id"],
            "file": win["file"],
            "tokens": final_tokens,
            "prompt": format_melody_prompt(final_tokens)
        })

    deduped, dup_stats = dedup_windows(valid_windows)
    dropped_dup = dup_stats["dropped"]
    test_windows, rl_train_windows = split_by_tune(deduped, TEST_FRACTION, MIN_TEST)

    os.makedirs(PROCESSED_DIR, exist_ok=True)
    melodies_path = os.path.join(PROCESSED_DIR, "melodies.jsonl")
    with open(melodies_path, "w") as f:
        test_ids = {w["id"] for w in test_windows}
        for win in deduped:
            split_tag = "test" if win["id"] in test_ids else "rl_train"
            row = dict(win)
            row["split"] = split_tag
            f.write(json.dumps(row) + "\n")

    splits_path = os.path.join(PROCESSED_DIR, "splits.json")
    splits_data = {
        "test": [w["id"] for w in test_windows],
        "rl_train": [w["id"] for w in rl_train_windows],
        "metadata": {
            "seed": SEED,
            "total_parsed": total_parsed,
            "kept_4_4": kept_4_4_tunes,
            "candidate_windows": len(candidate_windows),
            "dropped_sections_length": dropped_sections_length,
            "dropped_chords": dropped_chords,
            "dropped_tuplets": dropped_tuplets,
            "dropped_grid": dropped_grid,
            "dropped_range": dropped_range,
            "dropped_duplicates": dropped_dup,
            "dropped_duplicates_within_tune": dup_stats["within_tune"],
            "dropped_duplicates_cross_tune": dup_stats["cross_tune"],
            "final_unique_melodies": len(deduped),
            "test_tunes": len({w["tune_id"] for w in test_windows}),
            "rl_train_tunes": len({w["tune_id"] for w in rl_train_windows}),
            "test_count": len(test_windows),
            "rl_train_count": len(rl_train_windows)
        }
    }
    with open(splits_path, "w") as f:
        json.dump(splits_data, f, indent=2)

    return {
        "total_parsed": total_parsed,
        "kept_4_4": kept_4_4_tunes,
        "candidate_windows": len(candidate_windows),
        "dropped_sections_length": dropped_sections_length,
        "dropped_chords": dropped_chords,
        "dropped_tuplets": dropped_tuplets,
        "dropped_grid": dropped_grid,
        "dropped_range": dropped_range,
        "dropped_duplicates": dropped_dup,
        "dup_stats": dup_stats,
        "final_unique_melodies": len(deduped),
        "test_windows": test_windows,
        "rl_train_windows": rl_train_windows
    }

def process_essen() -> Dict:
    """Process Essen folksongs with same section-aware filter as secondary test set."""
    random.seed(SEED)
    essen = [r for r in corpus.search("essen") if "essenFolksong" in str(r.sourcePath)]
    # corpus.search order is not stable across runs; sort so the output file is deterministic
    essen.sort(key=lambda r: (str(r.sourcePath), str(getattr(r, "number", ""))))
    candidate_windows = []
    dropped_sections = 0

    for r in essen:
        sc = r.parse()
        tune_name = os.path.basename(str(r.sourcePath)) + f"_{getattr(r, 'number', '')}"
        ts = sc.recurse().getElementsByClass(meter.TimeSignature)
        if not ts or ts[0].ratioString != "4/4":
            continue
        p = sc.parts[0] if sc.parts else sc
        raw_m = list(p.getElementsByClass("Measure"))
        if not raw_m:
            raw_m = list(sc.getElementsByClass("Measure"))
        if not raw_m:
            continue
        brackets = list(sc.recurse().getElementsByClass(spanner.RepeatBracket))
        m_to_bracket = {}
        for b in brackets:
            b_num = str(b.number)
            for el in b.getSpannedElements():
                m_to_bracket[el] = b_num

        raw_sections = []
        curr = []
        for i, m in enumerate(raw_m):
            curr.append(m)
            is_boundary = False
            b_num = m_to_bracket.get(m)
            if b_num == "2":
                if i + 1 == len(raw_m) or m_to_bracket.get(raw_m[i+1]) != "2":
                    is_boundary = True
            elif b_num != "1":
                rb = m.rightBarline
                if rb is not None:
                    if isinstance(rb, bar.Repeat) and rb.direction == "end":
                        is_boundary = True
                    elif hasattr(rb, "type") and rb.type in ("double", "final"):
                        is_boundary = True
                if not is_boundary and i + 1 < len(raw_m):
                    next_lb = raw_m[i+1].leftBarline
                    if next_lb is not None and isinstance(next_lb, bar.Repeat) and next_lb.direction == "start":
                        is_boundary = True
            if is_boundary or i == len(raw_m) - 1:
                raw_sections.append(curr)
                curr = []

        for sec_i, sec in enumerate(raw_sections):
            if not sec:
                continue
            if sec[0].quarterLength < 3.99:
                sec = sec[1:]
            if not sec:
                continue
            l = len(sec)
            if l in (8, 16, 24, 32):
                for k in range(0, l, 8):
                    candidate_windows.append((f"essen_{tune_name}_sec{sec_i}_part{k//8}", tune_name, sec[k:k+8]))
            else:
                dropped_sections += 1

    valid_essen = []
    drops = Counter()
    range_drop_spans = []
    for win_id, tune_name, chunk_m in candidate_windows:
        notes_and_rests = [el for m in chunk_m for el in m.notesAndRests]
        if any(el.isChord for el in notes_and_rests):
            drops["chords"] += 1
            continue
        if any(el.duration.tuplets for el in notes_and_rests):
            drops["tuplets"] += 1
            continue
        grid_fail = False
        step_events = []
        for m_i, m in enumerate(chunk_m):
            m_off = m_i * 4.0
            for el in m.notesAndRests:
                if el.duration.isGrace:
                    continue
                off = m_off + float(el.offset)
                ql = float(el.quarterLength)
                st_start = round(off / 0.5)
                st_dur = round(ql / 0.5)
                if abs(off - st_start * 0.5) > 0.08 or abs(ql - st_dur * 0.5) > 0.08:
                    grid_fail = True
                    break
                midi = el.pitch.midi if el.isNote else -1
                step_events.append((st_start, st_dur, midi))
            if grid_fail:
                break
        if grid_fail or not step_events:
            drops["grid"] += 1
            continue
        tokens_64 = ["."] * 64
        for s_start, s_dur, midi in step_events:
            if s_start >= 64:
                continue
            tokens_64[s_start] = "." if midi == -1 else midi
            for st in range(s_start + 1, min(64, s_start + s_dur)):
                tokens_64[st] = "_" if midi != -1 else "."
        sounding = [t for t in tokens_64 if isinstance(t, int)]
        if not sounding:
            drops["grid"] += 1
            continue
        min_m, max_m = min(sounding), max(sounding)
        s_low, s_high = VOICE_RANGES["S"]
        if (max_m - min_m) > (s_high - s_low):
            drops["range"] += 1
            range_drop_spans.append((win_id, min_m, max_m))
            continue
        best_sh = None
        for sh in [0, 12, -12, 24, -24]:
            if min_m + sh >= s_low and max_m + sh <= s_high:
                best_sh = sh
                break
        if best_sh is None:
            valid_shs = [sh for sh in range(-36, 37) if min_m + sh >= s_low and max_m + sh <= s_high]
            if valid_shs:
                valid_shs.sort(key=lambda x: (abs(x), -x))
                best_sh = valid_shs[0]
        if best_sh is None:
            drops["range"] += 1
            continue
        final_tokens = [midi_to_token(t + best_sh) if isinstance(t, int) else t for t in tokens_64]
        valid_essen.append({
            "id": win_id,
            "tune_id": tune_name,
            "tokens": final_tokens,
            "prompt": format_melody_prompt(final_tokens),
            "split": "essen"
        })

    valid_count = len(valid_essen)
    valid_essen, dup_stats = dedup_windows(valid_essen)

    essen_path = os.path.join(PROCESSED_DIR, "essen_melodies.jsonl")
    with open(essen_path, "w") as f:
        for ex in valid_essen:
            f.write(json.dumps(ex) + "\n")

    return {
        "candidate_windows": len(candidate_windows),
        "dropped_sections": dropped_sections,
        "drops": dict(drops),
        "range_drop_spans": range_drop_spans,
        "valid_before_dedup": valid_count,
        "dup_stats": dup_stats,
        "valid_windows": len(valid_essen)
    }


def process_bach() -> Dict:
    """
    Robust Bach 4-part chorale window extraction:
    - Skips pickup measure cleanly.
    - Slices 8 bars (32 quarter lengths) with stride 2 bars (8 quarter lengths).
    - Quantizes 16th notes/off-grid notes when <= 5% of notes in window affected; drops otherwise.
    - Discards tuplets.
    - Ensures all 4 voices stay in their standard range.
    - Splits by chorale into train/val (~90/10).
    - Augments with -2..+2 semitones only if all voices stay in range.
    """
    random.seed(SEED)
    chorales = list(corpus.chorales.Iterator())

    chorale_level_drops = Counter()
    window_level_drops = Counter()

    base_windows = []
    voice_names = ["S", "A", "T", "B"]

    for ch_idx, ch in enumerate(chorales):
        if len(ch.parts) != 4:
            chorale_level_drops["not_4_parts"] += 1
            continue

        ts = get_time_signature(ch)
        if ts != "4/4":
            chorale_level_drops["not_4_4"] += 1
            continue

        parts = ch.parts
        flat_parts = [p.flatten() for p in parts]

        # Pickup handling: if measure 0 is partial, start offset begins after it
        first_m = parts[0].getElementsByClass("Measure")[0]
        pickup_len = 0.0
        if first_m.quarterLength < 4.0:
            pickup_len = float(first_m.quarterLength)
        elif first_m.paddingLeft > 0:
            pickup_len = float(first_m.paddingLeft)

        max_time = min(float(fp.highestTime) for fp in flat_parts)
        total_span = max_time - pickup_len
        if total_span < 32.0:
            chorale_level_drops["too_short_<8bars"] += 1
            continue

        start_offset = pickup_len
        ch_extracted = 0

        while start_offset + 32.0 <= max_time + 1e-4:
            end_offset = start_offset + 32.0

            all_window_notes = []
            has_tuplet = False

            for p_idx in range(4):
                fp = flat_parts[p_idx]
                v_notes = [
                    el for el in fp.notesAndRests
                    if el.isNote and (
                        (el.offset >= start_offset and el.offset < end_offset) or
                        (el.offset < start_offset and el.offset + el.quarterLength > start_offset)
                    )
                ]
                if any(el.duration.tuplets for el in v_notes):
                    has_tuplet = True
                    break
                all_window_notes.append(v_notes)

            if has_tuplet:
                window_level_drops["tuplet"] += 1
                start_offset += 8.0
                continue

            if any(len(vn) == 0 for vn in all_window_notes):
                window_level_drops["empty_voice"] += 1
                start_offset += 8.0
                continue

            # Check 16th notes / off-grid tolerance (<= 5% of notes in window)
            total_notes = sum(len(vn) for vn in all_window_notes)
            affected_notes = 0
            for vn in all_window_notes:
                for el in vn:
                    rel_off = float(el.offset) - start_offset
                    ql = float(el.quarterLength)
                    st_start = round(rel_off / 0.5)
                    st_dur = max(1, round(ql / 0.5))
                    if abs(rel_off - st_start * 0.5) > 0.08 or abs(ql - st_dur * 0.5) > 0.08 or ql < 0.5 - 1e-3:
                        affected_notes += 1

            if affected_notes / total_notes > 0.05:
                window_level_drops[">5%_16th_or_offgrid"] += 1
                start_offset += 8.0
                continue

            # Discretize voices to 64 steps
            voices_steps = []
            in_range = True

            for p_idx in range(4):
                vn = all_window_notes[p_idx]
                v_64 = ["."] * 64
                for el in vn:
                    rel_off = float(el.offset) - start_offset
                    ql = float(el.quarterLength)
                    st_start = max(0, min(63, round(rel_off / 0.5)))
                    st_dur = max(1, round(ql / 0.5))
                    midi = el.pitch.midi

                    low, high = VOICE_RANGES[voice_names[p_idx]]
                    if midi < low or midi > high:
                        in_range = False
                        break

                    v_64[st_start] = midi
                    for st in range(st_start + 1, min(64, st_start + st_dur)):
                        v_64[st] = "_"

                if not in_range:
                    break

                if v_64[0] == "_":
                    sounding = [el.pitch.midi for el in vn if el.offset <= start_offset < el.offset + el.quarterLength]
                    v_64[0] = sounding[0] if sounding else "."
                voices_steps.append(v_64)

            if not in_range:
                window_level_drops["out_of_range"] += 1
                start_offset += 8.0
                continue

            base_windows.append({
                "chorale_idx": ch_idx,
                "start_offset": start_offset,
                "voices_steps": voices_steps
            })
            ch_extracted += 1
            start_offset += 8.0

        if ch_extracted == 0:
            chorale_level_drops["all_windows_failed_filters"] += 1

    # Split by chorale (90/10)
    chorale_to_windows = defaultdict(list)
    for win in base_windows:
        chorale_to_windows[win["chorale_idx"]].append(win)

    contributing_chorales = sorted(list(chorale_to_windows.keys()))
    random.shuffle(contributing_chorales)

    n_val = max(1, round(0.10 * len(contributing_chorales)))
    val_chorales = set(contributing_chorales[:n_val])
    train_chorales = set(contributing_chorales[n_val:])

    # Augment -2..+2 semitones
    augmented_examples = []
    for win in base_windows:
        ch_idx = win["chorale_idx"]
        s_off = win["start_offset"]
        voices = win["voices_steps"]
        split = "val" if ch_idx in val_chorales else "train"

        for shift in [-2, -1, 0, 1, 2]:
            valid_shift = True
            shifted_tokens = []
            for p_idx, v_name in enumerate(voice_names):
                sounding = [t for t in voices[p_idx] if isinstance(t, int)]
                low, high = VOICE_RANGES[v_name]
                if min(sounding) + shift < low or max(sounding) + shift > high:
                    valid_shift = False
                    break
                v_toks = [midi_to_token(t + shift) if isinstance(t, int) else t for t in voices[p_idx]]
                shifted_tokens.append(v_toks)

            if not valid_shift:
                continue

            prompt_str = format_melody_prompt(shifted_tokens[0])
            comp_str = format_completion(shifted_tokens)
            ex_id = f"bach_{ch_idx}_off{int(s_off)}_s{shift}"

            augmented_examples.append({
                "id": ex_id,
                "chorale_idx": ch_idx,
                "start_offset": s_off,
                "shift": shift,
                "split": split,
                "prompt": prompt_str,
                "completion": comp_str,
                "s_tokens": shifted_tokens[0]
            })

    # Save to disk
    bach_path = os.path.join(PROCESSED_DIR, "bach_windows.jsonl")
    with open(bach_path, "w") as f:
        for ex in augmented_examples:
            f.write(json.dumps(ex) + "\n")

    train_exs = [ex for ex in augmented_examples if ex["split"] == "train"]
    val_exs = [ex for ex in augmented_examples if ex["split"] == "val"]

    return {
        "total_chorales": len(chorales),
        "chorale_drops": dict(chorale_level_drops),
        "window_drops": dict(window_level_drops),
        "base_windows": len(base_windows),
        "contributing_chorales": len(contributing_chorales),
        "train_chorales": len(train_chorales),
        "val_chorales": len(val_chorales),
        "augmented_examples": len(augmented_examples),
        "train_examples": len(train_exs),
        "val_examples": len(val_exs)
    }

if __name__ == "__main__":
    n_res = process_nottingham()
    e_res = process_essen()
    b_res = process_bach()
    print("\n=== NOTTINGHAM REPORT ===")
    print(f"Total tunes: {n_res['total_parsed']}, 4/4 kept: {n_res['kept_4_4']}")
    print(f"Candidate windows: {n_res['candidate_windows']}, Dropped sections: {n_res['dropped_sections_length']}")
    print(f"Drops: chords {n_res['dropped_chords']}, tuplets {n_res['dropped_tuplets']}, grid {n_res['dropped_grid']}, range {n_res['dropped_range']}")
    print(f"Duplicates dropped: {n_res['dup_stats']}")
    print(f"Final unique windows: {n_res['final_unique_melodies']}")
    test_t = {w['tune_id'] for w in n_res['test_windows']}
    train_t = {w['tune_id'] for w in n_res['rl_train_windows']}
    print(f"Test split: {len(n_res['test_windows'])} windows / {len(test_t)} tunes; "
          f"RL train split: {len(n_res['rl_train_windows'])} windows / {len(train_t)} tunes; shared tunes: {len(test_t & train_t)}")
    print("\n=== ESSEN SECONDARY TEST SET ===")
    print(f"Candidate windows: {e_res['candidate_windows']}, dropped sections (bad length): {e_res['dropped_sections']}")
    print(f"Drops: {e_res['drops']}; valid before dedup {e_res['valid_before_dedup']}; dups {e_res['dup_stats']}; final {e_res['valid_windows']}")
    for wid, lo, hi in e_res["range_drop_spans"]:
        print(f"  range drop {wid}: MIDI {lo}-{hi} (span {hi - lo} > 21)")
    print("\n=== BACH SFT REPORT ===")
    print(f"Total chorales: {b_res['total_chorales']}")
    print(f"Contributing chorales: {b_res['contributing_chorales']}")
    print(f"Train chorales: {b_res['train_chorales']}, Val chorales: {b_res['val_chorales']}")
    print(f"Base 8-bar windows: {b_res['base_windows']}")
    print(f"Total augmented examples: {b_res['augmented_examples']} (train: {b_res['train_examples']}, val: {b_res['val_examples']})")

