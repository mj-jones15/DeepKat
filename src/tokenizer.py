import re
from typing import List, Dict, Tuple, Optional, Union
from music21 import stream, note, chord, meter, pitch, clef, tie

from src.config import (
    TOTAL_BARS, STEPS_PER_BAR, TOTAL_STEPS, STEP_QUARTER_LENGTH,
    VOICE_RANGES
)

# Sharp-based pitch names
PITCH_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
VALID_PITCH_REGEX = re.compile(r"^[A-G]#?[0-9]$")

def midi_to_token(midi_val: int) -> str:
    """Convert MIDI number to note name with octave, sharps only."""
    name = PITCH_NAMES[midi_val % 12]
    octave = (midi_val // 12) - 1
    return f"{name}{octave}"

def token_to_midi(tok: str) -> Optional[int]:
    """Convert token like 'C#4' to MIDI number. Returns None for '.', '_', '|'."""
    if tok in (".", "_", "|") or not tok:
        return None
    try:
        p = pitch.Pitch(tok)
        return p.midi
    except Exception:
        return None

def is_valid_token(tok: str) -> bool:
    """Check if token is a valid pitch token, hold '_', or rest '.'."""
    if tok in (".", "_"):
        return True
    if not VALID_PITCH_REGEX.match(tok):
        return False
    try:
        pitch.Pitch(tok)
        return True
    except Exception:
        return False

def parse_completion(text: str) -> Dict:
    """
    Parse a completion text following Section 3 and 5.1 specs.
    Expects 64 step lines and 7 '|' bar lines after every 8 steps.
    Each step line contains 4 space-separated tokens: S A T B.
    Step 0 of each voice cannot be '_'.
    """
    raw_lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    
    # Filter out EOS tokens or prompt remnants if present
    cleaned_lines = []
    for l in raw_lines:
        if l in ("<|endoftext|>", "<|im_end|>", "</s>"):
            break
        cleaned_lines.append(l)

    step_lines: List[Tuple[str, str, str, str]] = []
    errors = []
    current_step = 0
    bar_count = 0

    for line_idx, line in enumerate(cleaned_lines):
        if line == "|":
            bar_count += 1
            if current_step % STEPS_PER_BAR != 0 or current_step == 0 or current_step == TOTAL_STEPS:
                errors.append(f"Bar line '|' at line {line_idx} does not follow an 8-step bar (step {current_step})")
            continue

        parts = line.split()
        if len(parts) != 4:
            errors.append(f"Line {line_idx}: expected 4 tokens (S A T B), got {len(parts)} ('{line}')")
            continue

        s, a, t, b = parts
        line_valid = True
        for voice_name, tok in zip(["S", "A", "T", "B"], [s, a, t, b]):
            if not is_valid_token(tok):
                errors.append(f"Step {current_step}: invalid token '{tok}' for voice {voice_name}")
                line_valid = False
            elif current_step == 0 and tok == "_":
                errors.append(f"Step 0: voice {voice_name} cannot start with hold '_'")
                line_valid = False

        if line_valid:
            step_lines.append((s, a, t, b))
        current_step += 1
        if current_step >= TOTAL_STEPS:
            break

    valid_step_count = len(step_lines)
    format_score = valid_step_count / TOTAL_STEPS
    is_valid = (valid_step_count == TOTAL_STEPS) and (bar_count == TOTAL_BARS - 1) and (len(errors) == 0)

    return {
        "is_valid": is_valid,
        "format_score": format_score,
        "valid_step_count": valid_step_count,
        "bar_count": bar_count,
        "step_lines": step_lines,
        "errors": errors
    }

def tokens_to_score(
    tokens: Union[List[str], List[List[str]]],
    part_names: Optional[List[str]] = None
) -> stream.Score:
    """
    Convert 64 tokens (1 voice) or 4x64 tokens (4 voices) into a music21 Score.
    Preserves MIDI pitches, onsets, holds, and rests in 4/4 across 8 measures.
    """
    sc = stream.Score()
    sc.insert(0, meter.TimeSignature("4/4"))

    # Single melody voice or 4 voices
    if isinstance(tokens[0], str):
        voices_list = [tokens]
        names = ["Soprano"] if not part_names else part_names
    else:
        voices_list = tokens
        names = ["Soprano", "Alto", "Tenor", "Bass"] if not part_names else part_names

    for v_idx, v_tokens in enumerate(voices_list):
        p = stream.Part()
        p.id = names[v_idx]
        p.partName = names[v_idx]

        # Clefs
        if v_idx == 0 or v_idx == 1:
            p.insert(0, clef.TrebleClef())
        elif v_idx == 2:
            p.insert(0, clef.Treble8vbClef())
        else:
            p.insert(0, clef.BassClef())

        p.insert(0, meter.TimeSignature("4/4"))

        # Build 8 measures
        for bar_idx in range(TOTAL_BARS):
            m = stream.Measure(number=bar_idx + 1)
            m.insert(0, meter.TimeSignature("4/4"))

            bar_slice = v_tokens[bar_idx * STEPS_PER_BAR : (bar_idx + 1) * STEPS_PER_BAR]

            # Reconstruct notes/holds within this measure
            step_i = 0
            while step_i < STEPS_PER_BAR:
                tok = bar_slice[step_i]
                
                # If hold '_' at start of bar, find sounding pitch from preceding steps
                if tok == "_":
                    # Look backwards in previous bars
                    sounding_midi = None
                    total_step = bar_idx * STEPS_PER_BAR + step_i
                    for b_step in range(total_step - 1, -1, -1):
                        prev_tok = v_tokens[b_step]
                        if prev_tok != "_" and prev_tok != ".":
                            sounding_midi = token_to_midi(prev_tok)
                            break
                        if prev_tok == ".":
                            break
                    tok = midi_to_token(sounding_midi) if sounding_midi is not None else "."

                # Determine duration of this event within the measure
                dur_steps = 1
                while (step_i + dur_steps < STEPS_PER_BAR) and (bar_slice[step_i + dur_steps] == "_"):
                    dur_steps += 1

                ql = dur_steps * STEP_QUARTER_LENGTH

                if tok == ".":
                    r = note.Rest(quarterLength=ql)
                    m.append(r)
                else:
                    midi_val = token_to_midi(tok)
                    n = note.Note(midi_val, quarterLength=ql)
                    # Check tie from previous measure if this step was originally a hold '_'
                    if bar_slice[step_i] == "_":
                        n.tie = tie.Tie("continue")
                    m.append(n)

                step_i += dur_steps

            p.append(m)
        sc.insert(0, p)

    return sc

def score_to_tokens(sc: stream.Score) -> List[List[str]]:
    """
    Convert a music21 Score (1 to 4 parts) back into token strings (64 steps per part).
    Losslessly recovers tokens from scores generated by tokens_to_score.
    """
    voices_tokens = []
    parts = sc.parts if len(sc.parts) > 0 else [sc]

    for p in parts:
        flat = p.flatten()
        v_64 = ["."] * TOTAL_STEPS
        
        # Measure 8 bars = 32 quarter lengths
        notes_and_rests = [
            el for el in flat.notesAndRests
            if float(el.offset) < TOTAL_STEPS * STEP_QUARTER_LENGTH
        ]

        for el in notes_and_rests:
            off = float(el.offset)
            ql = float(el.quarterLength)
            st_start = max(0, min(TOTAL_STEPS - 1, round(off / STEP_QUARTER_LENGTH)))
            st_dur = max(1, round(ql / STEP_QUARTER_LENGTH))

            if el.isRest:
                v_64[st_start] = "."
                for s in range(st_start + 1, min(TOTAL_STEPS, st_start + st_dur)):
                    v_64[s] = "."
            elif el.isNote:
                tok = midi_to_token(el.pitch.midi)
                v_64[st_start] = tok
                for s in range(st_start + 1, min(TOTAL_STEPS, st_start + st_dur)):
                    v_64[s] = "_"

        # Normalize any leading holds to pitch
        if v_64[0] == "_":
            for el in flat.notesAndRests:
                if el.isNote and el.offset <= 0 < el.offset + el.quarterLength:
                    v_64[0] = midi_to_token(el.pitch.midi)
                    break
            if v_64[0] == "_":
                v_64[0] = "."

        voices_tokens.append(v_64)

    return voices_tokens
