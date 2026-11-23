from typing import List, Dict, Tuple, Optional, Set, Union
from src.config import VOICE_RANGES, TOTAL_STEPS
from src.tokenizer import parse_completion, token_to_midi, is_valid_token

def extract_sounding_pitches(
    step_lines: List[Tuple[str, str, str, str]]
) -> List[List[Optional[int]]]:
    """
    Extract sounding MIDI pitch for each voice at each of the 64 steps.
    Returns 4 lists of length 64 (for S, A, T, B).
    If a step is hold '_', returns the currently sustained pitch.
    If rest '.' or unassigned, returns None.
    """
    n_steps = len(step_lines)
    sounding_voices: List[List[Optional[int]]] = [[None] * n_steps for _ in range(4)]

    for v_idx in range(4):
        last_pitch = None
        for s_idx in range(n_steps):
            tok = step_lines[s_idx][v_idx]
            if tok == ".":
                last_pitch = None
                sounding_voices[v_idx][s_idx] = None
            elif tok == "_":
                sounding_voices[v_idx][s_idx] = last_pitch
            else:
                m = token_to_midi(tok)
                last_pitch = m
                sounding_voices[v_idx][s_idx] = m

    return sounding_voices

def compute_format_score(parsed: Dict) -> float:
    """Format: fraction of 64 expected step lines that are valid."""
    return float(parsed.get("format_score", 0.0))

def compute_range_score(
    step_lines: List[Tuple[str, str, str, str]],
    sounding_voices: List[List[Optional[int]]]
) -> float:
    """
    Range: fraction of sounding notes (attacks and holds) inside each voice's range.
    Rests do not count as violations.
    """
    voice_names = ["S", "A", "T", "B"]
    total_sounding = 0
    in_range_count = 0

    for v_idx, v_name in enumerate(voice_names):
        low, high = VOICE_RANGES[v_name]
        for s_idx in range(len(sounding_voices[v_idx])):
            pitch_val = sounding_voices[v_idx][s_idx]
            if pitch_val is not None:
                total_sounding += 1
                if low <= pitch_val <= high:
                    in_range_count += 1

    if total_sounding == 0:
        return 0.0
    return in_range_count / total_sounding

def compute_parallels_score(
    sounding_voices: List[List[Optional[int]]]
) -> Tuple[float, int, List[str]]:
    """
    Parallels: sample chord at each quarter-note beat (even steps 0, 2, 4, ...).
    For each of the 6 voice pairs and each consecutive beat pair (b, b+1):
    Violation if both voices moved (similar motion) and the interval class mod 12
    is 7 at both beats (parallel 5ths) or 0 at both beats (parallel octaves/unisons).
    Score = 1 - min(1, violations / 8).
    """
    # Sample at even steps (quarter-note beats)
    n_steps = len(sounding_voices[0])
    beat_indices = [s for s in range(0, n_steps, 2)]
    if len(beat_indices) < 2:
        return 1.0, 0, []

    voice_pairs = [
        (0, 1, "S-A"),
        (0, 2, "S-T"),
        (0, 3, "S-B"),
        (1, 2, "A-T"),
        (1, 3, "A-B"),
        (2, 3, "T-B")
    ]

    violations = 0
    details = []

    for b_idx in range(len(beat_indices) - 1):
        s1 = beat_indices[b_idx]
        s2 = beat_indices[b_idx + 1]

        for v1, v2, pair_name in voice_pairs:
            p1_b1 = sounding_voices[v1][s1]
            p2_b1 = sounding_voices[v2][s1]
            p1_b2 = sounding_voices[v1][s2]
            p2_b2 = sounding_voices[v2][s2]

            # If any voice is resting, skip
            if None in (p1_b1, p2_b1, p1_b2, p2_b2):
                continue

            diff1 = p1_b2 - p1_b1
            diff2 = p2_b2 - p2_b1

            # Both voices must have moved (non-zero displacement)
            if diff1 == 0 or diff2 == 0:
                continue

            # Similar motion: both moved in the same direction
            if (diff1 * diff2) > 0:
                interval_b1 = abs(p1_b1 - p2_b1) % 12
                interval_b2 = abs(p1_b2 - p2_b2) % 12

                # Parallel fifths (interval class 7 at both beats)
                if interval_b1 == 7 and interval_b2 == 7:
                    violations += 1
                    details.append(f"Parallel 5th between {pair_name} from beat {b_idx} to {b_idx+1}")
                # Parallel octaves/unisons (interval class 0 at both beats)
                elif interval_b1 == 0 and interval_b2 == 0:
                    violations += 1
                    details.append(f"Parallel 8ve/unison between {pair_name} from beat {b_idx} to {b_idx+1}")

    score = 1.0 - min(1.0, violations / 8.0)
    return score, violations, details

def compute_melody_score(
    step_lines: List[Tuple[str, str, str, str]],
    melody_tokens: List[str]
) -> float:
    """
    Melody: fraction of 64 steps where the model's S token equals prompt melody token.
    """
    n = min(len(step_lines), len(melody_tokens), TOTAL_STEPS)
    if n == 0:
        return 0.0

    matches = 0
    for s_idx in range(n):
        s_model = step_lines[s_idx][0]
        s_prompt = melody_tokens[s_idx]
        if s_model == s_prompt:
            matches += 1

    return matches / float(TOTAL_STEPS)

def rules_reward(
    melody_tokens: List[str],
    completion_text: str
) -> Dict[str, Union[float, int, bool, Dict]]:
    """
    Compute rules-only reward r_rules = 0.2*format + 0.2*range + 0.3*parallels + 0.3*melody.
    """
    parsed = parse_completion(completion_text)
    step_lines = parsed["step_lines"]

    # If nothing parses, reward is 0
    if len(step_lines) == 0:
        return {
            "reward": 0.0,
            "format": 0.0,
            "range": 0.0,
            "parallels": 0.0,
            "melody": 0.0,
            "violations_count": 0,
            "is_valid": False,
            "errors": parsed["errors"]
        }

    format_s = compute_format_score(parsed)
    sounding_voices = extract_sounding_pitches(step_lines)
    range_s = compute_range_score(step_lines, sounding_voices)
    parallels_s, violations_count, details = compute_parallels_score(sounding_voices)
    melody_s = compute_melody_score(step_lines, melody_tokens)

    r_rules = 0.2 * format_s + 0.2 * range_s + 0.3 * parallels_s + 0.3 * melody_s

    return {
        "reward": float(r_rules),
        "format": float(format_s),
        "range": float(range_s),
        "parallels": float(parallels_s),
        "melody": float(melody_s),
        "violations_count": violations_count,
        "violation_details": details,
        "is_valid": parsed["is_valid"],
        "errors": parsed["errors"]
    }

# --- Custom style reward (PLAN 5.2) -------------------------------------------------------
# v1 = PLAN 5.2 as written (after the 2026-11-23 bug fixes). v2 (approved 2026-11-23) replaces r_rhythm,
# which saturates on 80% of real Bach windows (no GRPO signal from a Bach start), with a banded
# syncopation term, and also credits resolved 4-3 suspensions in r_spicy. Same formula and weights:
#   r_custom = r_rules + gate * (0.3 * rhythm_term + 0.4 * r_spicy) - 0.3 * r_repeat
#
# Chord analysis by template: a root must have a 3rd above it, and every other pitch class must be
# a triad tone (3rd, 5th, dim 5th) or a 7th/9th. Bass is tried first, so root-position readings win.
TRIAD_TONES = {0, 3, 4, 6, 7}      # root, m3, M3, dim5, P5 (semitones above the root, mod 12)
SPICY_TONES = {10, 11, 1, 2}       # m7, M7, m9, M9
RHYTHM_TARGET = 0.35               # v1: off-beat activity that earns the full r_rhythm
SYNC_BAND = (0.15, 0.35, 0.70)     # v2: r_sync rises 0->1 up to 15% of off-beats syncopated, stays 1
                                   #     to 35%, falls back to 0 at 70% ("syncopation without a pulse")
SPICY_CAP = 6                      # resolved dissonances that earn the full r_spicy
STUCK_NOTE_PENALTY = 0.2           # added to r_repeat if an inner voice re-attacks one pitch > 3 steps
STYLE_GATE = 0.8                   # no style bonus unless r_rules >= this
OFFBEATS = list(range(1, TOTAL_STEPS, 2))


def chord_root(pitches: List[int]) -> Optional[int]:
    """Root pitch class of a beat chord, or None if it is not a tertian (7th/9th) chord."""
    pcs = {p % 12 for p in pitches}
    bass = min(pitches) % 12
    for r in [bass] + sorted(pcs - {bass}):
        rel = {(p - r) % 12 for p in pcs}
        if not rel & {3, 4}:
            continue
        allowed = TRIAD_TONES | SPICY_TONES | ({9} if {3, 6} <= rel else set())  # 9 only as a dim7
        if rel <= allowed:
            return r
    return None


def _is_dim7(pitches: List[int], root: int) -> bool:
    return {(p - root) % 12 for p in pitches} >= {3, 6, 9}


def spicy_voices(pitches: List[Optional[int]]) -> List[int]:
    """Voice indices holding a 7th or 9th above the chord's identified root."""
    sounding = [p for p in pitches if p is not None]
    if len(sounding) < 3:
        return []
    root = chord_root(sounding)
    if root is None:
        return []
    return [v for v, p in enumerate(pitches)
            if p is not None and (p - root) % 12 in SPICY_TONES | ({9} if _is_dim7(sounding, root) else set())]


def sus_voices(pitches: List[Optional[int]]) -> List[int]:
    """Voice indices holding the 4th of a sus4 chord (root, 4th, 5th, optional 7th; no 3rd)."""
    sounding = [p for p in pitches if p is not None]
    if len(sounding) < 3:
        return []
    pcs = {p % 12 for p in sounding}
    bass = min(sounding) % 12
    for r in [bass] + sorted(pcs - {bass}):
        rel = {(p - r) % 12 for p in pcs}
        if 5 in rel and 7 in rel and rel <= {0, 5, 7, 10}:
            return [v for v, p in enumerate(pitches) if p is not None and (p - r) % 12 == 5]
    return []


def is_chord_tone(p: int, pitches: List[Optional[int]]) -> bool:
    """True if p is a triad tone (root/3rd/5th) of the chord, i.e. a resolution target."""
    sounding = [x for x in pitches if x is not None]
    if len(sounding) < 3:
        return False
    root = chord_root(sounding)
    return root is not None and (p - root) % 12 in TRIAD_TONES


def banded(x: float, band=SYNC_BAND) -> float:
    """0 at x=0, rising to 1 at band[0], 1 until band[1], falling to 0 at band[2] and beyond."""
    lo, hi, zero = band
    if x < lo:
        return x / lo
    if x <= hi:
        return 1.0
    return max(0.0, 1.0 - (x - hi) / (zero - hi))


def sync_fraction(step_lines) -> float:
    """Fraction of off-beats where an A/T/B voice attacks and holds across the next beat
    (an anticipation / syncopation; the last off-beat has no next beat and is not counted)."""
    hits = sum(any(step_lines[s][v] not in (".", "_") and step_lines[s + 1][v] == "_" for v in (1, 2, 3))
               for s in OFFBEATS[:-1])
    return hits / (len(OFFBEATS) - 1)


def style_components(step_lines: List[Tuple[str, str, str, str]]) -> Dict[str, float]:
    """All style terms for a full 64-step parse (v1 and v2 terms; custom_reward picks)."""
    sounding = extract_sounding_pitches(step_lines)
    beats = list(range(0, TOTAL_STEPS, 2))

    # v1 r_rhythm: off-beats where an inner/bass voice attacks a pitch different from what it held.
    active = sum(any(step_lines[s][v] not in (".", "_") and token_to_midi(step_lines[s][v]) != sounding[v][s - 1]
                     for v in (1, 2, 3)) for s in OFFBEATS)
    r_rhythm = min(1.0, (active / len(OFFBEATS)) / RHYTHM_TARGET)

    # v2 r_sync: banded syncopation.
    sync = sync_fraction(step_lines)

    # r_spicy: a 7th/9th (v2: or the 4th of a sus4) on a beat counts only if that voice steps down
    # 1-2 semitones to a chord tone of the next beat's chord. At most one credit per beat; capped.
    resolved = {"v1": 0, "v2": 0}
    for b, nb in zip(beats, beats[1:]):
        chord = [sounding[v][b] for v in range(4)]
        nxt = [sounding[v][nb] for v in range(4)]
        resolves = lambda v: nxt[v] is not None and chord[v] - nxt[v] in (1, 2) and is_chord_tone(nxt[v], nxt)
        sev = any(resolves(v) for v in spicy_voices(chord))
        resolved["v1"] += sev
        resolved["v2"] += sev or any(resolves(v) for v in sus_voices(chord))

    # r_repeat: chord bigrams (beat pitch-class sets) already used earlier in the 8 bars, beyond half;
    # plus a fixed penalty if an inner/bass voice re-attacks one pitch on > 3 consecutive steps.
    # The soprano is excluded: it is the given melody, not the model's choice.
    chords = [tuple(sorted({sounding[v][s] % 12 for v in range(4) if sounding[v][s] is not None})) for s in beats]
    seen, repeats = set(), 0
    for bg in zip(chords, chords[1:]):
        repeats += bg in seen
        seen.add(bg)
    r_repeat = max(0.0, repeats / (len(chords) - 1) - 0.5)
    for v in (1, 2, 3):
        run = 0
        for s in range(TOTAL_STEPS):
            tok = step_lines[s][v]
            run = run + 1 if (s > 0 and tok not in (".", "_") and tok == step_lines[s - 1][v]) else 1
            if run > 3:
                r_repeat += STUCK_NOTE_PENALTY
                break
    return {"r_rhythm": r_rhythm, "sync_frac": sync, "r_sync": banded(sync),
            "r_spicy": min(1.0, resolved["v1"] / SPICY_CAP), "r_spicy_v2": min(1.0, resolved["v2"] / SPICY_CAP),
            "r_repeat": min(1.0, r_repeat)}


STYLE_KEYS = ["r_rhythm", "sync_frac", "r_sync", "r_spicy", "r_spicy_v2", "r_repeat"]


def custom_reward(
    melody_tokens: List[str],
    completion_text: str,
    version: str = "v2",
) -> Dict[str, Union[float, int, bool, Dict]]:
    """
    r_custom = r_rules + gate * (0.3*rhythm + 0.4*spicy) - 0.3*r_repeat,  gate = [r_rules >= 0.8].
    v1: rhythm = r_rhythm, spicy = r_spicy.   v2: rhythm = r_sync, spicy = r_spicy_v2 (adds 4-3 sus).
    Style terms need all 64 steps to parse; otherwise they are 0 (an unparseable output already
    scores low on r_rules, and there is nothing reliable to measure).
    The returned dict has every term of both versions (for logging); "custom_reward" is the
    requested version's scalar.
    """
    base = rules_reward(melody_tokens, completion_text)
    r_rules = base["reward"]
    step_lines = parse_completion(completion_text)["step_lines"]
    if len(step_lines) >= TOTAL_STEPS:
        comps = style_components(step_lines[:TOTAL_STEPS])
    else:
        comps = {k: 0.0 for k in STYLE_KEYS}
    gate = 1.0 if r_rules >= STYLE_GATE else 0.0
    base.update({k: float(v) for k, v in comps.items()})
    base["gate"] = gate
    totals = {}
    for ver, rhythm, spicy in [("v1", "r_rhythm", "r_spicy"), ("v2", "r_sync", "r_spicy_v2")]:
        totals[ver] = r_rules + gate * (0.3 * comps[rhythm] + 0.4 * comps[spicy]) - 0.3 * comps["r_repeat"]
    base["custom_v1"], base["custom_v2"] = float(totals["v1"]), float(totals["v2"])
    base["custom_reward"] = base[f"custom_{version}"]
    return base
