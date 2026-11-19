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

def custom_reward(
    melody_tokens: List[str],
    completion_text: str
) -> Dict[str, Union[float, int, bool, Dict]]:
    """
    Early prototype of custom style reward (Section 5.2).
    r_custom = r_rules + gate * (0.3*r_rhythm + 0.4*r_spicy) - 0.3*r_repeat
    where gate = 1 if r_rules >= 0.8 else 0.
    """
    base = rules_reward(melody_tokens, completion_text)
    r_rules = base["reward"]
    parsed = parse_completion(completion_text)
    step_lines = parsed["step_lines"]

    if len(step_lines) < TOTAL_STEPS or r_rules < 0.8:
        base["r_rhythm"] = 0.0
        base["r_spicy"] = 0.0
        base["r_repeat"] = 0.0
        base["custom_reward"] = r_rules
        return base

    # 1. r_rhythm: off-beat attacks (odd steps 1, 3, 5, ..., 63)
    # fraction where at least one of A/T/B attacks a new pitch
    odd_steps = [s for s in range(1, TOTAL_STEPS, 2)]
    new_pitch_attacks = 0
    sounding_voices = extract_sounding_pitches(step_lines)

    for s in odd_steps:
        attacked = False
        for v in [1, 2, 3]: # A, T, B
            tok = step_lines[s][v]
            if tok not in (".", "_"):
                midi = token_to_midi(tok)
                prev_midi = sounding_voices[v][s - 1]
                if midi != prev_midi:
                    attacked = True
                    break
        if attacked:
            new_pitch_attacks += 1

    rhythm_frac = new_pitch_attacks / len(odd_steps)
    r_rhythm = min(1.0, rhythm_frac / 0.35)

    # 2. r_spicy: resolved 7th/9th chords
    # Chords sampled at beats (even steps)
    beat_steps = [s for s in range(0, TOTAL_STEPS, 2)]
    resolved_spicy = 0

    for b_idx in range(len(beat_steps) - 1):
        s_curr = beat_steps[b_idx]
        s_next = beat_steps[b_idx + 1]

        chord_pitches = [sounding_voices[v][s_curr] for v in range(4) if sounding_voices[v][s_curr] is not None]
        next_pitches = [sounding_voices[v][s_next] for v in range(4) if sounding_voices[v][s_next] is not None]

        if len(chord_pitches) < 3 or len(next_pitches) < 3:
            continue

        bass_p = min(chord_pitches)
        next_pcs = set(p % 12 for p in next_pitches)

        # Check for 7th (10 or 11 semitones) or 9th (14 or 2 semitones) above bass/root
        has_spicy_voice = None
        for v in range(4):
            p = sounding_voices[v][s_curr]
            if p is not None and p > bass_p:
                interval_mod = (p - bass_p) % 12
                if interval_mod in (10, 11, 1, 2):  # m7, M7, m9, M9
                    has_spicy_voice = (v, p)
                    break

        if has_spicy_voice is not None:
            v_spicy, p_spicy = has_spicy_voice
            next_p = sounding_voices[v_spicy][s_next]
            if next_p is not None:
                step_down = p_spicy - next_p
                # Moves down by step (1 or 2 semitones) to a chord tone of next chord
                if (step_down in (1, 2)) and (next_p % 12 in next_pcs):
                    resolved_spicy += 1

    r_spicy = min(1.0, resolved_spicy / 6.0)

    # 3. r_repeat: penalty for repetition
    # Consecutive beat pitch-class sets (chord bigrams)
    chord_pcs = []
    for s in beat_steps:
        pcs = tuple(sorted(list(set(sounding_voices[v][s] % 12 for v in range(4) if sounding_voices[v][s] is not None))))
        chord_pcs.append(pcs)

    bigrams = [(chord_pcs[i], chord_pcs[i+1]) for i in range(len(chord_pcs) - 1)]
    seen_bigrams = set()
    repeated_bigrams = 0
    for bg in bigrams:
        if bg in seen_bigrams:
            repeated_bigrams += 1
        else:
            seen_bigrams.add(bg)

    repeat_frac = repeated_bigrams / len(bigrams) if bigrams else 0.0
    r_repeat = max(0.0, repeat_frac - 0.5)

    # Consecutive identical pitch attacks penalty
    consec_penalty = 0.0
    for v in range(4):
        run = 1
        for s in range(1, TOTAL_STEPS):
            tok = step_lines[s][v]
            prev = step_lines[s-1][v]
            if tok not in (".", "_") and tok == prev:
                run += 1
                if run > 3:
                    consec_penalty = 0.2
                    break
            elif tok not in (".", "_"):
                run = 1

    r_repeat = min(1.0, r_repeat + consec_penalty)

    gate = 1.0 if r_rules >= 0.8 else 0.0
    r_cust = r_rules + gate * (0.3 * r_rhythm + 0.4 * r_spicy) - 0.3 * r_repeat

    base["r_rhythm"] = float(r_rhythm)
    base["r_spicy"] = float(r_spicy)
    base["r_repeat"] = float(r_repeat)
    base["custom_reward"] = float(r_cust)

    return base
