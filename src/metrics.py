import math
from collections import Counter
from typing import List, Dict, Tuple, Optional, Set

from src.config import TOTAL_STEPS
from src.tokenizer import parse_completion, token_to_midi
from src.rewards import extract_sounding_pitches

# Standard consonant triad pitch-class combinations (major and minor triads)
CONSONANT_TRIAD_PCS = {
    # Major triads: (root, root+4, root+7) mod 12
    # Minor triads: (root, root+3, root+7) mod 12
    tuple(sorted([(r)%12, (r+4)%12, (r+7)%12])) for r in range(12)
} | {
    tuple(sorted([(r)%12, (r+3)%12, (r+7)%12])) for r in range(12)
}

def chord_bigrams(step_lines) -> Counter:
    """Transposition-invariant chord bigrams at quarter-note beats.
    A chord is (bass pitch class, set of pitch classes); each bigram is transposed so the first
    chord's bass is 0, so the same progression in any key counts as the same bigram."""
    sounding = extract_sounding_pitches(step_lines)
    chords = []
    for s in range(0, len(step_lines), 2):
        ps = [sounding[v][s] for v in range(4) if sounding[v][s] is not None]
        chords.append((min(ps) % 12, frozenset(p % 12 for p in ps)) if ps else None)
    out = Counter()
    for a, b in zip(chords, chords[1:]):
        if a is None or b is None:
            continue
        t = a[0]
        rel = lambda ch: ((ch[0] - t) % 12, tuple(sorted((p - t) % 12 for p in ch[1])))
        out[(rel(a), rel(b))] += 1
    return out


def jensen_shannon(p: Counter, q: Counter) -> float:
    """Jensen-Shannon divergence in bits between two count distributions (0 = identical, 1 = disjoint)."""
    np_, nq = sum(p.values()), sum(q.values())
    if np_ == 0 or nq == 0:
        return float("nan")
    js = 0.0
    for k in set(p) | set(q):
        a, b = p.get(k, 0) / np_, q.get(k, 0) / nq
        m = (a + b) / 2
        js += 0.5 * (a * math.log2(a / m) if a else 0.0) + 0.5 * (b * math.log2(b / m) if b else 0.0)
    return js


def compute_held_out_metrics(completion_text: str) -> Dict[str, float]:
    """
    Compute held-out metrics (Section 5.3) - NEVER used in any reward calculation:
    - voice_crossing_rate
    - spacing_violations_rate
    - mean_leap_size
    - final_chord_sanity (1.0 if consonant triad containing final soprano note, else 0.0)
    (Chord-bigram divergence from Bach is corpus-level: see chord_bigrams / jensen_shannon.)
    - format_valid (1.0 or 0.0)
    """
    parsed = parse_completion(completion_text)
    step_lines = parsed["step_lines"]

    if len(step_lines) == 0:
        return {
            "format_valid": 0.0,
            "voice_crossing_rate": 1.0,
            "spacing_violations_rate": 1.0,
            "mean_leap_size": 24.0,
            "final_chord_sanity": 0.0,
            "onset_density": 0.0,
            "rhythmic_independence": 0.0,
        }

    sounding = extract_sounding_pitches(step_lines)
    n_steps = len(step_lines)

    # 1. Voice crossings: S < A, A < T, or T < B
    crossings = 0
    sounding_steps = 0
    for s in range(n_steps):
        s_p, a_p, t_p, b_p = sounding[0][s], sounding[1][s], sounding[2][s], sounding[3][s]
        if None not in (s_p, a_p, t_p, b_p):
            sounding_steps += 1
            if (s_p < a_p) or (a_p < t_p) or (t_p < b_p):
                crossings += 1

    voice_crossing_rate = crossings / max(1, sounding_steps)

    # 2. Spacing violations: adjacent upper voices > 12 semitones (S-A > 12 or A-T > 12)
    spacing_violations = 0
    sat_steps = 0  # denominator: steps where S, A and T all sound (the bass is not involved)
    for s in range(n_steps):
        s_p, a_p, t_p = sounding[0][s], sounding[1][s], sounding[2][s]
        if None not in (s_p, a_p, t_p):
            sat_steps += 1
            if (s_p - a_p > 12) or (a_p - t_p > 12):
                spacing_violations += 1

    spacing_violations_rate = spacing_violations / max(1, sat_steps)

    # 3. Mean leap size, A/T/B only (the soprano is the given melody, not the model's choice)
    all_leaps = []
    for v in (1, 2, 3):
        voice_midis = []
        for s in range(n_steps):
            tok = step_lines[s][v]
            if tok not in (".", "_"):
                m = token_to_midi(tok)
                if m is not None:
                    voice_midis.append(m)
        for i in range(len(voice_midis) - 1):
            all_leaps.append(abs(voice_midis[i+1] - voice_midis[i]))

    mean_leap_size = sum(all_leaps) / max(1, len(all_leaps))

    # 4. Final chord sanity: the last quarter-note beat (even step, 62 for a full parse) is a
    #    consonant triad containing the soprano note there
    last_step = (n_steps - 1) - (n_steps - 1) % 2
    final_pitches = [sounding[v][last_step] for v in range(4) if sounding[v][last_step] is not None]
    final_chord_sanity = 0.0

    if len(final_pitches) >= 3 and sounding[0][last_step] is not None:
        final_s_pc = sounding[0][last_step] % 12
        chord_pcs = tuple(sorted(list(set(p % 12 for p in final_pitches))))
        # Check if matches any consonant triad (or subset if doubled notes)
        for triad in CONSONANT_TRIAD_PCS:
            if set(chord_pcs).issubset(set(triad)) and final_s_pc in triad:
                final_chord_sanity = 1.0
                break

    # 5. Held-out rhythm descriptors (A/T/B; never in a reward, so they can check the syncopation term):
    #    onset density = attacks per voice-step; independence = among steps where some inner/bass
    #    voice attacks, the fraction where they do not all attack together (1 - block-chord rate).
    attack = [[step_lines[s][v] not in (".", "_") for v in (1, 2, 3)] for s in range(n_steps)]
    onset_density = sum(map(sum, attack)) / max(1, 3 * n_steps)
    onset_steps = [a for a in attack if any(a)]
    rhythmic_independence = sum(not all(a) for a in onset_steps) / max(1, len(onset_steps))

    return {
        "format_valid": 1.0 if parsed["is_valid"] else 0.0,
        "onset_density": float(onset_density),
        "rhythmic_independence": float(rhythmic_independence),
        "voice_crossing_rate": float(voice_crossing_rate),
        "spacing_violations_rate": float(spacing_violations_rate),
        "mean_leap_size": float(mean_leap_size),
        "final_chord_sanity": float(final_chord_sanity),
    }
