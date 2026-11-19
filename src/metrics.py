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

def compute_held_out_metrics(
    completion_text: str,
    bach_bigram_distribution: Optional[Dict[Tuple, float]] = None
) -> Dict[str, float]:
    """
    Compute held-out metrics (Section 5.3) - NEVER used in any reward calculation:
    - voice_crossing_rate
    - spacing_violations_rate
    - mean_leap_size
    - final_chord_sanity (1.0 if consonant triad containing final soprano note, else 0.0)
    - chord_bigram_divergence (KL-divergence or Jensen-Shannon from Bach distribution if provided)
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
            "chord_bigram_divergence": 10.0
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
    for s in range(n_steps):
        s_p, a_p, t_p = sounding[0][s], sounding[1][s], sounding[2][s]
        if None not in (s_p, a_p, t_p):
            if (s_p - a_p > 12) or (a_p - t_p > 12):
                spacing_violations += 1

    spacing_violations_rate = spacing_violations / max(1, sounding_steps)

    # 3. Mean leap size per voice
    all_leaps = []
    for v in range(4):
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

    # 4. Final chord sanity: last beat (step 62 or 63) is a consonant triad containing final S note
    last_step = n_steps - 1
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

    # 5. Chord bigram distribution
    # Sample beat chords
    beat_steps = [s for s in range(0, n_steps, 2)]
    chord_pcs_list = []
    for s in beat_steps:
        pcs = tuple(sorted(list(set(sounding[v][s] % 12 for v in range(4) if sounding[v][s] is not None))))
        chord_pcs_list.append(pcs)

    comp_bigrams = Counter((chord_pcs_list[i], chord_pcs_list[i+1]) for i in range(len(chord_pcs_list) - 1))
    
    # Compute divergence if bach distribution is given
    bigram_divergence = 0.0
    if bach_bigram_distribution and len(comp_bigrams) > 0:
        total_bg = sum(comp_bigrams.values())
        eps = 1e-6
        for bg, count in comp_bigrams.items():
            p_comp = count / total_bg
            p_bach = bach_bigram_distribution.get(bg, eps)
            bigram_divergence += p_comp * math.log(p_comp / p_bach)

    return {
        "format_valid": 1.0 if parsed["is_valid"] else 0.0,
        "voice_crossing_rate": float(voice_crossing_rate),
        "spacing_violations_rate": float(spacing_violations_rate),
        "mean_leap_size": float(mean_leap_size),
        "final_chord_sanity": float(final_chord_sanity),
        "chord_bigram_divergence": float(bigram_divergence)
    }
