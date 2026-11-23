import pytest
from src.rewards import rules_reward, custom_reward
from src.tokenizer import tokens_to_score, score_to_tokens

def test_clean_chorale_passes():
    # 64 steps of clean consonant progression with soprano C5
    melody = ["C5"] * 64
    lines = []
    for b in range(8):
        for s in range(8):
            # C major triad: S: C5, A: G4, T: E4, B: C3
            lines.append("C5 G4 E4 C3")
        if b < 7:
            lines.append("|")
    completion = "\n".join(lines)
    res = rules_reward(melody, completion)
    assert res["is_valid"] is True
    assert res["format"] == 1.0
    assert res["range"] == 1.0
    assert res["parallels"] == 1.0
    assert res["melody"] == 1.0
    assert res["reward"] == 1.0

def test_deliberate_parallel_fifths_score_low():
    melody = ["C5"] * 64
    # Alternate C5 G4 E4 C3 and D5 A4 F4 D3 every quarter-note beat (every 2 steps)
    # Both S (C5 -> D5) and B (C3 -> D3) move in parallel 8ves; S (C5 -> D5) and A (G4 -> A4) move in parallel 5ths
    lines = []
    for b in range(8):
        for s in range(8):
            step_idx = b * 8 + s
            if (step_idx // 2) % 2 == 0:
                lines.append("C5 G4 E4 C3")
            else:
                lines.append("D5 A4 F4 D3")
        if b < 7:
            lines.append("|")
    completion = "\n".join(lines)
    res = rules_reward(melody, completion)
    # Violations occur at every consecutive beat transition
    assert res["violations_count"] >= 8
    assert res["parallels"] == 0.0
    assert res["reward"] < 0.75

def test_out_of_range_notes_score_low():
    melody = ["C5"] * 64
    lines = []
    for b in range(8):
        for s in range(8):
            # Bass C7 is way out of range (B range is C2..D4)
            lines.append("C5 G4 E4 C7")
        if b < 7:
            lines.append("|")
    completion = "\n".join(lines)
    res = rules_reward(melody, completion)
    assert res["range"] < 1.0
    assert res["reward"] < 1.0

def test_wrong_soprano_scores_low():
    melody = ["C5"] * 64
    lines = []
    for b in range(8):
        for s in range(8):
            # Model outputs D5 instead of C5
            lines.append("D5 G4 E4 C3")
        if b < 7:
            lines.append("|")
    completion = "\n".join(lines)
    res = rules_reward(melody, completion)
    assert res["melody"] == 0.0
    assert res["reward"] <= 0.70

def test_malformed_text_scores_zero():
    melody = ["C5"] * 64
    bad_completions = [
        "",
        "garbage text that cannot parse",
        "_ G4 E4 C3\n" + "\n".join(["C5 G4 E4 C3"] * 63),
        "C5 G4\n"
    ]
    for bad in bad_completions:
        res = rules_reward(melody, bad)
        assert res["reward"] == 0.0 or res["format"] < 1.0



# ---- Custom style reward (PLAN 5.2), including the required anti-hacking tests ----
from src.data_prep import midi_to_token


def _from_beats(chords, offbeat=None):
    """Completion from 32 beat chords (S, A, T, B MIDI). Off-beats hold, unless offbeat(i) gives a chord."""
    lines = []
    for i, ch in enumerate(chords):
        lines.append(" ".join(midi_to_token(p) for p in ch))
        ob = offbeat(i) if offbeat else None
        lines.append(" ".join(midi_to_token(p) for p in ob) if ob else "_ _ _ _")
        if i % 4 == 3 and i < 31:
            lines.append("|")
    return "\n".join(lines)


def _melody(completion):
    from src.tokenizer import parse_completion
    return [s for s, _, _, _ in parse_completion(completion)["step_lines"]]


# I-IV-V-I in C with correct voice leading (S, A, T, B): no parallels, no 7ths
PLAIN = [(72, 67, 64, 48), (72, 69, 65, 53), (71, 67, 62, 55), (72, 67, 64, 48)]


def test_plain_consonant_chorale_gets_rules_reward_with_no_spicy_bonus():
    from src.rewards import custom_reward
    comp = _from_beats([PLAIN[i % 4] for i in range(32)])
    r = custom_reward(_melody(comp), comp)
    assert r["reward"] == 1.0 and r["r_spicy"] == 0.0 and r["r_rhythm"] == 0.0
    assert abs(r["custom_reward"] - (r["reward"] - 0.3 * r["r_repeat"])) < 1e-9


def test_unresolved_sevenths_score_no_spicy():
    from src.rewards import custom_reward
    # G7 <-> A7. The 7th (soprano) goes F5 -> G5 (up) or G5 -> F5 (down, but onto another 7th): never resolved.
    g7, a7 = (77, 71, 67, 55), (79, 73, 69, 57)
    comp = _from_beats([g7 if i % 2 == 0 else a7 for i in range(32)])
    r = custom_reward(_melody(comp), comp)
    assert r["r_spicy"] == 0.0


def test_resolved_seventh_is_credited_and_repeated_trick_is_capped_and_penalized():
    from src.rewards import custom_reward
    g7, c = (71, 65, 62, 55), (72, 64, 60, 48)  # F (7th of G7, alto) -> E: resolves down a step
    comp = _from_beats([g7 if i % 2 == 0 else c for i in range(32)])
    r = custom_reward(_melody(comp), comp)
    assert r["r_spicy"] == 1.0  # 16 resolutions, capped at 1
    assert r["r_repeat"] > 0.3  # the same two chords over and over is penalized
    assert r["custom_reward"] < 1.0 + 0.4  # cannot exceed rules + full spicy bonus


def test_reattacking_one_note_every_step_scores_low():
    from src.rewards import custom_reward
    comp = _from_beats([PLAIN[i % 4] for i in range(32)], offbeat=lambda i: PLAIN[i % 4])
    r = custom_reward(_melody(comp), comp)
    assert r["r_rhythm"] == 0.0  # re-attacking the same pitch is not rhythmic activity
    assert r["r_repeat"] >= 0.2  # ... and inner voices stuck on one pitch are penalized


def test_soprano_repeated_notes_are_not_penalized():
    """The soprano is the given melody: re-attacking it every step must not change r_repeat."""
    from src.rewards import style_components
    from src.tokenizer import parse_completion

    def comps(soprano_offbeat):
        lines = []
        for i in range(32):
            lines += [" ".join(midi_to_token(p) for p in (72,) + PLAIN[i % 4][1:]), soprano_offbeat + " _ _ _"]
            if i % 4 == 3 and i < 31:
                lines.append("|")
        return style_components(parse_completion("\n".join(lines))["step_lines"])
    assert comps("C5")["r_repeat"] == comps("_")["r_repeat"]


def test_style_bonus_gated_but_repeat_penalty_always_applies():
    from src.rewards import custom_reward
    comp = _from_beats([(72, 67, 64, 48)] * 32)  # static C chord, correct format
    wrong_melody = ["D5"] * 64  # melody 0 -> r_rules = 0.7 < gate
    r = custom_reward(wrong_melody, comp)
    assert r["gate"] == 0.0 and r["r_repeat"] > 0
    assert r["custom_reward"] < r["reward"]


def test_inverted_dominant_seventh_found_and_correct_voice_checked():
    from src.rewards import spicy_voices, chord_root
    g65 = [74, 67, 65, 47]  # S=D5 A=G4 T=F4 B=B2: V6/5 in C, 7th (F) in the tenor
    assert chord_root([p for p in g65]) == 7 and spicy_voices(g65) == [2]
    assert spicy_voices([72, 67, 64, 48]) == []  # plain triad


def test_custom_reward_on_bach_is_sane():
    """Real Bach val windows: valid, nonzero rhythm, some resolved dissonance, little repetition."""
    import json
    import os
    from statistics import mean
    from src.config import PROCESSED_DIR
    from src.rewards import custom_reward
    with open(os.path.join(PROCESSED_DIR, "bach_windows.jsonl")) as f:
        rows = [r for r in map(json.loads, f) if r["split"] == "val" and r["shift"] == 0]
    rs = [custom_reward(r["s_tokens"], r["completion"]) for r in rows]
    assert mean(x["r_rhythm"] for x in rs) > 0.5
    assert mean(x["r_spicy"] for x in rs) > 0.1
    assert mean(x["r_repeat"] for x in rs) < 0.1


# ---- v2: banded syncopation + 4-3 suspensions ----

def _sync_completion(n_sync):
    """PLAIN harmony; on the first n_sync off-beats the alto re-attacks and then holds across the beat."""
    lines = []
    for i in range(32):
        ch = PLAIN[i % 4]
        beat = list(ch)
        off = ["_", "_", "_", "_"]
        if i < n_sync and i < 31:
            off[1] = midi_to_token(ch[1])          # alto attacks on the off-beat ...
        lines.append(" ".join(midi_to_token(p) for p in beat) if i == 0 or not (i - 1 < n_sync and i - 1 < 31)
                     else " ".join([midi_to_token(beat[0]), "_", midi_to_token(beat[2]), midi_to_token(beat[3])]))
        lines.append(" ".join(off))                # ... and holds through the next beat
        if i % 4 == 3 and i < 31:
            lines.append("|")
    return "\n".join(lines)


def test_sync_band_rewards_moderate_syncopation_only():
    from src.rewards import banded, sync_fraction
    from src.tokenizer import parse_completion
    assert banded(0.0) == 0.0 and banded(0.25) == 1.0 and banded(0.9) == 0.0
    assert 0.0 < banded(0.5) < 1.0
    fracs = [sync_fraction(parse_completion(_sync_completion(n))["step_lines"]) for n in (0, 8, 31)]
    assert fracs[0] == 0.0 and abs(fracs[1] - 8 / 31) < 1e-9 and fracs[2] == 1.0


def test_syncopation_on_every_offbeat_earns_nothing():
    from src.rewards import custom_reward
    comp = _sync_completion(31)
    r = custom_reward(_melody(comp), comp)
    assert r["sync_frac"] == 1.0 and r["r_sync"] == 0.0


def test_moderate_syncopation_earns_full_sync():
    from src.rewards import custom_reward
    comp = _sync_completion(8)  # 8/31 = 26% of off-beats
    r = custom_reward(_melody(comp), comp)
    assert r["r_sync"] == 1.0 and r["gate"] == 1.0
    assert abs(r["custom_v2"] - (r["reward"] + 0.3 * 1.0 + 0.4 * r["r_spicy_v2"] - 0.3 * r["r_repeat"])) < 1e-9


def test_resolved_sus4_counts_in_v2_only():
    from src.rewards import custom_reward, sus_voices
    csus, c = (72, 67, 65, 48), (72, 67, 64, 48)  # Csus4 -> C: tenor F4 steps down to E4
    assert sus_voices(list(csus)) == [2] and sus_voices(list(c)) == []
    comp = _from_beats([csus if i % 2 == 0 else c for i in range(32)])
    r = custom_reward(_melody(comp), comp)
    assert r["r_spicy_v2"] == 1.0 and r["r_spicy"] == 0.0


def test_v1_and_v2_scalars_are_selectable():
    from src.rewards import custom_reward
    comp = _from_beats([PLAIN[i % 4] for i in range(32)])
    assert custom_reward(_melody(comp), comp, version="v1")["custom_reward"] == \
        custom_reward(_melody(comp), comp)["custom_v1"]


def test_diagnostic_term_table_detects_zero_variance_terms():
    from src.reward_diagnostics import TERMS, term_table
    def s(x):
        return {t: (x if t == "sync_frac" else 0.5) for t in TERMS}
    groups = [[s(0.0), s(0.2)], [s(0.1), s(0.1)]]  # sync varies in group 1 only; everything else constant
    rows = {r["term"]: r for r in term_table(groups)}
    assert rows["sync_frac"]["pct_groups_zero_variance"] == 50.0
    assert abs(rows["sync_frac"]["mean_within_group_std"] - 0.05) < 1e-9
    assert rows["reward"]["pct_groups_zero_variance"] == 100.0
