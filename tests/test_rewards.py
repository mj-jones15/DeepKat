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

