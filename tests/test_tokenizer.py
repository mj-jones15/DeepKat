import json
import os
import pytest
from src.tokenizer import (
    score_to_tokens, tokens_to_score, parse_completion,
    midi_to_token, token_to_midi, is_valid_token
)
from src.config import PROCESSED_DIR

def test_token_conversion_helpers():
    assert midi_to_token(60) == "C4"
    assert midi_to_token(61) == "C#4"
    assert midi_to_token(81) == "A5"
    assert midi_to_token(36) == "C2"

    assert token_to_midi("C4") == 60
    assert token_to_midi("C#4") == 61
    assert token_to_midi("A5") == 81
    assert token_to_midi(".") is None
    assert token_to_midi("_") is None

    assert is_valid_token("C4") is True
    assert is_valid_token("F#5") is True
    assert is_valid_token("_") is True
    assert is_valid_token(".") is True
    assert is_valid_token("XYZ") is False
    assert is_valid_token("C") is False

def test_parse_completion_valid():
    lines = []
    for b in range(8):
        for s in range(8):
            lines.append("C5 G4 E4 C3")
        if b < 7:
            lines.append("|")
    text = "\n".join(lines)
    res = parse_completion(text)
    assert res["is_valid"] is True
    assert res["format_score"] == 1.0
    assert res["valid_step_count"] == 64
    assert res["bar_count"] == 7
    assert len(res["errors"]) == 0

def test_parse_completion_invalid():
    # Step 0 cannot start with hold '_'
    text = "_ G4 E4 C3\n" + "\n".join(["C5 G4 E4 C3"] * 63)
    res = parse_completion(text)
    assert res["is_valid"] is False
    assert any("cannot start with hold" in e for e in res["errors"])

    # Wrong token count
    text_bad = "C5 G4\n" + "\n".join(["C5 G4 E4 C3"] * 63)
    res_bad = parse_completion(text_bad)
    assert res_bad["is_valid"] is False

def test_round_trip_melodies():
    melodies_file = os.path.join(PROCESSED_DIR, "melodies.jsonl")
    assert os.path.exists(melodies_file), f"Missing {melodies_file}"

    with open(melodies_file) as f:
        melodies = [json.loads(line) for line in f]

    assert len(melodies) >= 20
    test_sample = melodies[:20]

    for item in test_sample:
        orig_tokens = item["tokens"]
        assert len(orig_tokens) == 64

        # Convert to music21 Score
        sc = tokens_to_score(orig_tokens)
        # Convert back to tokens
        reconstructed = score_to_tokens(sc)[0]

        assert len(reconstructed) == 64
        for step_i in range(64):
            assert reconstructed[step_i] == orig_tokens[step_i], (
                f"Mismatch in melody {item['id']} at step {step_i}: "
                f"expected {orig_tokens[step_i]}, got {reconstructed[step_i]}"
            )

def test_round_trip_bach_windows():
    bach_file = os.path.join(PROCESSED_DIR, "bach_windows.jsonl")
    assert os.path.exists(bach_file), f"Missing {bach_file}"

    with open(bach_file) as f:
        bach_examples = [json.loads(line) for line in f]

    assert len(bach_examples) >= 20
    # Pick 20 diverse examples
    test_sample = bach_examples[::max(1, len(bach_examples)//20)][:20]

    for item in test_sample:
        parsed = parse_completion(item["completion"])
        assert parsed["is_valid"] is True
        step_lines = parsed["step_lines"]

        # Reconstruct 4-voice token arrays
        s_tokens = [s for s, a, t, b in step_lines]
        a_tokens = [a for s, a, t, b in step_lines]
        t_tokens = [t for s, a, t, b in step_lines]
        b_tokens = [b for s, a, t, b in step_lines]

        orig_4voices = [s_tokens, a_tokens, t_tokens, b_tokens]

        # Convert to score
        sc = tokens_to_score(orig_4voices)
        # Convert back to tokens
        reconstructed_4voices = score_to_tokens(sc)

        assert len(reconstructed_4voices) == 4
        voice_names = ["Soprano", "Alto", "Tenor", "Bass"]
        for v_i in range(4):
            for step_i in range(64):
                exp = orig_4voices[v_i][step_i]
                got = reconstructed_4voices[v_i][step_i]
                assert got == exp, (
                    f"Mismatch in Bach example {item['id']} ({voice_names[v_i]}) at step {step_i}: "
                    f"expected {exp}, got {got}"
                )

def test_source_score_round_trip():
    # Original music21 score -> tokens -> score, checking pitches and onsets
    from music21 import corpus, stream
    from src.data_prep import get_time_signature

    chorales = list(corpus.chorales.Iterator())
    ch = next(c for c in chorales if len(c.parts) == 4 and get_time_signature(c) == "4/4")

    # Slice 8 measures
    score_8bar = stream.Score()
    for p in ch.parts:
        ms = list(p.getElementsByClass("Measure"))
        start_m = 1 if ms[0].quarterLength < 4.0 or ms[0].paddingLeft > 0 else 0
        p_8 = stream.Part()
        for m in ms[start_m : start_m + 8]:
            p_8.append(m)
        score_8bar.append(p_8)

    tokens = score_to_tokens(score_8bar)
    recon_score = tokens_to_score(tokens)

    # Check onsets and pitches between score_8bar and recon_score
    for p_idx in range(4):
        orig_flat = score_8bar.parts[p_idx].flatten()
        recon_flat = recon_score.parts[p_idx].flatten()

        orig_notes = [n for n in orig_flat.notes if n.offset < 32.0]
        recon_notes = [n for n in recon_flat.notes if n.offset < 32.0]

        # Verify sounding notes at grid onsets
        for s in range(64):
            offset = s * 0.5
            o_notes = [n for n in orig_notes if n.offset <= offset < n.offset + n.quarterLength]
            r_notes = [n for n in recon_notes if n.offset <= offset < n.offset + n.quarterLength]
            if o_notes and r_notes:
                assert o_notes[0].pitch.midi == r_notes[0].pitch.midi

