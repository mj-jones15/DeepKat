"""Eval pipeline: batched generation, metrics, results.csv handling."""
import csv
import json
import os
from collections import Counter

import pytest
import torch

from src.config import PROCESSED_DIR, PROJECT_ROOT
from src.metrics import chord_bigrams, jensen_shannon
from src.tokenizer import parse_completion

MODEL_DIR = os.path.join(PROJECT_ROOT, "models", "Qwen3-0.6B-Base")


def _bach(n=2):
    with open(os.path.join(PROCESSED_DIR, "bach_windows.jsonl")) as f:
        return [r for r in map(json.loads, f) if r["split"] == "val"][:n]


def test_chord_bigrams_are_transposition_invariant():
    rows = [r for r in map(json.loads, open(os.path.join(PROCESSED_DIR, "bach_windows.jsonl")))]
    by = {(r["chorale_idx"], r["start_offset"], r["shift"]): r for r in rows}
    key = next(k for k in by if k[2] == 0 and (k[0], k[1], 2) in by)
    a = chord_bigrams(parse_completion(by[key]["completion"])["step_lines"])
    b = chord_bigrams(parse_completion(by[(key[0], key[1], 2)]["completion"])["step_lines"])
    assert a == b and sum(a.values()) > 0


def test_jensen_shannon_bounds():
    p = Counter({"x": 3, "y": 1})
    assert jensen_shannon(p, p) == 0.0
    assert abs(jensen_shannon(p, Counter({"z": 5})) - 1.0) < 1e-9


def test_old_results_header_is_moved_aside(tmp_path):
    from src.eval import append_result_row, RESULT_FIELDS
    path = str(tmp_path / "results.csv")
    with open(path, "w") as f:
        f.write("method,old_col\nB0,1\n")
    append_result_row(path, {k: "" for k in RESULT_FIELDS} | {"method": "B1"})
    assert open(tmp_path / "results_old1.csv").read().startswith("method,old_col")
    rows = list(csv.DictReader(open(path)))
    assert list(rows[0].keys()) == RESULT_FIELDS and rows[0]["method"] == "B1"


@pytest.mark.skipif(not os.path.isdir(MODEL_DIR), reason="tokenizer not downloaded")
def test_batched_eval_runs_on_tiny_model():
    from transformers import AutoTokenizer
    from src.eval import evaluate_model_on_melodies
    from src.sft import get_music_tokens
    from tests.test_grpo import tiny_qwen
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    tok.add_tokens(get_music_tokens())
    model = tiny_qwen(vocab_size=len(tok))
    melodies = [{"id": r["id"], "prompt": r["prompt"], "tokens": r["s_tokens"]} for r in _bach(3)]
    torch.manual_seed(0)
    res = evaluate_model_on_melodies(model, tok, melodies, max_new_tokens=8, device=torch.device("cpu"),
                                     batch_size=2)
    assert res["count"] == 3 and len(res["results"]) == 3
    assert all(r["completion"] is not None for r in res["results"])
    assert 0.0 <= res["mean_rules_reward"] <= 1.0 and 0 <= res["mean_completion_tokens"] <= 8


def test_score_completions_samples_valid_only_and_equal_n():
    import math
    from src.eval import score_completions, EQUAL_N
    rows = _bach(2)
    melodies = [{"id": r["id"], "tokens": r["s_tokens"]} for r in rows]
    # 2 melodies x 2 samples: sample 0 = real Bach, sample 1 = junk
    comps = [{"text": r["completion"], "stopped": True, "n_tokens": 525} for r in rows] + \
            [{"text": "junk", "stopped": False, "n_tokens": 540}] * 2
    res = score_completions(melodies, comps, n_samples=2)
    assert res["n_outputs"] == 4 and res["n_valid"] == 2 and res["format_valid_rate"] == 0.5
    assert [(r["id"], r["sample"]) for r in res["results"]] == \
        [(rows[0]["id"], 0), (rows[1]["id"], 0), (rows[0]["id"], 1), (rows[1]["id"], 1)]
    # held-out metrics use valid outputs only: junk does not drag in the "empty parse" defaults
    bach_only = score_completions(melodies, comps[:2])
    assert res["valid_mean_leap_size"] == bach_only["valid_mean_leap_size"]
    assert math.isnan(res["bach_bigram_jsd"])  # fewer than EQUAL_N valid outputs -> not reported
    assert EQUAL_N > 2


def test_equal_n_stats_on_bach():
    from src.eval import equal_n_corpus_stats
    texts = [r["completion"] for r in _bach(40)]
    st = equal_n_corpus_stats(texts, n=30, draws=3)
    assert 0 < st["bach_bigram_jsd"] < 1 and 0 < st["bigram_diversity"] <= 1


def test_spacing_rate_is_a_rate_when_bass_rests():
    """Regression: the denominator used all-4-sounding steps, so a resting bass pushed the rate above 1."""
    from src.metrics import compute_held_out_metrics
    lines = []
    for b in range(8):
        lines += ["C6 C4 C3 ."] + ["_ _ _ ."] * 7  # S-A and A-T both > an octave; bass rests
        if b < 7:
            lines.append("|")
    m = compute_held_out_metrics("\n".join(lines))
    assert m["spacing_violations_rate"] == 1.0
