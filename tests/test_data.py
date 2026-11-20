"""A4-A6: split integrity of the committed processed data."""
import json
import os

from src.config import PROCESSED_DIR


def _load(name):
    with open(os.path.join(PROCESSED_DIR, name)) as f:
        return [json.loads(l) for l in f]


def test_split_is_by_tune_and_about_ten_percent():
    rows = _load("melodies.jsonl")
    test = [r for r in rows if r["split"] == "test"]
    train = [r for r in rows if r["split"] == "rl_train"]
    assert len(test) + len(train) == len(rows)
    assert not ({r["tune_id"] for r in test} & {r["tune_id"] for r in train})
    assert not ({tuple(r["tokens"]) for r in test} & {tuple(r["tokens"]) for r in train})
    assert len(test) >= 50 and 0.08 <= len(test) / len(rows) <= 0.12
    assert len({tuple(r["tokens"]) for r in rows}) == len(rows)  # deduplicated


def test_splits_json_matches_jsonl():
    splits = json.load(open(os.path.join(PROCESSED_DIR, "splits.json")))
    rows = _load("melodies.jsonl")
    assert set(splits["test"]) == {r["id"] for r in rows if r["split"] == "test"}
    assert set(splits["rl_train"]) == {r["id"] for r in rows if r["split"] == "rl_train"}


def test_essen_rows_have_ids_for_eval():
    rows = _load("essen_melodies.jsonl")
    assert rows and all("id" in r and len(r["tokens"]) == 64 for r in rows)
    assert len({r["id"] for r in rows}) == len(rows)
