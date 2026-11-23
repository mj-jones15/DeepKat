"""export.py: Bach completions render to MIDI/MusicXML that round-trip; listening set is blind + keyed."""
import json

import numpy as np
import os

from music21 import converter

import src.export as export
from src.config import PROCESSED_DIR
from src.tokenizer import parse_completion, score_to_tokens


def _bach(n):
    with open(os.path.join(PROCESSED_DIR, "bach_windows.jsonl")) as f:
        return [r for r in map(json.loads, f) if r["split"] == "val" and r["shift"] == 0][:n]


def test_completion_round_trips_through_musicxml(tmp_path):
    r = _bach(1)[0]
    export.write_score(export.completion_to_score(r["completion"]), str(tmp_path / "x"))
    assert (tmp_path / "x.mid").stat().st_size > 0
    back = score_to_tokens(converter.parse(str(tmp_path / "x.musicxml")))
    steps = parse_completion(r["completion"])["step_lines"]
    assert back == [[s[v] for s in steps] for v in range(4)]


def test_unparseable_completion_is_skipped():
    assert export.completion_to_score("C5 G4\nnonsense") is None


def test_listening_set_is_blind_and_keyed(tmp_path, monkeypatch):
    rows = _bach(8)
    samples_dir = tmp_path / "eval_samples"
    samples_dir.mkdir()
    for m in ["B1", "B2"]:
        with open(samples_dir / f"{m}_test.jsonl", "w") as f:
            for i, r in enumerate(rows):
                bad = m == "B2" and i == 0  # one unrenderable sample: that melody must be excluded
                f.write(json.dumps({"id": r["id"], "completion": "junk" if bad else r["completion"]}) + "\n")
    monkeypatch.setattr(export, "OUTPUTS_DIR", str(tmp_path))
    key = export.build_listening_set(["B1", "B2"], n_melodies=3, out_dir=str(tmp_path / "listening"))
    assert len(key["files"]) == 6 and key["missing"] == [] and rows[0]["id"] not in key["melodies"]
    assert key["melodies_rendered_by_all"] == 7
    names = {f[:-4] for f in os.listdir(tmp_path / "listening") if f.endswith(".mid")}
    assert names == set(key["files"])  # files are named only by random ids
    assert not any(m in n for n in names for m in ["B1", "B2"])
    import csv
    sheet = list(csv.DictReader(open(tmp_path / "listening" / "ratings.csv")))
    assert len(sheet) == export.N_LISTENERS * 6
    first = [r for r in sheet if r["listener"] == "1"]
    assert sorted(r["file"] for r in first) == sorted(key["files"])  # each listener hears every clip once
    orders = {tuple(r["file"] for r in sheet if r["listener"] == str(k)) for k in range(1, 4)}
    assert len(orders) > 1  # play order differs between listeners
    assert (tmp_path / "listening" / "INSTRUCTIONS.md").exists()


def test_listening_set_records_methods_that_cannot_render(tmp_path, monkeypatch):
    rows = _bach(4)
    samples_dir = tmp_path / "eval_samples"
    samples_dir.mkdir()
    for m in ["B1", "B3"]:
        with open(samples_dir / f"{m}_test.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps({"id": r["id"], "completion": "junk" if m == "B3" else r["completion"]}) + "\n")
    monkeypatch.setattr(export, "OUTPUTS_DIR", str(tmp_path))
    key = export.build_listening_set(["B1", "B3", "C9"], n_melodies=2, out_dir=str(tmp_path / "listening"))
    assert key["methods_without_samples"] == ["C9"]
    assert len(key["files"]) == 2 and len(key["missing"]) == 2
    assert key["renderable_per_method"] == {"B1": 4, "B3": 0}


def test_listening_analysis_on_simulated_ratings(tmp_path, monkeypatch):
    """Fill the generated sheet with fake ratings where B2 is always rated higher; analysis must see it."""
    import pandas as pd
    from src.listening import analyze, load
    rows = _bach(6)
    samples_dir = tmp_path / "eval_samples"
    samples_dir.mkdir()
    for m in ["B1", "B2"]:
        with open(samples_dir / f"{m}_test.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps({"id": r["id"], "sample": 0, "completion": r["completion"]}) + "\n")
    monkeypatch.setattr(export, "OUTPUTS_DIR", str(tmp_path))
    key = export.build_listening_set(["B1", "B2"], n_melodies=3, out_dir=str(tmp_path / "listening"))
    sheet = pd.read_csv(tmp_path / "listening" / "ratings.csv")
    sheet = sheet[sheet["listener"] <= 4].copy()  # 4 listeners took part
    method = sheet["file"].map(lambda f: key["files"][f]["method"])
    for c in export.RATING_COLS:
        sheet[c] = np.where(method == "B2", 4, 2)
    sheet["favorite"] = (method == "B2").astype(int)
    sheet.to_csv(tmp_path / "filled.csv", index=False)
    res = analyze(load(str(tmp_path / "filled.csv"), str(tmp_path / "listening" / "key.json")),
                  str(tmp_path / "analysis"))
    overall = res[res["scale"] == "overall"].set_index("method")["mean"]
    assert overall["B2"] == 4 and overall["B1"] == 2
    pw = pd.read_csv(tmp_path / "analysis" / "pairwise.csv").iloc[0]
    assert pw["B_higher"] == 1.0 and pw["n"] == 12
    fav = pd.read_csv(tmp_path / "analysis" / "favorites.csv", index_col=0)["favorite_share"]
    assert fav["B2"] == 1.0 and fav["B1"] == 0.0
