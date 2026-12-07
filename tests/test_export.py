"""export.py: completions render to MIDI/MusicXML that round-trip, as sung SATB voices, without
filename collisions; audition set; future-work listening-study tooling (blind + keyed)."""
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


def test_future_work_listening_set_is_blind_and_keyed(tmp_path, monkeypatch):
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


def test_future_work_listening_set_records_unrenderable(tmp_path, monkeypatch):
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


def test_future_work_listening_analysis_on_simulated_ratings(tmp_path, monkeypatch):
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


def _write_samples(tmp_path, method, rows, ids=None, junk=()):
    d = tmp_path / "eval_samples"
    d.mkdir(exist_ok=True)
    with open(d / f"{method}_test.jsonl", "w") as f:
        for k in range(2):  # 2 samples per window, sample-major like eval.py
            for i, r in enumerate(rows):
                text = "junk" if i in junk else r["completion"]
                f.write(json.dumps({"id": (ids or [x["id"] for x in rows])[i], "sample": k,
                                    "completion": text}) + "\n")


def test_windows_sharing_an_id_do_not_overwrite(tmp_path, monkeypatch):
    rows = _bach(3)
    _write_samples(tmp_path, "B2", rows, ids=["sec_a", "sec_a", "sec_b"])  # two windows of one section
    monkeypatch.setattr(export, "OUTPUTS_DIR", str(tmp_path))
    done, skipped = export.export_method("B2")
    files = sorted(f for f in os.listdir(tmp_path / "exports" / "B2") if f.endswith(".mid"))
    assert done == 6 and skipped == 0 and len(files) == 6
    assert files[:2] == ["sec_a_w0_s0.mid", "sec_a_w0_s1.mid"] and "sec_a_w1_s0.mid" in files


def test_parts_are_sung_voices():
    from music21 import converter
    import tempfile
    score = export.completion_to_score(_bach(1)[0]["completion"])
    names = [p.getInstrument().instrumentName for p in score.parts]
    assert names == ["Soprano", "Alto", "Tenor", "Bass"]
    with tempfile.TemporaryDirectory() as d:
        export.write_score(score, os.path.join(d, "x"))
        assert "Soprano" in open(os.path.join(d, "x.musicxml")).read()


def test_audition_set_has_bach_reference_and_every_method(tmp_path, monkeypatch):
    rows = _bach(3)
    _write_samples(tmp_path, "B1", rows)
    _write_samples(tmp_path, "C2", rows, junk=(0,))  # C2 cannot render window 0 -> default skips it
    monkeypatch.setattr(export, "OUTPUTS_DIR", str(tmp_path))
    out = export.build_audition(methods=["B1", "C2", "C9"])  # C9 has no samples: ignored
    assert os.path.basename(out) == f"{rows[1]['id']}_w0"
    files = sorted(f for f in os.listdir(out) if f.endswith(".musicxml"))
    assert files[0].startswith("00_real_Bach_") and files[1:] == ["01_B1.musicxml", "02_C2.musicxml"]


def test_essen_split_exports_to_its_own_folder(tmp_path, monkeypatch):
    rows = _bach(2)
    d = tmp_path / "eval_samples"
    d.mkdir()
    with open(d / "C2_essen.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps({"id": "essen_" + r["id"], "sample": 0, "completion": r["completion"]}) + "\n")
    monkeypatch.setattr(export, "OUTPUTS_DIR", str(tmp_path))
    assert export.export_method("C2", "essen") == (2, 0)
    assert len(os.listdir(tmp_path / "exports_essen" / "C2")) == 4 and not (tmp_path / "exports").exists()
    out = export.build_audition(methods=["C2"], split="essen")
    assert os.path.basename(out).startswith("essen_")
