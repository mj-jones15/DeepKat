"""src/report.py builds figures, CI and contrast tables from realistic eval outputs; src/stats.py basics."""
import json
import os

import numpy as np
import pandas as pd

import src.report as report
from src.config import PROCESSED_DIR
from src.eval import RESULT_FIELDS, score_completions
from src.grpo import LOG_FIELDS
from src.stats import bootstrap_ci, paired_bootstrap


def test_bootstrap_ci_and_paired():
    ci = bootstrap_ci(np.array([1.0, 1.0, 1.0, np.nan]))
    assert ci["mean"] == 1.0 and ci["lo"] == 1.0 and ci["n"] == 3
    a = {f"m{i}": [1.0, 1.0] for i in range(20)}
    b = {f"m{i}": [0.0, np.nan] for i in range(20)}
    res = paired_bootstrap(a, b)
    assert res["diff"] == 1.0 and res["p"] == 0.0 and res["n"] == 20
    same = paired_bootstrap(a, a)
    assert same["diff"] == 0.0 and same["p"] == 1.0


def _write_eval(out, method, rows, junk_every=0):
    """Score real Bach completions (some replaced by junk) exactly as eval.py does; write its outputs."""
    melodies = [{"id": r["id"], "tokens": r["s_tokens"]} for r in rows]
    comps = [{"text": "junk" if junk_every and i % junk_every == 0 else r["completion"], "stopped": True,
              "n_tokens": 525} for i, r in enumerate(rows)]
    s = score_completions(melodies, comps)
    (out / "eval_samples").mkdir(exist_ok=True)
    with open(out / "eval_samples" / f"{method.replace('@', '_at_')}_test.jsonl" if "@" in method
              else out / "eval_samples" / f"{method}_test.jsonl", "w") as f:
        for r in s["results"]:
            f.write(json.dumps(r) + "\n")
    return {k: s.get(k, "") for k in RESULT_FIELDS} | {"method": method, "split": "test", "two_shot": False}


def test_report_end_to_end(tmp_path, monkeypatch):
    out = tmp_path / "outputs"
    (out / "sft_bach").mkdir(parents=True)
    pd.DataFrame({"step": [1, 2, 3], "epoch": 1, "seed": 2026, "lr": 1e-4, "train_loss": [1.0, 0.8, 0.6],
                  "val_loss": [None, None, 0.7], "sec_per_step": 0.8}).to_csv(out / "sft_bach" / "log.csv", index=False)
    (out / "b2_rules").mkdir()
    g = pd.DataFrame({k: [0.5] * 30 for k in LOG_FIELDS})
    g["step"] = range(1, 31)
    g.to_csv(out / "b2_rules" / "log.csv", index=False)

    with open(os.path.join(PROCESSED_DIR, "bach_windows.jsonl")) as f:
        rows = [r for r in map(json.loads, f) if r["split"] == "val" and r["shift"] == 0][:40]
    results = [_write_eval(out, "B1", rows), _write_eval(out, "B2", rows, junk_every=4),
               _write_eval(out, "C2@50", rows, junk_every=2), _write_eval(out, "C2@100", rows, junk_every=3)]
    results[2]["train_steps"], results[3]["train_steps"] = 50, 100
    pd.DataFrame(results).to_csv(out / "results.csv", index=False)

    monkeypatch.setattr(report, "OUTPUTS_DIR", str(out))
    monkeypatch.setattr(report, "REPORT_DIR", str(out / "report"))
    monkeypatch.setattr(report, "FIG_DIR", str(out / "report" / "figures"))
    report.main()

    figs = set(os.listdir(out / "report" / "figures"))
    assert {"sft_bach_loss.png", "grpo_b2_rules.png", "grpo_compare.png", "results_test_rules.png",
            "results_test_style.png", "ci_test.png", "snapshots_test.png"} <= figs
    table = pd.read_csv(out / "report" / "results_table.csv")
    assert list(table["method"]) == ["B1", "B2"]  # snapshots kept out of the main table
    ci = pd.read_csv(out / "report" / "ci_table.csv")
    v = ci[(ci["method"] == "B2") & (ci["metric"] == "format_valid")].iloc[0]
    assert abs(v["mean"] - 0.75) < 1e-9 and v["lo"] <= 0.75 <= v["hi"]
    con = pd.read_csv(out / "report" / "paired_contrasts.csv")
    fv = con[(con["A"] == "B2") & (con["B"] == "B1") & (con["metric"] == "format_valid")].iloc[0]
    assert abs(fv["diff"] + 0.25) < 1e-9 and fv["hi"] < 0
    assert len(pd.read_csv(out / "report" / "results_snapshots.csv")) == 2
    assert "Paired comparisons" in open(out / "report" / "summary.md").read()
