"""src/report.py builds figures and tables from fake SFT/GRPO logs and results.csv."""
import os

import pandas as pd

import src.report as report
from src.grpo import LOG_FIELDS
from src.eval import RESULT_FIELDS


def test_report_from_fake_logs(tmp_path, monkeypatch):
    out = tmp_path / "outputs"
    (out / "sft_bach").mkdir(parents=True)
    pd.DataFrame({"step": [1, 2, 3], "epoch": 1, "seed": 2026, "lr": 1e-4, "train_loss": [1.0, 0.8, 0.6],
                  "val_loss": [None, None, 0.7], "sec_per_step": 0.8}).to_csv(out / "sft_bach" / "log.csv", index=False)
    (out / "b2_rules").mkdir()
    g = pd.DataFrame({k: [0.5] * 30 for k in LOG_FIELDS})
    g["step"] = range(1, 31)
    g[["r_rhythm", "r_spicy", "r_repeat"]] = None
    g.to_csv(out / "b2_rules" / "log.csv", index=False)
    rows = [{k: 0.5 for k in RESULT_FIELDS} | {"method": m, "split": "test"} for m in ["B0", "B1", "B1"]]
    pd.DataFrame(rows).to_csv(out / "results.csv", index=False)

    monkeypatch.setattr(report, "OUTPUTS_DIR", str(out))
    monkeypatch.setattr(report, "REPORT_DIR", str(out / "report"))
    monkeypatch.setattr(report, "FIG_DIR", str(out / "report" / "figures"))
    report.main()

    figs = set(os.listdir(out / "report" / "figures"))
    assert {"sft_bach_loss.png", "grpo_b2_rules.png", "grpo_compare.png", "results_test.png"} <= figs
    table = pd.read_csv(out / "report" / "results_table.csv")
    assert list(table["method"]) == ["B0", "B1"]  # duplicate B1 collapsed to latest
    assert pd.read_csv(out / "report" / "grpo_summary.csv")["steps"].tolist() == [30]
