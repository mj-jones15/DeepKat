"""Build report figures and summary tables from the run logs.  python src/report.py

Reads   outputs/results.csv, outputs/eval_samples/*.jsonl, outputs/<run>/log.csv (SFT, warmup, GRPO)
Writes  outputs/report/figures/*.png, outputs/report/results_table.csv (+ results_snapshots.csv),
        outputs/report/ci_table.csv, outputs/report/paired_contrasts.csv,
        outputs/report/grpo_summary.csv, outputs/report/summary.md
Safe to re-run any time: it only reads logs and overwrites outputs/report/.
"""
import glob
import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")  # no display on the cluster
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import OUTPUTS_DIR
from src.stats import bootstrap_ci, melody_means, paired_bootstrap

REPORT_DIR = os.path.join(OUTPUTS_DIR, "report")
FIG_DIR = os.path.join(REPORT_DIR, "figures")
SMOOTH = 10  # rolling-mean window (steps) for noisy GRPO curves; 4 prompts/step is noisy
COMPONENTS = ["format", "range", "parallels", "melody", "r_rhythm", "r_sync", "r_spicy", "r_spicy_v2", "r_repeat"]
TABLE_COLS = ["method", "train_steps", "split", "count", "n_samples",
              # reward-side (what training optimized or could see)
              "mean_rules_reward", "format_valid_rate", "exact_melody_rate", "eos_rate", "mean_parallels",
              "mean_melody", "mean_custom_v1", "mean_custom_v2", "mean_r_rhythm", "mean_sync_frac", "mean_r_sync",
              "mean_r_spicy", "mean_r_spicy_v2", "mean_r_repeat",
              # held-out (never in any reward), over valid outputs only
              "n_valid", "valid_voice_crossing_rate", "valid_spacing_violations_rate", "valid_mean_leap_size",
              "valid_final_chord_sanity", "valid_onset_density", "valid_rhythmic_independence",
              "bach_bigram_jsd", "bigram_diversity"]
METHOD_ORDER = ["BACH_ref", "B0", "B1", "B2", "B2_400", "B3_v1", "B3", "C2_v1", "C2", "C2_400", "C3",
                "warmup_v1_check", "warmup_v2_check"]
# GRPO run directory -> method label used in tables/figures; runs continued as "<run>_400" are drawn
# once, as their continuation (the first 200 steps are identical).
RUN_LABELS = {"b2_rules": "B2", "b2_rules_400": "B2 (to 400)", "b3_warmup_rules": "B3_v1",
              "b3_warmup_v2_rules": "B3", "c2_custom_v1": "C2_v1", "c2_custom_v2": "C2",
              "c2_custom_v2_400": "C2 (to 400)", "c3_warmup_v2_custom_v2": "C3"}
COLORS = {"B0": "#7f7f7f", "B1": "#1f77b4", "B2": "#2ca02c", "B2_400": "#98df8a", "B3_v1": "#ff9896",
          "B3": "#d62728", "C2_v1": "#bcbd22", "C2": "#9467bd", "C2_400": "#e377c2", "C3": "#8c564b"}
DIAGNOSTIC_ROWS = ("warmup_v1_check", "warmup_v2_check")  # in the tables, left out of the figures


def method_color(label):
    return COLORS.get(label.replace(" (to 400)", "_400"))


# Per-output metrics with bootstrap CIs (keys of eval.py's per-sample "values").
CI_METRICS = ["rules_reward", "format_valid", "exact_melody", "parallels", "custom_v2", "sync_frac", "r_spicy_v2",
              "final_chord_sanity", "mean_leap_size", "voice_crossing_rate", "rhythmic_independence"]
# (A, B, question) paired on the same test melodies.
CONTRASTS = [("B1", "B0", "does Bach SFT learn the task?"),
             ("B2", "B1", "does GRPO (rules) improve on SFT?"),
             ("B2_400", "B2", "do 200 more GRPO steps help?"),
             ("B3", "B3_v1", "does a format-valid warmup fix B3?"),
             ("B2", "B3", "does Bach imitation help RL (rules)?"),
             ("C2", "B2", "custom v2 vs rules reward, from Bach SFT"),
             ("C2", "C2_v1", "reward v2 (syncopation + sus) vs v1"),
             ("C2_400", "C2", "do 200 more custom-reward steps help?"),
             ("C3", "B3", "custom v2 vs rules reward, from warmup"),
             ("C2", "C3", "does Bach imitation help RL (custom)?")]
SPLIT_TITLES = {"test": "Nottingham test melodies (102)", "essen": "Essen folk melodies (51, different corpus)",
                "bach_val": "Bach val melodies (74)"}


def find_runs():
    """Split outputs/<run>/log.csv into SFT-style logs (train_loss) and GRPO logs (mean_reward)."""
    sft, grpo = {}, {}
    for path in sorted(glob.glob(os.path.join(OUTPUTS_DIR, "*", "log.csv"))):
        name = os.path.basename(os.path.dirname(path))
        df = pd.read_csv(path)
        if df.empty:
            continue
        if "mean_reward" in df.columns:
            grpo[name] = df
        elif "train_loss" in df.columns:
            sft[name] = df
    return sft, grpo


def plot_sft(sft):
    for name, df in sft.items():
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(df["step"], df["train_loss"], label="train loss", alpha=0.8)
        val = df.dropna(subset=["val_loss"])
        if not val.empty:
            ax.plot(val["step"], val["val_loss"], "o-", label="val loss")
        ax.set(xlabel="optimizer step", ylabel="cross-entropy loss", title=f"{name}: loss")
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(FIG_DIR, f"{name}_loss.png"), dpi=150)
        plt.close(fig)


def smooth(s):
    return s.rolling(SMOOTH, min_periods=1).mean()


def plot_grpo_run(name, df):
    """One 2x2 panel per run: reward, reward components, validity/EOS, KL."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    ax = axes[0, 0]
    ax.plot(df["step"], df["mean_reward"], alpha=0.25, color="C0")
    ax.plot(df["step"], smooth(df["mean_reward"]), color="C0", label=f"mean reward ({SMOOTH}-step avg)")
    ax.set(xlabel="step", ylabel="reward", title="Reward being optimized")
    ax.legend()
    ax = axes[0, 1]
    for c in COMPONENTS:
        if c in df.columns and df[c].notna().any():
            ax.plot(df["step"], smooth(df[c]), label=c)
    ax.set(xlabel="step", ylabel="score (0-1)", title="Reward components", ylim=(-0.02, 1.02))
    ax.legend(fontsize=8)
    ax = axes[1, 0]
    ax.plot(df["step"], smooth(df["format_valid_rate"]), label="format-valid rate")
    ax.plot(df["step"], smooth(df["eos_rate"]), label="EOS rate")
    ax.set(xlabel="step", ylabel="fraction of samples", title="Validity (training samples, T=1.0)", ylim=(-0.02, 1.02))
    ax.legend()
    ax = axes[1, 1]
    ax.plot(df["step"], df["kl"], color="C3")
    ax.set(xlabel="step", ylabel="KL to start checkpoint (k3)", title="Drift from starting checkpoint")
    fig.suptitle(f"GRPO run: {name}")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, f"grpo_{name}.png"), dpi=150)
    plt.close(fig)


def plot_c2_paper(df, snaps, b1_custom_v2):
    """Main-text report figure for the final model (C2_400). Only the reward terms this run optimized
    (custom v2), so v1-only columns are left out. Steps 1-200 are the C2 run, continued to 400."""
    blue, orange, aqua, yellow, magenta = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.0), gridspec_kw={"width_ratios": [1.15, 1.15, 0.8]})

    ax = axes[0]
    ax.plot(df["step"], df["mean_reward"], color=blue, alpha=0.2, lw=1)
    ax.plot(df["step"], smooth(df["mean_reward"]), color=blue, lw=2, label=f"training ({SMOOTH}-step avg, T=1.0)")
    # Held-out check: the same reward on the 102 test melodies, every 50 steps (step 0 = Bach SFT start).
    if not snaps.empty:
        s = snaps[snaps["method"].str.startswith("C2@")].copy()
        s["step"] = s["method"].str.split("@").str[1].astype(int)
        s = s.sort_values("step")
        x = [0] + s["step"].tolist()
        y = [b1_custom_v2] + s["mean_custom_v2"].tolist()
        ax.plot(x, y, color=orange, lw=2, marker="o", ms=6, label="test melodies (T=0.7)")
    ax.set(xlabel="GRPO step", ylabel="custom reward (v2)", title="(a) Reward being optimized")
    ax.legend(loc="lower right", fontsize=9, frameon=False)

    ax = axes[1]
    for col, label, c in [("rules_reward", "rules reward", blue), ("format_valid_rate", "fully valid samples", orange),
                          ("parallels", "parallels (1 = none)", aqua), ("r_sync", "syncopation term", yellow),
                          ("r_spicy_v2", "resolved dissonance term", magenta)]:
        ax.plot(df["step"], smooth(df[col]), color=c, lw=2, label=label)
    ax.set(xlabel="GRPO step", ylabel="score (0-1)", title="(b) Reward components (training)", ylim=(0, 1.02))
    # Legend for (b) goes along the figure bottom: inside the panel it covers the curves.
    handles, labels = ax.get_legend_handles_labels()

    ax = axes[2]
    ax.plot(df["step"], df["kl"], color=blue, lw=1.5)
    ax.set(xlabel="GRPO step", ylabel="KL to Bach SFT start (k3)", title="(c) Drift from start", ylim=(0, None))

    for ax in axes:
        ax.axvline(200, color="#9c9c9c", ls="--", lw=1)  # C2 (200 steps) continued to 400
        ax.grid(alpha=0.25, lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].text(203, axes[0].get_ylim()[1], "C2 ends,\ncontinued", va="top", fontsize=8, color="#6b6b6b")
    fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=9, frameon=False,
               title="(b) components:", title_fontsize=9, alignment="left")
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG_DIR, f"c2_400_training.{ext}"), dpi=200)
    plt.close(fig)


def plot_grpo_compare(grpo):
    """Overlay all GRPO runs (training samples). The optimized reward has a different scale for rules
    (0-1) and custom (-0.3-1.7) runs, so the rules reward (logged for every run) is shown alongside it."""
    runs = {n: df for n, df in grpo.items() if f"{n}_400" not in grpo}
    metrics = [("mean_reward", "reward being optimized", None), ("rules_reward", "rules reward", (0, 1.02)),
               ("format_valid_rate", "format-valid rate", (0, 1.02)), ("melody", "melody score", (0, 1.02)),
               ("parallels", "parallels score (1 = none)", (0, 1.02))]
    fig, axes = plt.subplots(1, len(metrics), figsize=(22, 4.2))
    for ax, (col, label, ylim) in zip(axes, metrics):
        for name, df in runs.items():
            lab = RUN_LABELS.get(name, name)
            ax.plot(df["step"], smooth(df[col]), label=lab, color=method_color(lab), lw=1.6)
        ax.set(xlabel="GRPO step", title=label)
        if ylim:
            ax.set_ylim(*ylim)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle(f"GRPO training curves ({SMOOTH}-step rolling mean of training samples at T=1.0; "
                 "runs continued to 400 steps include their first 200)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "grpo_compare.png"), dpi=150)
    plt.close(fig)


def results_table():
    """Latest row per (method, split), canonical order. GRPO snapshot rows ("C2@100") come back separately."""
    path = os.path.join(OUTPUTS_DIR, "results.csv")
    if not os.path.exists(path):
        return pd.DataFrame(), pd.DataFrame()
    df = pd.read_csv(path)
    df = df.drop_duplicates(subset=["method", "split"], keep="last")
    snaps = df[df["method"].str.contains("@")].copy()
    df = df[~df["method"].str.contains("@")]
    rank = {m: i for i, m in enumerate(METHOD_ORDER)}
    df = df.assign(_r=df["method"].map(lambda m: rank.get(m, len(rank)))).sort_values(["split", "_r", "method"])
    return df[[c for c in TABLE_COLS if c in df.columns]].reset_index(drop=True), snaps


def load_sample_values(table):
    """{(method, split): {metric: {melody id: [values]}}} from eval_samples files (new format only)."""
    out = {}
    for _, row in table.iterrows():
        two_shot = str(row.get("two_shot", "")).lower() == "true"
        path = os.path.join(OUTPUTS_DIR, "eval_samples", f"{row['method']}_{row['split']}{'_2shot' if two_shot else ''}.jsonl")
        if not os.path.exists(path):
            continue
        per = defaultdict(lambda: defaultdict(list))
        with open(path) as f:
            for r in map(json.loads, f):
                if "values" not in r:  # older eval format: no per-output values
                    break
                for k in CI_METRICS:
                    per[k][r["id"]].append(float(r["values"][k]))
        if per:
            out[(row["method"], row["split"])] = per
    return out


def ci_table(samples):
    rows = []
    for (method, split), per in samples.items():
        for k in CI_METRICS:
            ci = bootstrap_ci(melody_means(per[k]))
            rows.append({"method": method, "split": split, "metric": k, **{x: round(v, 4) if isinstance(v, float) else v
                                                                           for x, v in ci.items()}})
    return pd.DataFrame(rows)


def contrast_table(samples, split="test"):
    rows = []
    for a, b, question in CONTRASTS:
        if (a, split) not in samples or (b, split) not in samples:
            continue
        for k in CI_METRICS:
            res = paired_bootstrap(samples[(a, split)][k], samples[(b, split)][k])
            rows.append({"A": a, "B": b, "question": question, "metric": k,
                         **{x: round(v, 4) if isinstance(v, float) else v for x, v in res.items()}})
    return pd.DataFrame(rows)


CI_BACH_COLS = {"rules_reward": "mean_rules_reward", "format_valid": "format_valid_rate",
                "custom_v2": "mean_custom_v2", "sync_frac": "mean_sync_frac",
                "final_chord_sanity": "valid_final_chord_sanity", "mean_leap_size": "valid_mean_leap_size"}


def plot_ci(ci, table=None, split="test"):
    """Mean with 95% CI per method for the key metrics (error bars = bootstrap over melodies).
    Dashed line: the real Bach harmonizations (on Bach melodies) as a reference point."""
    d = ci[(ci["split"] == split) & ~ci["method"].isin(DIAGNOSTIC_ROWS)]
    if d.empty:
        return
    bach = None
    if table is not None and (table["method"] == "BACH_ref").any():
        bach = table[table["method"] == "BACH_ref"].iloc[0]
    rank = {m: i for i, m in enumerate(METHOD_ORDER)}
    methods = sorted(d["method"].unique(), key=lambda m: rank.get(m, len(rank)))
    fig, axes = plt.subplots(1, len(CI_BACH_COLS), figsize=(3.4 * len(CI_BACH_COLS), 4.2))
    for ax, k in zip(axes, CI_BACH_COLS):
        dk = d[d["metric"] == k].set_index("method").reindex(methods)
        for x, m in enumerate(methods):
            y, lo, hi = (float(dk.loc[m, c]) for c in ("mean", "lo", "hi"))
            ax.errorbar([x], [y], yerr=[[y - lo], [hi - y]], fmt="o", capsize=3, color=COLORS.get(m))
        if bach is not None and pd.notna(bach.get(CI_BACH_COLS[k])):
            ax.axhline(float(bach[CI_BACH_COLS[k]]), ls="--", color="grey", lw=1, label="real Bach")
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels(methods, rotation=45, ha="right", rotation_mode="anchor", fontsize=8)
        ax.set_title(k + (" (held-out)" if k in ("final_chord_sanity", "mean_leap_size") else ""), fontsize=9)
        ax.grid(axis="y", alpha=0.3)
    if bach is not None:
        axes[0].legend(fontsize=8, loc="lower right")
    fig.suptitle(f"{SPLIT_TITLES.get(split, split)}: mean and 95% bootstrap CI over melodies "
                 "(dashed: real Bach on Bach melodies)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, f"ci_{split}.png"), dpi=150)
    plt.close(fig)


def plot_style_tradeoff(ci, table=None, split="test"):
    """The custom reward's trade-off in one figure: resolved dissonances per 8 bars (r_spicy_v2 x 6;
    the score is min(1, count / 6), so x6 recovers the count, capped at 6) and the parallels score
    (1 = no parallel 5ths/octaves). Warmup-started runs are left out: their numbers reflect hacking."""
    methods = ["B1", "B2", "B2_400", "C2_v1", "C2", "C2_400"]
    d = ci[(ci["split"] == split) & ci["method"].isin(methods)]
    if d.empty:
        return
    bach = table[table["method"] == "BACH_ref"].iloc[0] if table is not None and (table["method"] == "BACH_ref").any() else None
    panels = [("r_spicy_v2", 6.0, "Resolved dissonances per 8 bars\n(7ths, 9ths, sus4 that step down to a chord tone)", "mean_r_spicy_v2"),
              ("parallels", 1.0, "Parallels score\n(1 = no parallel 5ths/octaves on the beat)", "mean_parallels")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, (k, scale, title, bcol) in zip(axes, panels):
        dk = d[d["metric"] == k].set_index("method").reindex(methods)
        for x, m in enumerate(methods):
            y, lo, hi = (scale * float(dk.loc[m, c]) for c in ("mean", "lo", "hi"))
            ax.bar(x, y, color=COLORS.get(m), alpha=0.85)
            ax.errorbar([x], [y], yerr=[[y - lo], [hi - y]], fmt="none", ecolor="black", capsize=3)
            ax.text(x, hi + 0.02 * scale * (0.6 if scale > 1 else 1.0), f"{y:.2f}", ha="center", fontsize=8)
        if bach is not None:
            ax.axhline(scale * float(bach[bcol]), ls="--", color="grey", lw=1, label="real Bach (Bach melodies)")
            ax.legend(fontsize=8, loc="lower right")
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels(methods)
        ax.set_title(title, fontsize=10)
        ax.set_ylim(0, scale * (1.0 if scale == 1 else 0.6))
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle(f"{SPLIT_TITLES.get(split, split)}: the custom reward adds resolved dissonance at a cost in parallels "
                 "(mean, 95% CI)", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, f"style_tradeoff_{split}.png"), dpi=150)
    plt.close(fig)


SNAPSHOT_START = {"B2": "B1", "C2": "B1", "C2_v1": "B1", "C3": "warmup_v2_check"}  # step-0 checkpoint


def plot_snapshots(snaps, table=None):
    """Test-set metrics over GRPO training (PLAN 6: reward up + held-out down = reward hacking).
    Step 0 is the starting checkpoint (B1 for B2/C2, warmup_v2 for C3); B2's step 200 is the B2 row."""
    if snaps.empty:
        return
    snaps = snaps[snaps["split"] == "test"].copy()
    snaps["run"] = snaps["method"].str.split("@").str[0]
    snaps["step"] = snaps["method"].str.split("@").str[1].astype(int)
    full = table if table is not None else pd.DataFrame(columns=["method", "split"])
    test = full[full["split"] == "test"]
    extra = []
    for run in snaps["run"].unique():
        start = test[test["method"] == SNAPSHOT_START.get(run, "")]
        if len(start):
            extra.append(start.assign(run=run, step=0))
        if run == "B2" and (test["method"] == "B2").any() and not (snaps[snaps["run"] == "B2"]["step"] == 200).any():
            extra.append(test[test["method"] == "B2"].assign(run="B2", step=200))
    if extra:
        snaps = pd.concat([snaps] + extra, ignore_index=True)
    bach = full[full["method"] == "BACH_ref"]
    metrics = [("mean_rules_reward", "rules reward", (0.8, 1.0)), ("mean_custom_v2", "custom v2 reward", None),
               ("format_valid_rate", "format-valid rate", (0.6, 1.0)),
               ("valid_final_chord_sanity", "final chord ok (held-out)", (0, 0.5)),
               ("valid_mean_leap_size", "leap size A/T/B (held-out)", None),
               ("bach_bigram_jsd", "JSD from Bach (held-out; lower = more Bach-like)", (0, 1.0))]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, (col, label, ylim) in zip(axes.flat, metrics):
        for run, d in snaps.sort_values("step").groupby("run", sort=False):
            x, y = d["step"].to_numpy(), d[col].astype(float).to_numpy()
            ax.plot(x, y, "o", label=run, color=COLORS.get(run))
            for k in range(len(x) - 1):  # dashed where there are no snapshots in between (B2 0 -> 200)
                ax.plot(x[k:k + 2], y[k:k + 2], "--" if x[k + 1] - x[k] > 50 else "-", color=COLORS.get(run))
        if len(bach) and col in ("valid_mean_leap_size", "bach_bigram_jsd"):
            ax.axhline(float(bach.iloc[0][col]), ls="--", color="grey", lw=1, label="real Bach")
        ax.set(xlabel="GRPO step (0 = starting checkpoint)", title=label)
        if ylim:
            ax.set_ylim(*ylim)
        ax.grid(alpha=0.3)
    axes.flat[4].legend(fontsize=8)
    fig.suptitle("Test-set metrics over GRPO training (3 samples x 102 melodies per point)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "snapshots_test.png"), dpi=150)
    plt.close(fig)


def _grouped_bars(rows, metrics, title, path, ylim=(0, 1.05)):
    fig, ax = plt.subplots(figsize=(max(8, 1.5 * len(rows)), 4.5))
    width = 0.8 / len(metrics)
    x = range(len(rows))
    for i, (col, label) in enumerate(metrics):
        ax.bar([xi + i * width for xi in x], rows[col].astype(float), width, label=label)
    ax.set_xticks([xi + 0.4 - width / 2 for xi in x])
    ax.set_xticklabels(rows["method"], rotation=20)
    ax.set(ylim=ylim, ylabel="score / rate", title=title)
    ax.legend(fontsize=8, ncol=len(metrics), loc="upper center", bbox_to_anchor=(0.5, -0.18))
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_results(table):
    """Per split: one chart of rule/validity metrics, one of style + held-out metrics."""
    for split, rows in table[~table["method"].isin(DIAGNOSTIC_ROWS)].groupby("split", sort=False):
        title = SPLIT_TITLES.get(split, split) + " - T=0.7"
        _grouped_bars(rows, [("mean_rules_reward", "rules reward"), ("format_valid_rate", "format-valid"),
                             ("mean_melody", "melody kept"), ("mean_parallels", "no parallels"),
                             ("valid_final_chord_sanity", "final chord ok (held-out)")],
                      title, os.path.join(FIG_DIR, f"results_{split}_rules.png"))
        if "mean_r_spicy_v2" in rows.columns:
            _grouped_bars(rows, [("mean_sync_frac", "syncopated off-beats"), ("mean_r_spicy_v2", "r_spicy (v2)"),
                                 ("mean_r_repeat", "r_repeat (penalty)"),
                                 ("valid_rhythmic_independence", "rhythmic independence (held-out)"),
                                 ("bach_bigram_jsd", "JSD from Bach (held-out, lower = more Bach-like)"),
                                 ("bigram_diversity", "chord-bigram diversity (held-out)")],
                          title, os.path.join(FIG_DIR, f"results_{split}_style.png"))


def grpo_summary(grpo):
    """First vs. last 25 steps of each run (training-sample averages)."""
    rows = []
    for name, df in grpo.items():
        first, last = df.head(25), df.tail(25)
        row = {"run": name, "steps": int(df["step"].max())}
        for col in ["mean_reward", "format_valid_rate", "melody", "parallels", "kl"]:
            row[f"{col}_first25"] = round(first[col].mean(), 4)
            row[f"{col}_last25"] = round(last[col].mean(), 4)
        row["sec_per_step"] = round(df["sec_per_step"].mean(), 2)
        rows.append(row)
    return pd.DataFrame(rows)


def to_markdown(df):
    """Plain markdown table (avoids pandas' optional 'tabulate' dependency)."""
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join("" if (isinstance(v, float) and v != v) else str(v) for v in r.values) + " |")
    return "\n".join(lines)


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    sft, grpo = find_runs()
    plot_sft(sft)
    for name, df in grpo.items():
        plot_grpo_run(name, df)
    if grpo:
        plot_grpo_compare(grpo)
    table, snaps = results_table()
    summary = grpo_summary(grpo)
    ci = contrasts = pd.DataFrame()
    if not table.empty:
        table.to_csv(os.path.join(REPORT_DIR, "results_table.csv"), index=False)
        plot_results(table)
        raw = pd.read_csv(os.path.join(OUTPUTS_DIR, "results.csv")).drop_duplicates(["method", "split"], keep="last")
        samples = load_sample_values(raw[~raw["method"].str.contains("@")])
        if samples:
            ci, contrasts = ci_table(samples), contrast_table(samples)
            ci.to_csv(os.path.join(REPORT_DIR, "ci_table.csv"), index=False)
            contrasts.to_csv(os.path.join(REPORT_DIR, "paired_contrasts.csv"), index=False)
            plot_ci(ci, table)
            plot_style_tradeoff(ci, table)
    if not snaps.empty:
        snaps.to_csv(os.path.join(REPORT_DIR, "results_snapshots.csv"), index=False)
        plot_snapshots(snaps, table)
    if "c2_custom_v2_400" in grpo and not table.empty:
        b1 = table[(table["method"] == "B1") & (table["split"] == "test")]["mean_custom_v2"]
        plot_c2_paper(grpo["c2_custom_v2_400"], snaps, float(b1.iloc[0]) if len(b1) else float("nan"))
    if not summary.empty:
        summary.to_csv(os.path.join(REPORT_DIR, "grpo_summary.csv"), index=False)

    with open(os.path.join(REPORT_DIR, "summary.md"), "w") as f:
        f.write("# DeepKat results summary (auto-generated by src/report.py)\n\n")
        f.write("## Evaluation (outputs/results.csv, latest row per method and split)\n\n")
        f.write("Reward-side: rules/custom reward and components (mean over all outputs). Held-out (never in "
                "any reward, mean over the n_valid valid outputs): voice crossing, spacing, leap size (A/T/B), "
                "final chord, onset density, rhythmic independence; chord-bigram JSD from Bach and diversity "
                "on 30 valid outputs (blank = fewer than 30 valid). BACH_ref = real Bach (reference).\n\n")
        if table.empty:
            f.write("(no results yet)")
        for split, rows in table.groupby("split", sort=False):
            f.write(f"### {SPLIT_TITLES.get(split, split)}\n\n{to_markdown(rows.round(4))}\n\n")
        if not contrasts.empty:
            key = contrasts[contrasts["metric"].isin(["rules_reward", "format_valid", "custom_v2", "sync_frac",
                                                       "final_chord_sanity", "mean_leap_size"])]
            f.write("## Paired comparisons on test melodies (A - B, 95% bootstrap CI over melodies)\n\n"
                    "Full table with every metric: paired_contrasts.csv. CIs per method: ci_table.csv.\n\n")
            f.write(to_markdown(key) + "\n\n")
        if not snaps.empty:
            f.write("## GRPO snapshots (test)\n\n" + to_markdown(
                snaps[[c for c in TABLE_COLS if c in snaps.columns]].round(4)) + "\n\n")
        f.write("\n\n## GRPO training runs (first vs. last 25 steps, training samples at T=1.0)\n\n")
        f.write(to_markdown(summary) if not summary.empty else "(no GRPO runs yet)")
        f.write("\n\n## Figures\n\n")
        for p in sorted(glob.glob(os.path.join(FIG_DIR, "*.png"))):
            f.write(f"- figures/{os.path.basename(p)}\n")
    print(f"Report written to {REPORT_DIR}")
    print(open(os.path.join(REPORT_DIR, "summary.md")).read())


if __name__ == "__main__":
    main()
