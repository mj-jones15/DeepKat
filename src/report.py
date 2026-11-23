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


def plot_grpo_compare(grpo):
    """Overlay all GRPO runs: reward vs. format-valid vs. melody shows reward hacking at a glance."""
    metrics = [("mean_reward", "reward"), ("format_valid_rate", "format-valid rate"),
               ("melody", "melody score"), ("parallels", "parallels score")]
    fig, axes = plt.subplots(1, len(metrics), figsize=(18, 4))
    for ax, (col, label) in zip(axes, metrics):
        for name, df in grpo.items():
            ax.plot(df["step"], smooth(df[col]), label=name)
        ax.set(xlabel="step", title=label, ylim=(-0.02, 1.02))
    axes[0].legend(fontsize=8)
    fig.suptitle(f"All GRPO runs ({SMOOTH}-step rolling mean, training samples)")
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


def plot_ci(ci, split="test"):
    """Mean with 95% CI per method for the key metrics (error bars = bootstrap over melodies)."""
    d = ci[ci["split"] == split]
    if d.empty:
        return
    metrics = ["rules_reward", "format_valid", "custom_v2", "sync_frac", "final_chord_sanity", "mean_leap_size"]
    rank = {m: i for i, m in enumerate(METHOD_ORDER)}
    methods = sorted(d["method"].unique(), key=lambda m: rank.get(m, len(rank)))
    fig, axes = plt.subplots(1, len(metrics), figsize=(3.2 * len(metrics), 4), sharey=False)
    for ax, k in zip(axes, metrics):
        dk = d[d["metric"] == k].set_index("method").reindex(methods)
        y = dk["mean"].to_numpy(dtype=float)
        err = np.vstack([y - dk["lo"].to_numpy(dtype=float), dk["hi"].to_numpy(dtype=float) - y])
        ax.errorbar(range(len(methods)), y, yerr=err, fmt="o", capsize=3)
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels(methods, rotation=60, fontsize=8)
        ax.set_title(k + (" (held-out)" if k in ("final_chord_sanity", "mean_leap_size") else ""), fontsize=9)
    fig.suptitle(f"{SPLIT_TITLES.get(split, split)}: mean and 95% bootstrap CI over melodies")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, f"ci_{split}.png"), dpi=150)
    plt.close(fig)


def plot_snapshots(snaps):
    """Held-out metrics over GRPO training (PLAN 6: reward up + held-out down = reward hacking)."""
    if snaps.empty:
        return
    snaps = snaps[snaps["split"] == "test"].copy()
    snaps["run"] = snaps["method"].str.split("@").str[0]
    snaps["step"] = snaps["method"].str.split("@").str[1].astype(int)
    metrics = [("mean_rules_reward", "rules reward"), ("mean_custom_v2", "custom v2 reward"),
               ("format_valid_rate", "format-valid"), ("valid_final_chord_sanity", "final chord (held-out)"),
               ("valid_mean_leap_size", "leap size A/T/B (held-out)"), ("bach_bigram_jsd", "JSD from Bach (held-out)")]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    for ax, (col, label) in zip(axes.flat, metrics):
        for run, d in snaps.sort_values("step").groupby("run"):
            ax.plot(d["step"], d[col].astype(float), "o-", label=run)
        ax.set(xlabel="GRPO step", title=label)
    axes.flat[0].legend(fontsize=8)
    fig.suptitle("Test-set metrics of GRPO snapshots over training")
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
    for split, rows in table.groupby("split", sort=False):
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
            plot_ci(ci)
    if not snaps.empty:
        snaps.to_csv(os.path.join(REPORT_DIR, "results_snapshots.csv"), index=False)
        plot_snapshots(snaps)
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
