"""Build report figures and summary tables from the run logs.  python src/report.py

Reads   outputs/results.csv, outputs/<run>/log.csv (SFT, warmup and GRPO runs)
Writes  outputs/report/figures/*.png, outputs/report/results_table.csv,
        outputs/report/grpo_summary.csv, outputs/report/summary.md
Safe to re-run any time: it only reads logs and overwrites outputs/report/.
"""
import glob
import os

import matplotlib
matplotlib.use("Agg")  # no display on the cluster
import matplotlib.pyplot as plt
import pandas as pd

from src.config import OUTPUTS_DIR

REPORT_DIR = os.path.join(OUTPUTS_DIR, "report")
FIG_DIR = os.path.join(REPORT_DIR, "figures")
SMOOTH = 10  # rolling-mean window (steps) for noisy GRPO curves; 4 prompts/step is noisy
COMPONENTS = ["format", "range", "parallels", "melody", "r_rhythm", "r_spicy", "r_repeat"]
TABLE_COLS = ["method", "split", "count", "mean_rules_reward", "format_valid_rate", "eos_rate", "mean_format",
              "mean_range", "mean_parallels", "mean_melody", "mean_voice_crossing_rate",
              "mean_spacing_violations_rate", "mean_leap_size", "final_chord_sanity_rate"]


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
    path = os.path.join(OUTPUTS_DIR, "results.csv")
    if not os.path.exists(path):
        return pd.DataFrame()
    df = pd.read_csv(path)
    # One row per (method, split): keep the most recent evaluation.
    df = df.drop_duplicates(subset=["method", "split"], keep="last")
    return df[[c for c in TABLE_COLS if c in df.columns]]


def plot_results(table):
    test = table[table["split"] == "test"]
    if test.empty:
        return
    metrics = [("mean_rules_reward", "rules reward"), ("format_valid_rate", "format-valid"),
               ("mean_melody", "melody kept"), ("mean_parallels", "no parallels"),
               ("final_chord_sanity_rate", "final chord ok")]
    fig, ax = plt.subplots(figsize=(max(8, 1.6 * len(test)), 4.5))
    width = 0.8 / len(metrics)
    x = range(len(test))
    for i, (col, label) in enumerate(metrics):
        ax.bar([xi + i * width for xi in x], test[col], width, label=label)
    ax.set_xticks([xi + 0.4 - width / 2 for xi in x])
    ax.set_xticklabels(test["method"], rotation=20)
    ax.set(ylim=(0, 1.05), ylabel="score / rate", title="Held-out test melodies (T=0.7, 1 sample each)")
    ax.legend(fontsize=8, ncol=len(metrics), loc="upper center", bbox_to_anchor=(0.5, -0.18))
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "results_test.png"), dpi=150)
    plt.close(fig)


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
        lines.append("| " + " | ".join(str(v) for v in r.values) + " |")
    return "\n".join(lines)


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    sft, grpo = find_runs()
    plot_sft(sft)
    for name, df in grpo.items():
        plot_grpo_run(name, df)
    if grpo:
        plot_grpo_compare(grpo)
    table = results_table()
    summary = grpo_summary(grpo)
    if not table.empty:
        table.to_csv(os.path.join(REPORT_DIR, "results_table.csv"), index=False)
        plot_results(table)
    if not summary.empty:
        summary.to_csv(os.path.join(REPORT_DIR, "grpo_summary.csv"), index=False)

    with open(os.path.join(REPORT_DIR, "summary.md"), "w") as f:
        f.write("# DeepKat results summary (auto-generated by src/report.py)\n\n")
        f.write("## Held-out evaluation (outputs/results.csv, latest row per method/split)\n\n")
        f.write(to_markdown(table.round(4)) if not table.empty else "(no results yet)")
        f.write("\n\n## GRPO training runs (first vs. last 25 steps, training samples at T=1.0)\n\n")
        f.write(to_markdown(summary) if not summary.empty else "(no GRPO runs yet)")
        f.write("\n\n## Figures\n\n")
        for p in sorted(glob.glob(os.path.join(FIG_DIR, "*.png"))):
            f.write(f"- figures/{os.path.basename(p)}\n")
    print(f"Report written to {REPORT_DIR}")
    print(open(os.path.join(REPORT_DIR, "summary.md")).read())


if __name__ == "__main__":
    main()
