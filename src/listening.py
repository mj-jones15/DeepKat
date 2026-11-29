"""Future work: analyze a blind listening study.  python src/listening.py [--ratings outputs/listening/ratings.csv]
(No ratings were collected in this project; this is ready-to-use tooling for a follow-up study.)

Joins the filled-in ratings.csv with key.json (file -> method) and writes outputs/listening/analysis/:
  ratings_by_method.csv   mean rating per method and scale, 95% bootstrap CI over listeners
  favorites.csv           share of melody groups where each method was the listener's favorite
  pairwise.csv            for each pair of methods: share of (listener, melody) where A was rated above B
  ratings.png             means with CIs
Listeners are the resampling unit: each listener rates every clip, so their ratings are correlated.
"""
import argparse
import itertools
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import OUTPUTS_DIR
from src.export import RATING_COLS
from src.stats import bootstrap_ci


def load(ratings_path: str, key_path: str) -> pd.DataFrame:
    df = pd.read_csv(ratings_path)
    key = json.load(open(key_path))["files"]
    df["method"] = df["file"].map(lambda f: key[f]["method"])
    df["melody"] = df["file"].map(lambda f: key[f]["melody"])
    rated = df[RATING_COLS].notna().any(axis=1)  # rows of listeners who did not take part stay blank
    return df[rated].copy()


def analyze(df: pd.DataFrame, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for method, d in df.groupby("method"):
        for col in RATING_COLS + ["overall"]:
            vals = d[RATING_COLS].mean(axis=1) if col == "overall" else d[col]
            per_listener = vals.groupby(d["listener"]).mean().to_numpy(dtype=float)
            rows.append({"method": method, "scale": col, **bootstrap_ci(per_listener)})
    by_method = pd.DataFrame(rows).round(3)
    by_method.to_csv(os.path.join(out_dir, "ratings_by_method.csv"), index=False)

    fav = df[df["favorite"] == 1].groupby("method").size() / df.groupby(["listener", "melody"]).ngroups
    fav = fav.reindex(sorted(df["method"].unique())).fillna(0).round(3).rename("favorite_share")
    fav.to_csv(os.path.join(out_dir, "favorites.csv"))

    overall = df.assign(overall=df[RATING_COLS].mean(axis=1)).pivot_table(
        index=["listener", "melody"], columns="method", values="overall")
    pair_rows = []
    for a, b in itertools.combinations(sorted(df["method"].unique()), 2):
        both = overall[[a, b]].dropna()
        if len(both):
            pair_rows.append({"A": a, "B": b, "A_higher": round((both[a] > both[b]).mean(), 3),
                              "tie": round((both[a] == both[b]).mean(), 3),
                              "B_higher": round((both[a] < both[b]).mean(), 3), "n": len(both)})
    pd.DataFrame(pair_rows).to_csv(os.path.join(out_dir, "pairwise.csv"), index=False)

    fig, axes = plt.subplots(1, len(RATING_COLS) + 1, figsize=(4 * (len(RATING_COLS) + 1), 4), sharey=True)
    for ax, col in zip(axes, RATING_COLS + ["overall"]):
        d = by_method[by_method["scale"] == col]
        y = d["mean"].to_numpy(dtype=float)
        ax.errorbar(range(len(d)), y, yerr=[y - d["lo"], d["hi"] - y], fmt="o", capsize=3)
        ax.set_xticks(range(len(d)))
        ax.set_xticklabels(d["method"], rotation=30)
        ax.set(title=col, ylim=(1, 5))
    fig.suptitle(f"Blind listening test: mean rating, 95% CI over {df['listener'].nunique()} listeners")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "ratings.png"), dpi=150)
    plt.close(fig)
    print(by_method[by_method["scale"] == "overall"].to_string(index=False))
    print(fav.to_string())
    return by_method


def main():
    parser = argparse.ArgumentParser()
    listening = os.path.join(OUTPUTS_DIR, "listening")
    parser.add_argument("--ratings", default=os.path.join(listening, "ratings.csv"))
    parser.add_argument("--key", default=os.path.join(listening, "key.json"))
    parser.add_argument("--out_dir", default=os.path.join(listening, "analysis"))
    args = parser.parse_args()
    analyze(load(args.ratings, args.key), args.out_dir)


if __name__ == "__main__":
    main()
