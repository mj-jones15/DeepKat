"""Reward-term signal check before GRPO: does each term vary within a group of samples?

GRPO's advantage is the reward standardized *within* each group of G samples of one prompt, so a term
that is (nearly) constant within groups gives no learning signal, however large its weight.
  python src/reward_diagnostics.py --checkpoint outputs/checkpoints/sft_bach --label sft_bach
Samples the first N GRPO prompts (same order as grpo.py) with G samples each at the GRPO temperature,
scores every reward term (v1 and v2), and writes
  outputs/diagnostics/<label>_terms.csv    per term: mean, std, mean within-group std, % zero-variance groups
  outputs/diagnostics/<label>_samples.jsonl  every sample's terms (for the write-up / re-analysis)
"""
import argparse
import csv
import json
import os

import numpy as np
import torch
from peft import PeftModel

from src.config import OUTPUTS_DIR, PROCESSED_DIR, SEED, get_device, default_dtype_name
from src.grpo import decode_completions, prompt_schedule, sample_group
from src.rewards import custom_reward

TERMS = ["reward", "format", "range", "parallels", "melody", "is_valid", "gate",
         "r_rhythm", "sync_frac", "r_sync", "r_spicy", "r_spicy_v2", "r_repeat", "custom_v1", "custom_v2"]


def term_table(groups: list) -> list:
    """groups: list of lists of per-sample term dicts. One summary row per term."""
    rows = []
    for t in TERMS:
        vals = [[float(s[t]) for s in g] for g in groups]
        within = [np.std(v) for v in vals]
        flat = np.concatenate(vals)
        rows.append({"term": t, "mean": round(float(flat.mean()), 4), "std": round(float(flat.std()), 4),
                     "mean_within_group_std": round(float(np.mean(within)), 4),
                     "pct_groups_zero_variance": round(100 * float(np.mean([w < 1e-9 for w in within])), 1)})
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--n_prompts", type=int, default=32)
    parser.add_argument("--group_size", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=1.0)  # = GRPO sampling temperature
    parser.add_argument("--prompts_per_batch", type=int, default=8)
    parser.add_argument("--dtype", type=str, default=default_dtype_name())
    args = parser.parse_args()

    torch.manual_seed(SEED)
    device = get_device()
    from src.sft import prepare_tokenizer_and_model
    tokenizer, model = prepare_tokenizer_and_model(device=device, dtype=getattr(torch, args.dtype))
    model = PeftModel.from_pretrained(model, args.checkpoint).to(device).eval()

    with open(os.path.join(PROCESSED_DIR, "melodies.jsonl")) as f:
        items = [m for m in map(json.loads, f) if m.get("split") == "rl_train"]
    items = [items[i] for i in prompt_schedule(len(items), 0, args.n_prompts)]  # GRPO's first prompts

    groups, raw = [], []
    for k in range(0, len(items), args.prompts_per_batch):
        batch = items[k:k + args.prompts_per_batch]
        with torch.no_grad():
            seqs, prompt_len = sample_group(model, tokenizer, [it["prompt"].strip() + "\n" for it in batch],
                                            args.group_size, args.temperature, device)
        texts, _, _ = decode_completions(tokenizer, seqs, prompt_len)
        for j, it in enumerate(batch):
            g = []
            for t in texts[j * args.group_size:(j + 1) * args.group_size]:
                r = custom_reward(it["tokens"], t)
                s = {term: float(r[term]) for term in TERMS}
                g.append(s)
                raw.append({"id": it["id"], **s, "completion": t})
            groups.append(g)
        print(f"  scored {len(groups)}/{len(items)} prompts", flush=True)

    out_dir = os.path.join(OUTPUTS_DIR, "diagnostics")
    os.makedirs(out_dir, exist_ok=True)
    rows = term_table(groups)
    with open(os.path.join(out_dir, f"{args.label}_terms.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(out_dir, f"{args.label}_samples.jsonl"), "w") as f:
        for r in raw:
            f.write(json.dumps(r) + "\n")

    print(f"\n=== REWARD SIGNAL: {args.label} ({len(groups)} prompts x G={args.group_size}, T={args.temperature}) ===")
    print(f"{'term':12s} {'mean':>7s} {'std':>7s} {'within-grp std':>15s} {'% groups zero-var':>18s}")
    for r in rows:
        print(f"{r['term']:12s} {r['mean']:7.3f} {r['std']:7.3f} {r['mean_within_group_std']:15.3f} "
              f"{r['pct_groups_zero_variance']:18.1f}")
    sync = np.array([s["sync_frac"] for s in raw])
    print("sync_frac percentiles p10/p25/p50/p75/p90/max:",
          np.round(np.percentile(sync, [10, 25, 50, 75, 90, 100]), 3).tolist())
    print(f"Written to {out_dir}/{args.label}_terms.csv and _samples.jsonl")


if __name__ == "__main__":
    main()
