"""Evaluate a checkpoint (or the base model, or the Bach ground truth) on held-out melodies.
Appends one row to outputs/results.csv and writes every sample to outputs/eval_samples/."""
import argparse
import csv
import json
import os
import time
from collections import Counter
from typing import List, Dict, Optional

import numpy as np
import torch
from peft import PeftModel

from src.config import (get_device, PROCESSED_DIR, OUTPUTS_DIR, MAX_COMPLETION_TOKENS, TOTAL_STEPS, SEED,
                        default_dtype_name)
from src.metrics import compute_held_out_metrics, chord_bigrams, jensen_shannon
from src.rewards import custom_reward
from src.tokenizer import parse_completion

def build_two_shot_prefix(bach_examples: List[Dict]) -> str:
    """Build a 2-shot prefix using two clean Bach examples."""
    prefix_parts = []
    for ex in bach_examples[:2]:
        prefix_parts.append(ex["prompt"].strip() + "\n" + ex["completion"].strip() + "\n\n")
    return "".join(prefix_parts)

_BACH_BIGRAMS = None


def bach_bigram_counts() -> Counter:
    """Reference chord-bigram distribution: Bach train windows (shift 0; bigrams are key-invariant)."""
    global _BACH_BIGRAMS
    if _BACH_BIGRAMS is None:
        _BACH_BIGRAMS = Counter()
        with open(os.path.join(PROCESSED_DIR, "bach_windows.jsonl")) as f:
            for r in map(json.loads, f):
                if r["split"] == "train" and r.get("shift", 0) == 0:
                    _BACH_BIGRAMS.update(chord_bigrams(parse_completion(r["completion"])["step_lines"]))
    return _BACH_BIGRAMS


def generate_completions(model, tokenizer, prompts: List[str], temperature: float, max_new_tokens: int,
                         do_sample: bool, device, batch_size: int) -> List[Dict]:
    """Batched sampling (left padding). Returns text truncated at EOS, whether EOS was produced,
    and the number of generated tokens before EOS."""
    tokenizer.padding_side = "left"  # decoder-only generation needs prompts aligned on the right
    out = []
    for k in range(0, len(prompts), batch_size):
        batch = tokenizer(prompts[k:k + batch_size], return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            seqs = model.generate(**batch, max_new_tokens=max_new_tokens, do_sample=do_sample,
                                  temperature=temperature if do_sample else 1.0, top_k=0, top_p=1.0,
                                  eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id)
        for row in seqs[:, batch["input_ids"].shape[1]:].tolist():
            stopped = tokenizer.eos_token_id in row  # pad == eos, so the first one is the real stop
            if stopped:
                row = row[:row.index(tokenizer.eos_token_id)]
            out.append({"text": tokenizer.decode(row, skip_special_tokens=True).strip(),
                        "stopped": stopped, "n_tokens": len(row)})
        print(f"  generated {len(out)}/{len(prompts)}", flush=True)
    return out


HELD_OUT = ["voice_crossing_rate", "spacing_violations_rate", "mean_leap_size", "final_chord_sanity",
            "onset_density", "rhythmic_independence"]
EQUAL_N = 30      # Bach-likeness and diversity are computed on this many valid outputs (sample-size fair)
EQUAL_N_DRAWS = 20


def sample_values(melody_tokens: List[str], text: str, stopped: bool, n_tokens: int) -> Dict:
    """Every per-output number in the results table. Held-out metrics are NaN for invalid outputs, so
    they describe the quality of valid harmonizations; validity is reported separately."""
    r = custom_reward(melody_tokens, text)  # every rules component + every style term (v1 and v2)
    valid = bool(r["is_valid"])
    m = compute_held_out_metrics(text)
    vals = {"rules_reward": r["reward"], "format": r["format"], "range": r["range"],
            "parallels": r["parallels"], "melody": r["melody"], "exact_melody": float(r["melody"] == 1.0),
            "format_valid": float(valid), "eos": float(stopped), "completion_tokens": n_tokens,
            "custom_v1": r["custom_v1"], "custom_v2": r["custom_v2"]}
    vals.update({k: r[k] for k in ("r_rhythm", "sync_frac", "r_sync", "r_spicy", "r_spicy_v2", "r_repeat")})
    vals.update({k: (m[k] if valid else float("nan")) for k in HELD_OUT})
    return vals


def nanmean(xs) -> float:
    xs = [x for x in xs if x == x]  # drop NaN
    return float(np.mean(xs)) if xs else float("nan")


def equal_n_corpus_stats(valid_texts: List[str], n: int = EQUAL_N, draws: int = EQUAL_N_DRAWS) -> Dict:
    """Bach-likeness (JSD of chord bigrams vs Bach train) and diversity (distinct / total bigrams),
    averaged over `draws` random subsets of exactly n valid outputs. Both depend on sample size, so a
    fixed n keeps methods with few valid outputs comparable. NaN if fewer than n valid outputs."""
    if len(valid_texts) < n:
        return {"bach_bigram_jsd": float("nan"), "bigram_diversity": float("nan")}
    counts = [chord_bigrams(parse_completion(t)["step_lines"][:TOTAL_STEPS]) for t in valid_texts]
    rng = np.random.default_rng(SEED)
    jsd, div = [], []
    for _ in range(draws):
        c = Counter()
        for k in rng.choice(len(counts), size=n, replace=False):
            c.update(counts[k])
        jsd.append(jensen_shannon(c, bach_bigram_counts()))
        div.append(len(c) / max(1, sum(c.values())))
    return {"bach_bigram_jsd": float(np.mean(jsd)), "bigram_diversity": float(np.mean(div))}


def score_completions(melodies: List[Dict], completions: List[Dict], n_samples: int = 1) -> Dict:
    """completions[k * len(melodies) + i] is sample k of melody i. Returns table means and per-output records."""
    records = []
    for idx, c in enumerate(completions):
        item = melodies[idx % len(melodies)]
        records.append({"id": item["id"], "sample": idx // len(melodies), "completion": c["text"],
                        "values": sample_values(item["tokens"], c["text"], c["stopped"], c["n_tokens"])})
    col = lambda k: [r["values"][k] for r in records]
    summary = {"count": len(melodies), "n_samples": n_samples, "n_outputs": len(records),
               "n_valid": int(sum(col("format_valid")))}
    for k in records[0]["values"]:
        name = {"format_valid": "format_valid_rate", "eos": "eos_rate", "exact_melody": "exact_melody_rate"}.get(k)
        summary[name or (f"valid_{k}" if k in HELD_OUT else f"mean_{k}")] = nanmean(col(k))
    summary.update(equal_n_corpus_stats([r["completion"] for r in records if r["values"]["format_valid"]]))
    summary["results"] = records
    return summary


def evaluate_model_on_melodies(model, tokenizer, melodies: List[Dict], two_shot_prefix: str = "",
                               temperature: float = 0.7, max_new_tokens: int = MAX_COMPLETION_TOKENS,
                               do_sample: bool = True, device: Optional[torch.device] = None,
                               batch_size: int = 16, n_samples: int = 1) -> Dict:
    """Generate n_samples completions per melody and score them (rewards + held-out metrics)."""
    device = device or get_device()
    model.eval()
    print(f"Evaluating {len(melodies)} melodies x {n_samples} samples on {device} (batch {batch_size})...")
    t0 = time.time()
    prompts = [two_shot_prefix + item["prompt"].strip() + "\n" for item in melodies] * n_samples
    completions = generate_completions(model, tokenizer, prompts, temperature, max_new_tokens,
                                       do_sample, device, batch_size)
    summary = score_completions(melodies, completions, n_samples)
    summary["seconds_per_melody"] = (time.time() - t0) / max(1, len(melodies))
    return summary


def bach_reference_melodies() -> List[Dict]:
    """Bach val windows (shift 0) with their real harmonizations, for the ground-truth reference row."""
    with open(os.path.join(PROCESSED_DIR, "bach_windows.jsonl")) as f:
        rows = [r for r in map(json.loads, f) if r["split"] == "val" and r.get("shift", 0) == 0]
    return [{"id": r["id"], "prompt": r["prompt"], "tokens": r["s_tokens"], "completion": r["completion"]}
            for r in rows]


RESULT_FIELDS = ["method", "checkpoint", "train_steps", "split", "seed", "temperature", "two_shot",
                 "count", "n_samples", "n_outputs",
                 # reward-side (rules and custom terms; mean over all outputs)
                 "mean_rules_reward", "mean_format", "mean_range", "mean_parallels", "mean_melody",
                 "exact_melody_rate", "format_valid_rate", "eos_rate", "mean_completion_tokens",
                 "mean_custom_v1", "mean_custom_v2", "mean_r_rhythm", "mean_sync_frac", "mean_r_sync",
                 "mean_r_spicy", "mean_r_spicy_v2", "mean_r_repeat",
                 # held-out, never in any reward (mean over VALID outputs only; n_valid of them)
                 "n_valid", "valid_voice_crossing_rate", "valid_spacing_violations_rate", "valid_mean_leap_size",
                 "valid_final_chord_sanity", "valid_onset_density", "valid_rhythmic_independence",
                 f"bach_bigram_jsd", "bigram_diversity",
                 "seconds_per_melody"]


def append_result_row(path: str, row: Dict):
    """Append one row; if the file has an older header, move it aside instead of corrupting it."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.exists(path):
        with open(path) as f:
            header = f.readline().strip().split(",")
        if header != RESULT_FIELDS:
            base, n = path[:-4], 1
            while os.path.exists(f"{base}_old{n}.csv"):
                n += 1
            os.rename(path, f"{base}_old{n}.csv")
            print(f"{path} had an older header: moved to {base}_old{n}.csv")
    new_file = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, RESULT_FIELDS)
        if new_file:
            w.writeheader()
        w.writerow(row)


def load_melodies(split: str) -> List[Dict]:
    if split == "bach_val":
        return bach_reference_melodies()
    path = os.path.join(PROCESSED_DIR, "essen_melodies.jsonl" if split == "essen" else "melodies.jsonl")
    with open(path) as f:
        melodies = [json.loads(line) for line in f]
    return melodies if split == "essen" else [m for m in melodies if m.get("split") == split]


def train_steps(checkpoint: Optional[str]):
    """Optimizer steps behind a checkpoint (from its trainer_state.pt), for the results table."""
    if not checkpoint:
        return ""
    name = os.path.basename(checkpoint.rstrip("/"))
    if name.startswith("step_"):  # GRPO snapshot: checkpoints/<run>/snapshots/step_N
        return int(name[5:])
    path = os.path.join(checkpoint, "trainer_state.pt")
    return torch.load(path, map_location="cpu", weights_only=False)["step"] if os.path.isfile(path) else ""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default=None, help="Adapter checkpoint (omit for base model B0)")
    parser.add_argument("--method", type=str, default=None, help="Row label in results.csv (e.g. B0, B1, B2)")
    parser.add_argument("--split", type=str, default="test", choices=["test", "rl_train", "essen", "bach_val"])
    parser.add_argument("--reference", action="store_true",
                        help="Score the real Bach harmonizations of --split bach_val (no model): metric ceiling")
    parser.add_argument("--two_shot", action="store_true", help="Prefix two Bach train examples (PLAN B0)")
    parser.add_argument("--dtype", type=str, default=default_dtype_name(), choices=["float32", "float16", "bfloat16"])
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--n_samples", type=int, default=3, help="Samples per melody (for error bars)")
    parser.add_argument("--limit", type=int, default=None, help="Debug only: evaluate the first N melodies")
    parser.add_argument("--out_csv", type=str, default=f"{OUTPUTS_DIR}/results.csv")
    args = parser.parse_args()
    if args.reference and args.split != "bach_val":
        parser.error("--reference needs --split bach_val (only Bach has ground-truth harmonizations)")

    melodies = load_melodies(args.split)[:args.limit]
    torch.manual_seed(SEED)
    if args.reference:
        t0 = time.time()
        summary = score_completions(melodies, [{"text": m["completion"], "stopped": True,
                                                "n_tokens": 0} for m in melodies])
        summary["seconds_per_melody"] = (time.time() - t0) / max(1, len(melodies))
        summary["mean_completion_tokens"] = ""  # no generation for the ground truth
        method = args.method or "BACH_ref"
    else:
        device = get_device()
        dtype = getattr(torch, args.dtype)
        print(f"Eval on {device}, dtype {dtype}, seed {SEED}")
        from src.sft import prepare_tokenizer_and_model
        tokenizer, model = prepare_tokenizer_and_model(device=device, dtype=dtype)
        if args.checkpoint:
            print(f"Loading adapter checkpoint from {args.checkpoint}...")
            model = PeftModel.from_pretrained(model, args.checkpoint).to(device)
        prefix = ""
        if args.two_shot:
            with open(os.path.join(PROCESSED_DIR, "bach_windows.jsonl")) as f:
                shots = [r for r in map(json.loads, f) if r["split"] == "train" and r.get("shift", 0) == 0][:2]
            prefix = build_two_shot_prefix(shots)
        print(f"Evaluating {len(melodies)} melodies from {args.split} (two_shot={args.two_shot})...")
        summary = evaluate_model_on_melodies(model, tokenizer, melodies, two_shot_prefix=prefix,
                                             temperature=args.temperature, max_new_tokens=MAX_COMPLETION_TOKENS,
                                             do_sample=True, device=device, batch_size=args.batch_size,
                                             n_samples=args.n_samples)
        method = args.method or (os.path.basename(args.checkpoint.rstrip("/")) if args.checkpoint else "B0")

    row = {k: summary.get(k, "") for k in RESULT_FIELDS}
    row.update(method=method, checkpoint=args.checkpoint or "", train_steps=train_steps(args.checkpoint),
               split=args.split, seed=SEED, temperature="" if args.reference else args.temperature,
               two_shot=args.two_shot)
    append_result_row(args.out_csv, row)
    samples_dir = os.path.join(OUTPUTS_DIR, "eval_samples")
    os.makedirs(samples_dir, exist_ok=True)
    samples_path = os.path.join(samples_dir, f"{method}_{args.split}{'_2shot' if args.two_shot else ''}.jsonl")
    with open(samples_path, "w") as f:
        for r in summary["results"]:
            f.write(json.dumps(r, default=str) + "\n")

    print(f"\n=== EVALUATION RESULTS: {method} on {args.split} ===")
    for k in RESULT_FIELDS[RESULT_FIELDS.index("count"):]:
        v = summary.get(k)
        print(f"{k:30s} {v:.4f}" if isinstance(v, float) else f"{k:30s} {v}")
    print(f"Row appended to {args.out_csv}; samples in {samples_path}")


if __name__ == "__main__":
    main()
