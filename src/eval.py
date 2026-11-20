import json
import os
import time
from typing import List, Dict, Optional

import torch
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

from src.config import get_device, PROCESSED_DIR, OUTPUTS_DIR, MAX_COMPLETION_TOKENS, default_dtype_name
from src.rewards import rules_reward
from src.metrics import compute_held_out_metrics
from src.data_prep import midi_to_token

def build_two_shot_prefix(bach_examples: List[Dict]) -> str:
    """Build a 2-shot prefix using two clean Bach examples."""
    prefix_parts = []
    for ex in bach_examples[:2]:
        prefix_parts.append(ex["prompt"].strip() + "\n" + ex["completion"].strip() + "\n\n")
    return "".join(prefix_parts)

def evaluate_model_on_melodies(
    model,
    tokenizer,
    melodies: List[Dict],
    two_shot_prefix: str = "",
    temperature: float = 0.7,
    max_new_tokens: int = MAX_COMPLETION_TOKENS,
    do_sample: bool = True,
    device: Optional[torch.device] = None
) -> Dict:
    """
    Generate completions for a list of melodies and compute rewards + held-out metrics.
    """
    if device is None:
        device = get_device()
    model.eval()

    results = []
    rules_scores = []
    format_scores = []
    range_scores = []
    parallels_scores = []
    melody_scores = []
    format_valid_rates = []

    voice_crossing_rates = []
    spacing_violations_rates = []
    mean_leap_sizes = []
    final_chord_sanities = []
    eos_flags = []
    gen_lengths = []

    print(f"Evaluating {len(melodies)} melodies on device {device}...")
    start_t = time.time()

    for idx, item in enumerate(melodies):
        prompt_text = two_shot_prefix + item["prompt"].strip() + "\n"
        inputs = tokenizer(prompt_text, return_tensors="pt").to(device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
                temperature=temperature if do_sample else 1.0,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id
            )

        gen_tokens = outputs[0][inputs["input_ids"].shape[1]:].tolist()
        # Did the model stop by itself? (pad == eos for Qwen, so check the token value)
        stopped = tokenizer.eos_token_id in gen_tokens
        if stopped:
            gen_tokens = gen_tokens[:gen_tokens.index(tokenizer.eos_token_id)]
        eos_flags.append(1.0 if stopped else 0.0)
        gen_lengths.append(len(gen_tokens))
        completion_text = tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()

        # Score with rules reward
        r_eval = rules_reward(item["tokens"], completion_text)
        m_eval = compute_held_out_metrics(completion_text)

        rules_scores.append(r_eval["reward"])
        format_scores.append(r_eval["format"])
        range_scores.append(r_eval["range"])
        parallels_scores.append(r_eval["parallels"])
        melody_scores.append(r_eval["melody"])
        format_valid_rates.append(1.0 if r_eval["is_valid"] else 0.0)

        voice_crossing_rates.append(m_eval["voice_crossing_rate"])
        spacing_violations_rates.append(m_eval["spacing_violations_rate"])
        mean_leap_sizes.append(m_eval["mean_leap_size"])
        final_chord_sanities.append(m_eval["final_chord_sanity"])

        results.append({
            "id": item["id"],
            "completion": completion_text,
            "rules_reward": r_eval,
            "metrics": m_eval
        })

    elapsed = time.time() - start_t
    summary = {
        "count": len(melodies),
        "elapsed_seconds": elapsed,
        "seconds_per_melody": elapsed / max(1, len(melodies)),
        "mean_rules_reward": float(np.mean(rules_scores)),
        "mean_format": float(np.mean(format_scores)),
        "mean_range": float(np.mean(range_scores)),
        "mean_parallels": float(np.mean(parallels_scores)),
        "mean_melody": float(np.mean(melody_scores)),
        "format_valid_rate": float(np.mean(format_valid_rates)),
        "eos_rate": float(np.mean(eos_flags)),
        "mean_completion_tokens": float(np.mean(gen_lengths)),
        "mean_voice_crossing_rate": float(np.mean(voice_crossing_rates)),
        "mean_spacing_violations_rate": float(np.mean(spacing_violations_rates)),
        "mean_leap_size": float(np.mean(mean_leap_sizes)),
        "final_chord_sanity_rate": float(np.mean(final_chord_sanities)),
        "results": results
    }
    return summary


RESULT_FIELDS = ["method", "checkpoint", "split", "seed", "temperature", "two_shot", "count",
                 "mean_rules_reward", "mean_format", "mean_range", "mean_parallels", "mean_melody",
                 "format_valid_rate", "eos_rate", "mean_completion_tokens",
                 "mean_voice_crossing_rate", "mean_spacing_violations_rate", "mean_leap_size",
                 "final_chord_sanity_rate", "seconds_per_melody"]


def main():
    import argparse
    import csv
    from src.config import SEED
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default=None, help="Adapter checkpoint (omit for base model B0)")
    parser.add_argument("--method", type=str, default=None, help="Row label in results.csv (e.g. B0, B1, B2)")
    parser.add_argument("--split", type=str, default="test", choices=["test", "rl_train", "essen"])
    parser.add_argument("--two_shot", action="store_true", help="Prefix two Bach train examples (PLAN B0)")
    parser.add_argument("--dtype", type=str, default=default_dtype_name(), choices=["float32", "float16", "bfloat16"])
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--limit", type=int, default=None, help="Debug only: evaluate the first N melodies")
    parser.add_argument("--out_csv", type=str, default=f"{OUTPUTS_DIR}/results.csv")
    args = parser.parse_args()

    torch.manual_seed(SEED)
    device = get_device()
    dtype = getattr(torch, args.dtype)
    print(f"Eval on {device}, dtype {dtype}, seed {SEED}")

    from src.sft import prepare_tokenizer_and_model
    tokenizer, model = prepare_tokenizer_and_model(device=device, dtype=dtype)
    if args.checkpoint:
        print(f"Loading adapter checkpoint from {args.checkpoint}...")
        model = PeftModel.from_pretrained(model, args.checkpoint).to(device)

    if args.split == "essen":
        melodies_file = os.path.join(PROCESSED_DIR, "essen_melodies.jsonl")
    else:
        melodies_file = os.path.join(PROCESSED_DIR, "melodies.jsonl")
    with open(melodies_file) as f:
        melodies = [json.loads(line) for line in f]
    if args.split in ("test", "rl_train"):
        melodies = [m for m in melodies if m.get("split") == args.split]
    if args.limit:
        melodies = melodies[:args.limit]

    prefix = ""
    if args.two_shot:
        with open(os.path.join(PROCESSED_DIR, "bach_windows.jsonl")) as f:
            shots = [r for r in map(json.loads, f) if r["split"] == "train" and r.get("shift", 0) == 0][:2]
        prefix = build_two_shot_prefix(shots)

    print(f"Evaluating {len(melodies)} melodies from {args.split} (two_shot={args.two_shot})...")
    summary = evaluate_model_on_melodies(model, tokenizer, melodies, two_shot_prefix=prefix,
                                         temperature=args.temperature, max_new_tokens=MAX_COMPLETION_TOKENS,
                                         do_sample=True, device=device)

    method = args.method or (os.path.basename(args.checkpoint.rstrip("/")) if args.checkpoint else "B0")
    row = {k: summary.get(k, "") for k in RESULT_FIELDS}
    row.update(method=method, checkpoint=args.checkpoint or "", split=args.split, seed=SEED,
               temperature=args.temperature, two_shot=args.two_shot)
    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    new_file = not os.path.exists(args.out_csv)
    with open(args.out_csv, "a", newline="") as f:
        w = csv.DictWriter(f, RESULT_FIELDS)
        if new_file:
            w.writeheader()
        w.writerow(row)
    samples_dir = os.path.join(OUTPUTS_DIR, "eval_samples")
    os.makedirs(samples_dir, exist_ok=True)
    samples_path = os.path.join(samples_dir, f"{method}_{args.split}{'_2shot' if args.two_shot else ''}.jsonl")
    with open(samples_path, "w") as f:
        for r in summary["results"]:
            f.write(json.dumps(r, default=str) + "\n")

    print("\n=== EVALUATION RESULTS ===")
    for k in RESULT_FIELDS[6:]:
        v = summary.get(k)
        print(f"{k:30s} {v:.4f}" if isinstance(v, float) else f"{k:30s} {v}")
    print(f"Row appended to {args.out_csv}; samples in {samples_path}")


if __name__ == "__main__":
    main()
