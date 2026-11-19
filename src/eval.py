import json
import os
import time
from typing import List, Dict, Optional

import torch
import numpy as np
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

from src.config import get_device, PROCESSED_DIR, OUTPUTS_DIR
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
    max_new_tokens: int = 265,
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
                eos_token_id=tokenizer.eos_token_id
            )

        gen_tokens = outputs[0][inputs["input_ids"].shape[1]:]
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
        "mean_voice_crossing_rate": float(np.mean(voice_crossing_rates)),
        "mean_spacing_violations_rate": float(np.mean(spacing_violations_rates)),
        "mean_leap_size": float(np.mean(mean_leap_sizes)),
        "final_chord_sanity_rate": float(np.mean(final_chord_sanities)),
        "results": results
    }
    return summary


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default=None, help="Adapter checkpoint to evaluate")
    parser.add_argument("--split", type=str, default="test", choices=["test", "rl_train", "essen"], help="Melodies split to evaluate")
    parser.add_argument("--dtype", type=str, default="float32", choices=["float32", "float16", "bfloat16"])
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--limit", type=int, default=None, help="Limit number of melodies evaluated")
    parser.add_argument("--out_csv", type=str, default=f"{OUTPUTS_DIR}/results.csv")
    args = parser.parse_args()

    device = get_device()
    dtype = getattr(torch, args.dtype)
    print(f"Eval script running on device: {device}, dtype: {dtype}")

    from src.sft import prepare_tokenizer_and_model
    tokenizer, model = prepare_tokenizer_and_model(device=device, dtype=dtype)
    if args.checkpoint:
        print(f"Loading adapter checkpoint from {args.checkpoint}...")
        model = PeftModel.from_pretrained(model, args.checkpoint)
        model.to(device)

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

    print(f"Evaluating {len(melodies)} melodies from {args.split}...")
    summary = evaluate_model_on_melodies(
        model=model,
        tokenizer=tokenizer,
        melodies=melodies,
        two_shot_prefix="",
        temperature=args.temperature,
        max_new_tokens=265,
        do_sample=True,
        device=device
    )

    print("\n=== EVALUATION RESULTS ===")
    print(f"Count:             {summary['count']}")
    print(f"Mean rules reward: {summary['mean_rules_reward']:.4f}")
    print(f"Format score:      {summary['mean_format']:.4f}")
    print(f"Format-valid rate: {summary['format_valid_rate']:.4f}")
    print(f"Range score:       {summary['mean_range']:.4f}")
    print(f"Parallels score:   {summary['mean_parallels']:.4f}")
    print(f"Melody score:      {summary['mean_melody']:.4f}")
    print(f"Voice crossings:   {summary['mean_voice_crossing_rate']:.4f}")
    print(f"Spacing rate:      {summary['mean_spacing_violations_rate']:.4f}")
    print(f"Seconds/melody:    {summary['seconds_per_melody']:.2f} s")


if __name__ == "__main__":
    main()
