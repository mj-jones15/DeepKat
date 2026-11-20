import argparse
import json
import os
import random
import sys
from typing import List, Dict

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from peft import get_peft_model, PeftModel

from src.config import (
    get_device, PROCESSED_DIR, OUTPUTS_DIR, SEED,
    VOICE_RANGES, TOTAL_STEPS, default_dtype_name
)
from src.data_prep import midi_to_token
from src.sft import prepare_tokenizer_and_model, SFTDataset, collate_fn, train_sft, build_lora_config


def generate_synthetic_warmup_examples(num_examples: int = 300) -> List[Dict]:
    """
    Build ~300 synthetic format-valid examples:
    take rl_train melodies, set S = melody, fill A/T/B with random in-range pitches/holds;
    purely teaches the syntax/format, no musical content.
    """
    random.seed(SEED)
    with open(f"{PROCESSED_DIR}/melodies.jsonl") as f:
        melodies = [json.loads(line) for line in f]
    rl_melodies = [m for m in melodies if m.get("split") == "rl_train"]
    sampled = rl_melodies[:num_examples]

    warmup_examples = []
    voices = ["A", "T", "B"]

    for idx, item in enumerate(sampled):
        s_tokens = item["tokens"]
        voice_lines = {"S": s_tokens}

        for v in voices:
            low, high = VOICE_RANGES[v]
            allowed_pitches = [midi_to_token(m) for m in range(low, high + 1)]
            v_toks = []
            for s in range(TOTAL_STEPS):
                if s == 0 or random.random() < 0.4:
                    # New attack
                    v_toks.append(random.choice(allowed_pitches))
                elif random.random() < 0.8:
                    # Hold
                    v_toks.append("_")
                else:
                    # Rest
                    v_toks.append(".")
            voice_lines[v] = v_toks

        # Build completion string with 7 | bar lines
        step_lines = []
        for b in range(8):
            for s in range(8):
                st_idx = b * 8 + s
                s_t = voice_lines["S"][st_idx]
                a_t = voice_lines["A"][st_idx]
                t_t = voice_lines["T"][st_idx]
                b_t = voice_lines["B"][st_idx]
                step_lines.append(f"{s_t} {a_t} {t_t} {b_t}")
            if b < 7:
                step_lines.append("|")

        comp_text = "\n".join(step_lines)
        warmup_examples.append({
            "id": f"warmup_{idx}",
            "prompt": item["prompt"],
            "completion": comp_text,
            "split": "train"
        })

    return warmup_examples


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=1, help="Number of warmup epochs")
    parser.add_argument("--micro_batch_size", type=int, default=2)
    parser.add_argument("--grad_accum_steps", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--dtype", type=str, default=default_dtype_name(), choices=["float32", "float16", "bfloat16"])
    parser.add_argument("--output_dir", type=str, default=f"{OUTPUTS_DIR}/checkpoints/warmup")
    parser.add_argument("--log_dir", type=str, default=f"{OUTPUTS_DIR}/warmup")
    args = parser.parse_args()

    torch.manual_seed(SEED)
    device = get_device()
    dtype = getattr(torch, args.dtype)
    print(f"Warmup training on device: {device}, dtype: {dtype}")

    warmup_data = generate_synthetic_warmup_examples(num_examples=300)
    print(f"Generated {len(warmup_data)} synthetic format-valid warmup examples")

    tokenizer, model = prepare_tokenizer_and_model(device=device, dtype=dtype)
    if os.path.isfile(os.path.join(args.output_dir, "trainer_state.pt")):
        model = PeftModel.from_pretrained(model, args.output_dir, is_trainable=True)  # resume
    else:
        model = get_peft_model(model, build_lora_config(tokenizer))
    model.to(device)

    train_dataset = SFTDataset(warmup_data, tokenizer)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.micro_batch_size,
        shuffle=True,
        collate_fn=lambda b: collate_fn(b, tokenizer.pad_token_id)
    )

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    train_sft(
        model=model,
        tokenizer=tokenizer,
        train_loader=train_loader,
        val_loader=None,
        optimizer=optimizer,
        device=device,
        grad_accum_steps=args.grad_accum_steps,
        epochs=args.epochs,
        output_dir=args.output_dir,
        log_dir=args.log_dir,
    )
    print(f"Warmup checkpoint saved to {args.output_dir}")


if __name__ == "__main__":
    main()
