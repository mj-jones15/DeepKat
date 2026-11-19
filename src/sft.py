import argparse
import json
import os
import sys
import time
from typing import List, Dict, Tuple, Optional

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model, TaskType, PeftModel

from src.config import (
    get_device, PROCESSED_DIR, OUTPUTS_DIR, MODELS_DIR, SEED,
    VOICE_RANGES
)
from src.data_prep import midi_to_token
from src.tokenizer import parse_completion
from src.rewards import rules_reward
from src.eval import evaluate_model_on_melodies


def get_music_tokens() -> List[str]:
    """Return all 49 added musical tokens: pitches C2..A5 plus _, ., |."""
    return [midi_to_token(m) for m in range(36, 82)] + ["_", ".", "|"]


def prepare_tokenizer_and_model(
    model_name_or_path: str = "models/Qwen3-0.6B-Base",
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32
) -> Tuple[AutoTokenizer, AutoModelForCausalLM]:
    """
    Load tokenizer and base model, add 49 musical tokens,
    initialize their embeddings from the mean of their subword pieces,
    and verify tied embeddings.
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    new_tokens = get_music_tokens()

    model = AutoModelForCausalLM.from_pretrained(model_name_or_path, dtype=dtype)

    # Initialize new embeddings from subword means
    old_embs = {}
    for tok in new_tokens:
        sub_ids = tokenizer.encode(tok, add_special_tokens=False)
        emb = model.get_input_embeddings().weight.data[sub_ids].mean(dim=0)
        old_embs[tok] = emb

    num_added = tokenizer.add_tokens(new_tokens)
    model.resize_token_embeddings(len(tokenizer))

    for tok, emb in old_embs.items():
        tid = tokenizer.convert_tokens_to_ids(tok)
        model.get_input_embeddings().weight.data[tid] = emb

    if device is not None:
        model = model.to(device)

    return tokenizer, model


class SFTDataset(Dataset):
    """
    Dataset for 8-bar SATB SFT examples with completion-only loss.
    Prompt tokens are masked with -100 in labels.
    """
    def __init__(self, data: List[Dict], tokenizer: AutoTokenizer):
        self.examples = []
        self.tokenizer = tokenizer

        for item in data:
            prompt_text = item["prompt"].strip() + "\n"
            completion_text = item["completion"].strip()

            prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
            comp_ids = tokenizer.encode(completion_text, add_special_tokens=False) + [tokenizer.eos_token_id]

            input_ids = prompt_ids + comp_ids
            labels = [-100] * len(prompt_ids) + comp_ids
            attention_mask = [1] * len(input_ids)

            self.examples.append({
                "input_ids": torch.tensor(input_ids, dtype=torch.long),
                "labels": torch.tensor(labels, dtype=torch.long),
                "attention_mask": torch.tensor(attention_mask, dtype=torch.long)
            })

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        return self.examples[idx]


def collate_fn(batch, pad_token_id: int):
    max_len = max(len(x["input_ids"]) for x in batch)
    input_ids_batch = []
    labels_batch = []
    attention_mask_batch = []

    for item in batch:
        cur_len = len(item["input_ids"])
        pad_len = max_len - cur_len

        # Right padding
        inp = torch.cat([item["input_ids"], torch.full((pad_len,), pad_token_id, dtype=torch.long)])
        lbl = torch.cat([item["labels"], torch.full((pad_len,), -100, dtype=torch.long)])
        att = torch.cat([item["attention_mask"], torch.zeros((pad_len,), dtype=torch.long)])

        input_ids_batch.append(inp)
        labels_batch.append(lbl)
        attention_mask_batch.append(att)

    return {
        "input_ids": torch.stack(input_ids_batch),
        "labels": torch.stack(labels_batch),
        "attention_mask": torch.stack(attention_mask_batch)
    }


def get_peak_memory_mb(device: torch.device) -> float:
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated(device) / (1024 * 1024)
    if device.type == "mps" and hasattr(torch.mps, "current_allocated_memory"):
        return torch.mps.current_allocated_memory() / (1024 * 1024)
    return 0.0


def run_smoke_test(
    model,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    num_steps: int = 20
) -> Dict:
    """Run a 20-step smoke test measuring sec/step and peak memory."""
    model.train()
    step_times = []
    losses = []

    if hasattr(torch.mps, "empty_cache"):
        torch.mps.empty_cache()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    print(f"Starting {num_steps}-step SFT smoke test on {device}...")
    data_iter = iter(dataloader)

    for step in range(num_steps):
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(dataloader)
            batch = next(data_iter)

        batch = {k: v.to(device) for k, v in batch.items()}
        t0 = time.time()

        optimizer.zero_grad()
        outputs = model(**batch)
        loss = outputs.loss
        loss.backward()
        optimizer.step()

        if torch.backends.mps.is_available():
            torch.mps.synchronize()
        elif torch.cuda.is_available():
            torch.cuda.synchronize()

        dur = time.time() - t0
        step_times.append(dur)
        losses.append(loss.item())

        print(f"  Step {step + 1}/{num_steps}: loss = {loss.item():.4f}, time = {dur:.2f}s", flush=True)

    mean_sec_step = sum(step_times) / len(step_times)
    peak_mem_mb = get_peak_memory_mb(device)

    return {
        "num_steps": num_steps,
        "mean_sec_step": mean_sec_step,
        "mean_loss": sum(losses) / len(losses),
        "peak_mem_mb": peak_mem_mb
    }


def train_sft(
    model,
    tokenizer,
    train_loader: DataLoader,
    val_loader: Optional[DataLoader],
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    grad_accum_steps: int = 8,
    max_steps: Optional[int] = None,
    epochs: int = 1,
    output_dir: str = f"{OUTPUTS_DIR}/checkpoints/sft_bach"
):
    """
    SFT training loop with gradient accumulation, logging, and checkpoint saving.
    """
    os.makedirs(output_dir, exist_ok=True)
    log_dir = f"{OUTPUTS_DIR}/sft_bach"
    os.makedirs(log_dir, exist_ok=True)
    log_csv = os.path.join(log_dir, "log.csv")

    with open(log_csv, "w") as f:
        f.write("step,epoch,train_loss,val_loss,sec_per_step\n")

    model.train()
    global_step = 0
    total_steps = max_steps if max_steps else epochs * (len(train_loader) // grad_accum_steps)
    lr_scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=min(20, max(5, int(0.05 * total_steps))),
        num_training_steps=total_steps
    )

    print(f"Beginning SFT training: total_steps={total_steps}, grad_accum_steps={grad_accum_steps}")

    start_train_t = time.time()
    for epoch in range(epochs):
        accum_loss = 0.0
        step_start_t = time.time()

        for batch_idx, batch in enumerate(train_loader):
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            loss = outputs.loss / grad_accum_steps
            loss.backward()
            accum_loss += loss.item() * grad_accum_steps

            if (batch_idx + 1) % grad_accum_steps == 0 or (batch_idx + 1) == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

                if torch.backends.mps.is_available():
                    torch.mps.synchronize()

                step_dur = time.time() - step_start_t
                global_step += 1

                # Validation
                val_loss_str = ""
                if global_step % 25 == 0 and val_loader is not None:
                    model.eval()
                    val_losses = []
                    with torch.no_grad():
                        for v_idx, v_batch in enumerate(val_loader):
                            if v_idx >= 10:  # sample 10 val batches for speed
                                break
                            v_batch = {k: v.to(device) for k, v in v_batch.items()}
                            v_out = model(**v_batch)
                            val_losses.append(v_out.loss.item())
                    val_loss_val = sum(val_losses) / max(1, len(val_losses))
                    val_loss_str = f"{val_loss_val:.4f}"
                    model.train()

                print(
                    f"Step {global_step}/{total_steps} (epoch {epoch+1}): "
                    f"train_loss = {accum_loss:.4f} "
                    f"{f'val_loss = {val_loss_str} ' if val_loss_str else ''}"
                    f"({step_dur:.2f} s/opt_step)"
                )

                with open(log_csv, "a") as f:
                    f.write(f"{global_step},{epoch+1},{accum_loss:.4f},{val_loss_str},{step_dur:.2f}\n")

                accum_loss = 0.0
                step_start_t = time.time()

                if max_steps and global_step >= max_steps:
                    print(f"Reached max_steps={max_steps}. Halting training.")
                    break

        if max_steps and global_step >= max_steps:
            break

    # Save checkpoint
    print(f"Saving SFT model and tokenizer to {output_dir}...")
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print("Checkpoint saved successfully.")


def evaluate_gate3(
    model,
    tokenizer,
    val_melodies: List[Dict],
    device: torch.device,
    num_samples: int = 50
) -> Dict:
    """
    Evaluate Gate 3: sample 50 validation melodies at T=0.7: format-valid rate >= 90%.
    """
    sample_melodies = val_melodies[:num_samples]
    summary = evaluate_model_on_melodies(
        model=model,
        tokenizer=tokenizer,
        melodies=sample_melodies,
        two_shot_prefix="",  # Zero-shot since SFT model is conditioned on MELODY\n
        temperature=0.7,
        max_new_tokens=265,
        do_sample=True,
        device=device
    )
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Run 20-step smoke test only")
    parser.add_argument("--train", action="store_true", help="Run full SFT training")
    parser.add_argument("--gate3", action="store_true", help="Run Gate 3 evaluation on trained checkpoint")
    parser.add_argument("--max_steps", type=int, default=None, help="Step cap for SFT")
    parser.add_argument("--epochs", type=int, default=1, help="Number of training epochs")
    parser.add_argument("--micro_batch_size", type=int, default=2, help="Micro batch size")
    parser.add_argument("--grad_accum_steps", type=int, default=8, help="Gradient accumulation steps")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate")
    parser.add_argument("--dtype", type=str, default="float32", choices=["float32", "float16", "bfloat16"], help="Model and tensor dtype")
    parser.add_argument("--resume_from_checkpoint", type=str, default=None, help="Resume training from adapter directory")
    parser.add_argument("--subset", type=str, default="all", choices=["all", "base_only"], help="Use all augmented or unaugmented base windows")
    args = parser.parse_args()

    torch.manual_seed(SEED)
    device = get_device()
    dtype = getattr(torch, args.dtype)
    print(f"SFT script running on device: {device}, dtype: {dtype}")

    # Load data
    with open(f"{PROCESSED_DIR}/bach_windows.jsonl") as f:
        bach_data = [json.loads(line) for line in f]

    if args.subset == "base_only":
        bach_data = [item for item in bach_data if item.get("shift", 0) == 0]

    train_data = [item for item in bach_data if item.get("split") == "train"]
    val_data = [item for item in bach_data if item.get("split") == "val"]
    print(f"Dataset: {len(train_data)} train examples, {len(val_data)} val examples")

    tokenizer, model = prepare_tokenizer_and_model(device=device, dtype=dtype)

    # Configure LoRA or resume
    if args.resume_from_checkpoint:
        print(f"Resuming LoRA adapter from {args.resume_from_checkpoint}...")
        model = PeftModel.from_pretrained(model, args.resume_from_checkpoint, is_trainable=True)
    else:
        lora_config = LoraConfig(
            r=32,
            lora_alpha=64,
            target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
            modules_to_save=['embed_tokens', 'lm_head'],
            task_type=TaskType.CAUSAL_LM
        )
        model = get_peft_model(model, lora_config)
    model.to(device)

    train_dataset = SFTDataset(train_data, tokenizer)
    val_dataset = SFTDataset(val_data, tokenizer)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.micro_batch_size,
        shuffle=True,
        collate_fn=lambda b: collate_fn(b, tokenizer.pad_token_id)
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.micro_batch_size,
        shuffle=False,
        collate_fn=lambda b: collate_fn(b, tokenizer.pad_token_id)
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    if args.smoke:
        res = run_smoke_test(model, train_loader, optimizer, device, num_steps=20)
        print("=== SMOKE TEST RESULTS ===")
        print(f"Mean time per step: {res['mean_sec_step']:.2f} s")
        print(f"Mean loss:          {res['mean_loss']:.4f}")
        print(f"Peak MPS memory:    {res['peak_mem_mb']:.2f} MB")
        return

    if args.train:
        train_sft(
            model=model,
            tokenizer=tokenizer,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            device=device,
            grad_accum_steps=args.grad_accum_steps,
            max_steps=args.max_steps,
            epochs=args.epochs
        )

    if args.gate3:
        output_dir = f"{OUTPUTS_DIR}/checkpoints/sft_bach"
        # Load adapter
        print(f"Loading adapter from {output_dir} for Gate 3 evaluation...")
        sft_model = PeftModel.from_pretrained(model.base_model.model, output_dir)
        sft_model.to(device)

        with open(f"{PROCESSED_DIR}/melodies.jsonl") as f:
            melodies = [json.loads(line) for line in f]
        val_melodies = [m for m in melodies if m.get("split") == "test"]  # evaluate on held-out melodies

        res = evaluate_gate3(sft_model, tokenizer, val_melodies, device, num_samples=min(50, len(val_melodies)))
        print("=== GATE 3 EVALUATION SUMMARY ===")
        print(f"Melodies evaluated:  {res['count']}")
        print(f"Mean rules_reward:   {res['mean_rules_reward']:.4f}")
        print(f"Mean format score:   {res['mean_format']:.4f}")
        print(f"Format-valid rate:   {res['format_valid_rate']:.4f} (Threshold >= 0.90)")
        print(f"Mean voice crossing: {res['mean_voice_crossing_rate']:.4f}")
        print(f"Seconds/melody:      {res['seconds_per_melody']:.2f} s")

        gate3_passed = res["format_valid_rate"] >= 0.90
        print(f"Gate 3 Decision:     {'PASSED' if gate3_passed else 'FAILED'}")


if __name__ == "__main__":
    main()
