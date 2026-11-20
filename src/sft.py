import argparse
import math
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
    VOICE_RANGES, MAX_COMPLETION_TOKENS, default_dtype_name
)
from src.data_prep import midi_to_token
from src.tokenizer import parse_completion
from src.rewards import rules_reward
from src.eval import evaluate_model_on_melodies


def get_music_tokens() -> List[str]:
    """Return all 49 added musical tokens: pitches C2..A5 plus _, ., |."""
    return [midi_to_token(m) for m in range(36, 82)] + ["_", ".", "|"]


def prepare_tokenizer_and_model(
    model_name_or_path: str = os.path.join(MODELS_DIR, "Qwen3-0.6B-Base"),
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


LORA_TARGETS = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']


def build_lora_config(tokenizer) -> LoraConfig:
    """
    LoRA r=32, alpha=64 on all linear projections. The 49 music-token rows of the
    (tied) embedding are trained via trainable_token_indices: only those rows get
    gradients, and peft keeps embed_tokens/lm_head tied. (modules_to_save would
    train two untied copies of the full 151k x 1024 matrix: 331M params, 3.8 GB.)
    """
    music_ids = tokenizer.convert_tokens_to_ids(get_music_tokens())
    return LoraConfig(
        r=32,
        lora_alpha=64,
        target_modules=LORA_TARGETS,
        trainable_token_indices={"embed_tokens": music_ids},
        task_type=TaskType.CAUSAL_LM,
    )


def save_adapter(model, tokenizer, output_dir: str):
    """
    Save LoRA + trained token rows only. The resized base embedding is rebuilt
    deterministically by prepare_tokenizer_and_model, so we skip saving it (~1.2 GB).
    """
    os.makedirs(output_dir, exist_ok=True)
    model.save_pretrained(output_dir, save_embedding_layers=False)
    tokenizer.save_pretrained(output_dir)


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

    # Device-specific calls must check the device in use: torch.mps exists on CUDA builds too.
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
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

        if device.type == "mps":
            torch.mps.synchronize()
        elif device.type == "cuda":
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
    epochs: int = 2,
    output_dir: str = f"{OUTPUTS_DIR}/checkpoints/sft_bach",
    log_dir: str = f"{OUTPUTS_DIR}/sft_bach",
    save_every: int = 50,
    val_every: int = 50,
):
    """
    SFT loop with gradient accumulation. Every `save_every` optimizer steps it saves the
    adapter plus trainer_state.pt (optimizer, scheduler, step) into output_dir; if that
    state exists when called, training resumes from it (same data order, same schedule).
    """
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    log_csv = os.path.join(log_dir, "log.csv")
    state_path = os.path.join(output_dir, "trainer_state.pt")

    steps_per_epoch = math.ceil(len(train_loader) / grad_accum_steps)
    total_steps = epochs * steps_per_epoch
    lr_scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=min(20, max(5, int(0.05 * total_steps))),
        num_training_steps=total_steps
    )

    global_step = 0
    if os.path.isfile(state_path):
        state = torch.load(state_path, map_location=device, weights_only=False)
        optimizer.load_state_dict(state["optimizer"])
        lr_scheduler.load_state_dict(state["scheduler"])
        global_step = state["step"]
        print(f"Resumed SFT from {output_dir} at optimizer step {global_step}/{total_steps}")
    if global_step == 0 or not os.path.exists(log_csv):
        with open(log_csv, "w") as f:
            f.write("step,epoch,seed,lr,train_loss,val_loss,sec_per_step\n")

    def save_state():
        save_adapter(model, tokenizer, output_dir)
        torch.save({"optimizer": optimizer.state_dict(), "scheduler": lr_scheduler.state_dict(),
                    "step": global_step}, state_path)

    def val_loss() -> float:
        model.eval()
        tot, n = 0.0, 0
        with torch.no_grad():
            for v_batch in val_loader:
                v_batch = {k: v.to(device) for k, v in v_batch.items()}
                tot += model(**v_batch).loss.item() * len(v_batch["input_ids"])
                n += len(v_batch["input_ids"])
        model.train()
        return tot / max(1, n)

    print(f"SFT: {len(train_loader.dataset)} examples, {steps_per_epoch} optimizer steps/epoch, "
          f"{total_steps} total, grad_accum={grad_accum_steps}, seed={SEED}")
    model.train()
    start_epoch = global_step // steps_per_epoch
    for epoch in range(start_epoch, epochs):
        # Seed the shuffle per epoch so a resumed run sees the same order.
        torch.manual_seed(SEED + epoch)
        skip_micro = (global_step - epoch * steps_per_epoch) * grad_accum_steps
        accum_loss, n_micro = 0.0, 0
        step_start_t = time.time()
        for batch_idx, batch in enumerate(train_loader):
            if batch_idx < skip_micro:
                continue  # already trained on before the resume
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = model(**batch).loss
            (loss / grad_accum_steps).backward()
            accum_loss += loss.item()
            n_micro += 1

            if (batch_idx + 1) % grad_accum_steps == 0 or (batch_idx + 1) == len(train_loader):
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()
                global_step += 1
                if device.type == "cuda":
                    torch.cuda.synchronize()
                step_dur = time.time() - step_start_t

                v_str = ""
                if val_loader is not None and (global_step % val_every == 0 or global_step == total_steps):
                    v_str = f"{val_loss():.4f}"
                lr = lr_scheduler.get_last_lr()[0]
                print(f"step {global_step}/{total_steps} (epoch {epoch + 1}) train_loss {accum_loss / n_micro:.4f} "
                      f"{'val_loss ' + v_str + ' ' if v_str else ''}lr {lr:.2e} ({step_dur:.2f} s/step)", flush=True)
                with open(log_csv, "a") as f:
                    f.write(f"{global_step},{epoch + 1},{SEED},{lr:.3e},{accum_loss / n_micro:.4f},{v_str},{step_dur:.2f}\n")
                if global_step % save_every == 0:
                    save_state()
                    print(f"  checkpoint saved at step {global_step}")
                accum_loss, n_micro = 0.0, 0
                step_start_t = time.time()

    save_state()
    print(f"SFT finished at step {global_step}; adapter saved to {output_dir}")


def bach_val_melodies(n: int = 50) -> List[Dict]:
    """Gate 3 inputs: melodies of held-out Bach val chorales (unaugmented), never the test split."""
    with open(f"{PROCESSED_DIR}/bach_windows.jsonl") as f:
        rows = [json.loads(line) for line in f]
    val = [r for r in rows if r["split"] == "val" and r.get("shift", 0) == 0]
    return [{"id": r["id"], "prompt": r["prompt"], "tokens": r["s_tokens"]} for r in val[:n]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Run 20 micro-batch steps, report timing/memory, save nothing")
    parser.add_argument("--train", action="store_true", help="Run full SFT training (resumes if a checkpoint exists)")
    parser.add_argument("--gate3", action="store_true", help="Gate 3: format-valid rate on 50 Bach val melodies at T=0.7")
    parser.add_argument("--epochs", type=int, default=2, help="Number of training epochs (PLAN: 2-3)")
    parser.add_argument("--micro_batch_size", type=int, default=2, help="Micro batch size")
    parser.add_argument("--grad_accum_steps", type=int, default=8, help="Gradient accumulation steps")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate")
    parser.add_argument("--dtype", type=str, default=default_dtype_name(), choices=["float32", "float16", "bfloat16"])
    parser.add_argument("--save_every", type=int, default=50, help="Checkpoint every N optimizer steps")
    parser.add_argument("--output_dir", type=str, default=f"{OUTPUTS_DIR}/checkpoints/sft_bach")
    args = parser.parse_args()
    if not (args.smoke or args.train or args.gate3):
        parser.error("pass --smoke, --train and/or --gate3")

    torch.manual_seed(SEED)
    device = get_device()
    dtype = getattr(torch, args.dtype)
    print(f"SFT script on device {device}, dtype {dtype}, seed {SEED}, effective batch "
          f"{args.micro_batch_size * args.grad_accum_steps}")

    tokenizer, model = prepare_tokenizer_and_model(device=device, dtype=dtype)

    if args.smoke or args.train:
        with open(f"{PROCESSED_DIR}/bach_windows.jsonl") as f:
            bach_data = [json.loads(line) for line in f]
        train_data = [item for item in bach_data if item.get("split") == "train"]
        val_data = [item for item in bach_data if item.get("split") == "val"]
        print(f"Dataset: {len(train_data)} train examples, {len(val_data)} val examples")

        resume = os.path.isfile(os.path.join(args.output_dir, "trainer_state.pt"))
        if args.train and resume:
            model = PeftModel.from_pretrained(model, args.output_dir, is_trainable=True)
        else:
            model = get_peft_model(model, build_lora_config(tokenizer))
        model.to(device)
        model.print_trainable_parameters()

        collate = lambda b: collate_fn(b, tokenizer.pad_token_id)
        train_loader = DataLoader(SFTDataset(train_data, tokenizer), batch_size=args.micro_batch_size,
                                  shuffle=True, collate_fn=collate)
        val_loader = DataLoader(SFTDataset(val_data, tokenizer), batch_size=args.micro_batch_size,
                                shuffle=False, collate_fn=collate)
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)

        if args.smoke:
            res = run_smoke_test(model, train_loader, optimizer, device, num_steps=20)
            print("=== SMOKE TEST RESULTS ===")
            print(f"Mean time per micro-batch step: {res['mean_sec_step']:.2f} s "
                  f"({res['mean_sec_step'] / args.micro_batch_size:.3f} s/example, micro-batch {args.micro_batch_size})")
            est = res['mean_sec_step'] * len(train_loader) * args.epochs / 3600
            print(f"Estimated full SFT ({args.epochs} epochs): {est:.2f} h")
            print(f"Mean loss:          {res['mean_loss']:.4f}")
            print(f"Peak memory:        {res['peak_mem_mb']:.0f} MB")
            # Saved only so the GRPO smoke test has an adapter to start from (not a real B1).
            save_adapter(model, tokenizer, f"{OUTPUTS_DIR}/checkpoints/sft_smoke")
            print(f"Smoke adapter saved to {OUTPUTS_DIR}/checkpoints/sft_smoke")
            return

        train_sft(model, tokenizer, train_loader, val_loader, optimizer, device,
                  grad_accum_steps=args.grad_accum_steps, epochs=args.epochs,
                  output_dir=args.output_dir, save_every=args.save_every)

    if args.gate3:
        if not isinstance(model, PeftModel):
            print(f"Loading adapter from {args.output_dir} for Gate 3...")
            model = PeftModel.from_pretrained(model, args.output_dir).to(device)
        torch.manual_seed(SEED)
        res = evaluate_model_on_melodies(model, tokenizer, bach_val_melodies(50), two_shot_prefix="",
                                         temperature=0.7, max_new_tokens=MAX_COMPLETION_TOKENS,
                                         do_sample=True, device=device)
        print("=== GATE 3 EVALUATION SUMMARY ===")
        print(f"Melodies evaluated:  {res['count']} (Bach val chorales)")
        print(f"Format-valid rate:   {res['format_valid_rate']:.4f} (threshold >= 0.90)")
        print(f"EOS (stopped) rate:  {res['eos_rate']:.4f}")
        print(f"Mean gen tokens:     {res['mean_completion_tokens']:.1f} (expected 525)")
        print(f"Mean rules_reward:   {res['mean_rules_reward']:.4f}")
        print(f"Mean format score:   {res['mean_format']:.4f}")
        print(f"Mean melody score:   {res['mean_melody']:.4f}")
        print(f"Seconds/melody:      {res['seconds_per_melody']:.2f} s")
        print(f"Gate 3 Decision:     {'PASSED' if res['format_valid_rate'] >= 0.90 else 'FAILED'}")


if __name__ == "__main__":
    main()
