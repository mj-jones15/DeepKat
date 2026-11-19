import argparse
import json
import os
import sys
import time
from typing import List, Dict, Tuple, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model, TaskType, PeftModel

from src.config import (
    get_device, PROCESSED_DIR, OUTPUTS_DIR, MODELS_DIR, SEED
)
from src.sft import prepare_tokenizer_and_model, get_peak_memory_mb
from src.rewards import rules_reward, custom_reward
from src.metrics import compute_held_out_metrics


def sample_completions(
    model,
    tokenizer,
    prompt_text: str,
    group_size: int = 8,
    max_new_tokens: int = 265,
    temperature: float = 1.0,
    device: torch.device = torch.device("cpu")
) -> Tuple[List[str], torch.Tensor, torch.Tensor]:
    """
    Sample G completions for a single prompt using current policy at temperature.
    Returns:
      completions: list of decoded strings
      input_ids: tensor of shape (G, prompt_len + gen_len)
      gen_mask: boolean mask indicating generated tokens (shape G, prompt_len + gen_len)
    """
    model.eval()
    encoded = tokenizer(prompt_text, return_tensors="pt").to(device)
    prompt_len = encoded["input_ids"].shape[1]

    # Repeat prompt across group_size
    batch_input_ids = encoded["input_ids"].repeat(group_size, 1)
    batch_att_mask = encoded["attention_mask"].repeat(group_size, 1)

    with torch.no_grad():
        outputs = model.generate(
            batch_input_ids,
            attention_mask=batch_att_mask,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id
        )

    completions = []
    for i in range(group_size):
        gen_ids = outputs[i, prompt_len:]
        text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        completions.append(text)

    seq_len = outputs.shape[1]
    gen_mask = torch.zeros_like(outputs, dtype=torch.bool)
    gen_mask[:, prompt_len:] = (outputs[:, prompt_len:] != tokenizer.pad_token_id)

    return completions, outputs, gen_mask


def compute_log_probs(
    model,
    input_ids: torch.Tensor,
    gen_mask: torch.Tensor,
    chunk_size: int = 2
) -> torch.Tensor:
    """
    Compute per-token log-probabilities of generated tokens in micro-chunks
    to avoid allocating massive (G, seq_len, vocab_size) tensors on MPS.
    """
    all_log_probs = []
    for k in range(0, input_ids.shape[0], chunk_size):
        chunk_ids = input_ids[k : k + chunk_size]
        chunk_mask = gen_mask[k : k + chunk_size]

        logits = model(chunk_ids).logits  # (chunk_size, seq_len, vocab_size)
        shift_logits = logits[:, :-1, :]
        shift_labels = chunk_ids[:, 1:]
        shift_mask = chunk_mask[:, 1:]

        log_probs = F.log_softmax(shift_logits, dim=-1)
        token_log_probs = torch.gather(log_probs, -1, shift_labels.unsqueeze(-1)).squeeze(-1)

        token_log_probs = token_log_probs * shift_mask.float()
        all_log_probs.append(token_log_probs)

        del logits, shift_logits, log_probs

    if hasattr(torch.mps, "empty_cache"):
        torch.mps.empty_cache()

    return torch.cat(all_log_probs, dim=0)


def grpo_step(
    model,
    ref_model,
    tokenizer,
    melody_item: Dict,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    group_size: int = 8,
    beta_kl: float = 0.02,
    clip_eps: float = 0.2,
    reward_type: str = "rules"
) -> Dict:
    """Execute a single GRPO policy gradient step."""
    prompt_text = melody_item["prompt"].strip() + "\n"
    melody_tokens = melody_item["tokens"]

    # 1. Sample G completions
    completions, input_ids, gen_mask = sample_completions(
        model=model,
        tokenizer=tokenizer,
        prompt_text=prompt_text,
        group_size=group_size,
        device=device
    )

    # 2. Compute rewards
    rewards = []
    formats = []
    for c_text in completions:
        if reward_type == "custom":
            r_dict = custom_reward(melody_tokens, c_text)
        else:
            r_dict = rules_reward(melody_tokens, c_text)
        rewards.append(r_dict["reward"])
        formats.append(r_dict["format"])

    rewards_tensor = torch.tensor(rewards, dtype=torch.float32, device=device)
    mean_r = rewards_tensor.mean().item()
    std_r = rewards_tensor.std().item()

    # Normalize advantages within group
    advantages = (rewards_tensor - mean_r) / (std_r + 1e-4)

    # 3. Log-probs under current policy
    model.train()
    log_probs = compute_log_probs(model, input_ids, gen_mask, chunk_size=2)

    # Log-probs under old policy (detached)
    old_log_probs = log_probs.detach()

    # Log-probs under reference policy (adapter disabled on base model to save 5GB memory)
    with torch.no_grad():
        if hasattr(model, "disable_adapter"):
            with model.disable_adapter():
                ref_log_probs = compute_log_probs(model, input_ids, gen_mask, chunk_size=2)
        elif ref_model is not None:
            ref_log_probs = compute_log_probs(ref_model, input_ids, gen_mask, chunk_size=2)
        else:
            ref_log_probs = old_log_probs

    # 4. Token-level ratio and clipped surrogate objective
    ratio = torch.exp(log_probs - old_log_probs)
    surr1 = ratio * advantages.unsqueeze(-1)
    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advantages.unsqueeze(-1)
    shift_mask = gen_mask[:, 1:].float()
    policy_loss = -torch.min(surr1, surr2).sum() / (shift_mask.sum() + 1e-4)

    # Per-token KL penalty to reference policy
    kl_div = (log_probs - ref_log_probs) * shift_mask
    kl_loss = kl_div.sum() / (shift_mask.sum() + 1e-4)

    loss = policy_loss + beta_kl * kl_loss

    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()

    if torch.backends.mps.is_available():
        torch.mps.synchronize()
    elif torch.cuda.is_available():
        torch.cuda.synchronize()

    return {
        "loss": loss.item(),
        "policy_loss": policy_loss.item(),
        "kl": kl_loss.item(),
        "mean_reward": mean_r,
        "mean_format": float(np.mean(formats)),
        "rewards": rewards
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Run 5-step smoke test")
    parser.add_argument("--train", action="store_true", help="Run full GRPO training")
    parser.add_argument("--run_name", type=str, default="b2_rules", help="Run name (b2_rules, b3_warmup_rules, c2_custom, c3_warmup_custom)")
    parser.add_argument("--reward_type", type=str, default="rules", choices=["rules", "custom"], help="Reward function to optimize")
    parser.add_argument("--initial_checkpoint", type=str, default=None, help="Starting checkpoint adapter path (e.g. warmup for B3/C3)")
    parser.add_argument("--resume_from_checkpoint", type=str, default=None, help="Resume GRPO training from adapter directory")
    parser.add_argument("--group_size", type=int, default=8, help="Completions sampled per prompt")
    parser.add_argument("--lr", type=float, default=1e-5, help="Learning rate")
    parser.add_argument("--beta_kl", type=float, default=0.02, help="KL penalty coefficient")
    parser.add_argument("--max_steps", type=int, default=200, help="Total GRPO steps")
    parser.add_argument("--dtype", type=str, default="float32", choices=["float32", "float16", "bfloat16"])
    args = parser.parse_args()

    torch.manual_seed(SEED)
    device = get_device()
    dtype = getattr(torch, args.dtype)
    print(f"GRPO script running on device: {device}, dtype: {dtype}")

    # Load RL train melodies
    with open(f"{PROCESSED_DIR}/melodies.jsonl") as f:
        all_melodies = [json.loads(line) for line in f]
    rl_train_melodies = [m for m in all_melodies if m.get("split") == "rl_train"]
    print(f"Loaded {len(rl_train_melodies)} RL train melodies")

    # Load tokenizer and base model
    tokenizer, base_model = prepare_tokenizer_and_model(device=device, dtype=dtype)

    # Reference model: only load separately if initial_checkpoint is provided
    ref_model = None
    if args.initial_checkpoint:
        ref_tokenizer, ref_model = prepare_tokenizer_and_model(device=device, dtype=dtype)
        ref_model = PeftModel.from_pretrained(ref_model, args.initial_checkpoint)
        ref_model.eval()
        for param in ref_model.parameters():
            param.requires_grad = False

    # Policy model with LoRA
    if args.resume_from_checkpoint:
        print(f"Resuming policy model from {args.resume_from_checkpoint}...")
        policy_model = PeftModel.from_pretrained(base_model, args.resume_from_checkpoint, is_trainable=True)
    elif args.initial_checkpoint:
        print(f"Initializing policy model from warmup checkpoint {args.initial_checkpoint}...")
        policy_model = PeftModel.from_pretrained(base_model, args.initial_checkpoint, is_trainable=True)
    else:
        lora_config = LoraConfig(
            r=32,
            lora_alpha=64,
            target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
            modules_to_save=['embed_tokens', 'lm_head'],
            task_type=TaskType.CAUSAL_LM
        )
        policy_model = get_peft_model(base_model, lora_config)

    policy_model.to(device)
    optimizer = torch.optim.AdamW(policy_model.parameters(), lr=args.lr)

    if args.smoke:
        print(f"\nStarting 5-step GRPO smoke test (group size = {args.group_size})...")
        step_times = []
        mean_rewards = []
        for step in range(5):
            t0 = time.time()
            item = rl_train_melodies[step % len(rl_train_melodies)]
            step_res = grpo_step(
                model=policy_model,
                ref_model=ref_model,
                tokenizer=tokenizer,
                melody_item=item,
                optimizer=optimizer,
                device=device,
                group_size=args.group_size,
                beta_kl=args.beta_kl,
                reward_type=args.reward_type
            )
            dur = time.time() - t0
            step_times.append(dur)
            mean_rewards.append(step_res["mean_reward"])
            print(
                f"  Step {step + 1}/5: mean_reward = {step_res['mean_reward']:.4f}, "
                f"loss = {step_res['loss']:.4f}, time = {dur:.2f}s",
                flush=True
            )

        mean_sec = sum(step_times) / len(step_times)
        peak_mem = get_peak_memory_mb(device)
        print("\n=== GRPO SMOKE TEST RESULTS ===")
        print(f"Mean seconds per step: {mean_sec:.2f} s")
        print(f"Peak memory:           {peak_mem:.2f} MB")
        print(f"Mean smoke reward:     {sum(mean_rewards)/len(mean_rewards):.4f}")
        return


if __name__ == "__main__":
    main()
