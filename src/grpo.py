"""
Compact GRPO loop (PLAN Phase 5 fallback: custom loop instead of TRL GRPOTrainer).

One optimizer step:
  1. pick P prompts; sample G completions per prompt from the current policy
  2. score each completion (rules or custom reward)
  3. advantage = reward standardized within its group of G
  4. loss = -mean_token(advantage * ratio) + beta * mean_token(KL_k3(policy || ref))
We do one gradient step per batch of samples, so the "old" policy equals the current
one and the PPO ratio is exactly 1 (clipping never triggers); this is the same
on-policy setting TRL's GRPOTrainer uses by default (num_iterations=1).
"""
import argparse
import csv
import json
import os
import random
import time
from typing import List, Dict, Tuple, Optional

import numpy as np
import torch
import torch.nn.functional as F
from peft import get_peft_model, PeftModel

from src.config import (
    get_device, PROCESSED_DIR, OUTPUTS_DIR, SEED, MAX_COMPLETION_TOKENS, default_dtype_name
)
from src.sft import prepare_tokenizer_and_model, get_peak_memory_mb, build_lora_config, save_adapter
from src.rewards import rules_reward, custom_reward


# ----------------------------------------------------------------------------
# Pure pieces (unit-tested in tests/test_grpo.py)
# ----------------------------------------------------------------------------

def completion_mask(seqs: torch.Tensor, prompt_len: int, eos_id: int) -> torch.Tensor:
    """
    True for generated tokens up to AND including the first EOS; False for the
    prompt and everything after EOS. Qwen pads with EOS, so "!= pad" would also
    drop the real EOS and the policy would never be credited for stopping.
    """
    gen = seqs[:, prompt_len:]
    is_eos = (gen == eos_id).int()
    # number of EOS tokens strictly before each position
    eos_before = torch.cumsum(is_eos, dim=1) - is_eos
    mask = torch.zeros_like(seqs, dtype=torch.bool)
    mask[:, prompt_len:] = eos_before == 0
    return mask


def group_advantages(rewards: torch.Tensor, group_size: int) -> torch.Tensor:
    """Standardize rewards within each group of G samples of the same prompt."""
    r = rewards.view(-1, group_size)
    adv = (r - r.mean(dim=1, keepdim=True)) / (r.std(dim=1, keepdim=True) + 1e-4)
    return adv.view(-1)


def token_log_probs(model, input_ids: torch.Tensor) -> torch.Tensor:
    """log p(token_t | tokens_<t) for t = 1..L-1. Shape (B, L-1)."""
    logits = model(input_ids).logits[:, :-1, :].float()
    labels = input_ids[:, 1:]
    # logsumexp instead of a full log_softmax tensor: same values, less memory
    return torch.gather(logits, -1, labels.unsqueeze(-1)).squeeze(-1) - torch.logsumexp(logits, dim=-1)


def grpo_loss(
    logp: torch.Tensor,
    old_logp: torch.Tensor,
    ref_logp: torch.Tensor,
    advantages: torch.Tensor,
    mask: torch.Tensor,
    beta: float,
    clip_eps: float,
    n_tokens: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Token-level clipped surrogate + k3 KL, summed over masked tokens and divided by
    n_tokens (the total masked-token count of the whole batch, so per-chunk losses
    add up to the full-batch loss). mask is aligned with logp (i.e. shifted by 1).
    k3 = exp(ref - logp) - (ref - logp) - 1 >= 0; unlike the naive (logp - ref)
    its gradient does not vanish in expectation.
    """
    m = mask.float()
    ratio = torch.exp(logp - old_logp)
    adv = advantages.unsqueeze(-1)
    surrogate = torch.min(ratio * adv, torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * adv)
    policy_loss = -(surrogate * m).sum() / n_tokens
    d = ref_logp - logp
    kl = ((torch.exp(d) - d - 1) * m).sum() / n_tokens
    return policy_loss + beta * kl, policy_loss, kl


# ----------------------------------------------------------------------------
# Sampling, scoring, one step
# ----------------------------------------------------------------------------

def sample_group(model, tokenizer, prompts: List[str], group_size: int,
                 temperature: float, device: torch.device) -> Tuple[torch.Tensor, int]:
    """Sample G completions for each prompt in one batched generate call."""
    enc = [tokenizer.encode(p, add_special_tokens=False) for p in prompts]
    # All prompts share one fixed layout (64 melody tokens + 7 bars), so they have the
    # same length and need no padding (left padding would shift position ids).
    assert len({len(e) for e in enc}) == 1, "prompts differ in token length"
    prompt_len = len(enc[0])
    ids = torch.tensor(enc, device=device).repeat_interleave(group_size, dim=0)
    model.eval()
    with torch.no_grad():
        seqs = model.generate(
            ids, attention_mask=torch.ones_like(ids), max_new_tokens=MAX_COMPLETION_TOKENS,
            do_sample=True, temperature=temperature, top_k=0, top_p=1.0,
            pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
        )
    return seqs, prompt_len


def decode_completions(tokenizer, seqs: torch.Tensor, prompt_len: int) -> Tuple[List[str], List[int], List[bool]]:
    texts, lengths, stopped = [], [], []
    for row in seqs[:, prompt_len:].tolist():
        hit = tokenizer.eos_token_id in row
        if hit:
            row = row[:row.index(tokenizer.eos_token_id)]
        texts.append(tokenizer.decode(row, skip_special_tokens=True).strip())
        lengths.append(len(row))
        stopped.append(hit)
    return texts, lengths, stopped


REWARD_TYPES = {"rules": None, "custom": "v1", "custom_v2": "v2"}  # reward_type -> custom_reward version


def score(melody_tokens: List[str], text: str, reward_type: str) -> Dict:
    if REWARD_TYPES[reward_type]:
        r = custom_reward(melody_tokens, text, version=REWARD_TYPES[reward_type])
        r["scalar"] = r["custom_reward"]  # "reward" in this dict is still r_rules
    else:
        r = rules_reward(melody_tokens, text)
        r["scalar"] = r["reward"]
    return r


def grpo_step(policy, ref_model, tokenizer, items: List[Dict], optimizer, device,
              group_size: int, beta: float, clip_eps: float, temperature: float,
              reward_type: str, chunk_size: int) -> Dict:
    prompts = [it["prompt"].strip() + "\n" for it in items]
    seqs, prompt_len = sample_group(policy, tokenizer, prompts, group_size, temperature, device)
    texts, lengths, stopped = decode_completions(tokenizer, seqs, prompt_len)

    scored = [score(items[i // group_size]["tokens"], t, reward_type) for i, t in enumerate(texts)]
    rewards = torch.tensor([s["scalar"] for s in scored], dtype=torch.float32, device=device)
    adv = group_advantages(rewards, group_size)

    mask = completion_mask(seqs, prompt_len, tokenizer.eos_token_id)[:, 1:]
    n_tokens = mask.sum().clamp(min=1).float()

    # Chunked forward/backward: identical gradient to one big batch, bounded memory.
    policy.train()
    optimizer.zero_grad()
    tot_loss = tot_pl = tot_kl = 0.0
    for k in range(0, seqs.shape[0], chunk_size):
        sl = slice(k, k + chunk_size)
        with torch.no_grad():
            if ref_model is not None:
                ref_logp = token_log_probs(ref_model, seqs[sl])
            else:  # cold start: reference = base model without adapter
                with policy.disable_adapter():
                    ref_logp = token_log_probs(policy, seqs[sl])
        logp = token_log_probs(policy, seqs[sl])
        loss, pl, kl = grpo_loss(logp, logp.detach(), ref_logp, adv[sl], mask[sl], beta, clip_eps, n_tokens)
        loss.backward()
        tot_loss += loss.item(); tot_pl += pl.item(); tot_kl += kl.item()
    grad_norm = torch.nn.utils.clip_grad_norm_([p for p in policy.parameters() if p.requires_grad], 1.0)
    optimizer.step()

    out = {
        "loss": tot_loss, "policy_loss": tot_pl, "kl": tot_kl, "grad_norm": float(grad_norm),
        "mean_reward": rewards.mean().item(),
        "format_valid_rate": float(np.mean([s["is_valid"] for s in scored])),
        "eos_rate": float(np.mean(stopped)),
        "mean_completion_len": float(np.mean(lengths)),
        "samples": [{"id": items[i // group_size]["id"], "reward": s["scalar"], "completion": t}
                    for i, (s, t) in enumerate(zip(scored, texts))],
    }
    for key in ["reward", "format", "range", "parallels", "melody", "r_rhythm", "sync_frac", "r_sync",
                "r_spicy", "r_spicy_v2", "r_repeat"]:
        if key in scored[0]:
            name = "rules_reward" if key == "reward" else key
            out[name] = float(np.mean([s[key] for s in scored]))
    return out


# ----------------------------------------------------------------------------
# Model setup, checkpointing, main loop
# ----------------------------------------------------------------------------

def load_models(args, device, dtype):
    tokenizer, base = prepare_tokenizer_and_model(device=device, dtype=dtype)
    ckpt_dir = os.path.join(OUTPUTS_DIR, "checkpoints", args.run_name)
    resume = os.path.isfile(os.path.join(ckpt_dir, "trainer_state.pt"))

    if resume:
        print(f"Resuming policy from {ckpt_dir}")
        policy = PeftModel.from_pretrained(base, ckpt_dir, is_trainable=True)
    elif args.initial_checkpoint:
        print(f"Policy initialized from {args.initial_checkpoint}")
        policy = PeftModel.from_pretrained(base, args.initial_checkpoint, is_trainable=True)
    else:
        print("Policy initialized from base model with a fresh LoRA adapter (cold start)")
        policy = get_peft_model(base, build_lora_config(tokenizer))
    policy.to(device)

    # KL reference = frozen starting checkpoint (stays fixed across resumes).
    ref_model = None
    if args.initial_checkpoint:
        _, ref_base = prepare_tokenizer_and_model(device=device, dtype=dtype)
        ref_model = PeftModel.from_pretrained(ref_base, args.initial_checkpoint).to(device).eval()
        for p in ref_model.parameters():
            p.requires_grad = False
    return tokenizer, policy, ref_model, ckpt_dir, resume


def prompt_schedule(n_items: int, step: int, per_step: int) -> List[int]:
    """Deterministic, epoch-wise shuffled prompt order (so resume continues the same order)."""
    idx = []
    for j in range(step * per_step, (step + 1) * per_step):
        epoch, pos = divmod(j, n_items)
        perm = list(range(n_items))
        random.Random(SEED + epoch).shuffle(perm)
        idx.append(perm[pos])
    return idx


def restore_trainer_state(path: str, optimizer, device: torch.device) -> int:
    """Restore optimizer + RNG state from trainer_state.pt; returns the step to resume at.
    Loaded on CPU: torch.set_rng_state needs a CPU ByteTensor (map_location=cuda broke resume),
    and optimizer.load_state_dict moves its tensors to the parameters' device itself."""
    state = torch.load(path, map_location="cpu", weights_only=False)
    optimizer.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["torch_rng"])
    if device.type == "cuda" and state.get("cuda_rng") is not None:
        torch.cuda.set_rng_state(state["cuda_rng"])
    return state["step"]


LOG_FIELDS = ["step", "seed", "mean_reward", "rules_reward", "format", "range", "parallels", "melody",
              "r_rhythm", "sync_frac", "r_sync", "r_spicy", "r_spicy_v2", "r_repeat", "format_valid_rate", "eos_rate", "mean_completion_len",
              "kl", "loss", "policy_loss", "grad_norm", "sec_per_step"]


def upgrade_log(path: str):
    """Rewrite a log.csv written with older LOG_FIELDS under the current header (new columns blank),
    so rows appended after a resume line up with the header."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
        f.seek(0)
        header = f.readline().strip().split(",")
    if header == LOG_FIELDS:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, LOG_FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"Upgraded {path} to the current log columns")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Run 5 steps, print timing/memory/reward, save nothing")
    parser.add_argument("--train", action="store_true", help="Run GRPO training")
    parser.add_argument("--run_name", type=str, default="b2_rules")
    parser.add_argument("--reward_type", type=str, default="rules", choices=list(REWARD_TYPES),
                        help="rules | custom (PLAN 5.2 v1) | custom_v2 (banded syncopation + suspensions)")
    parser.add_argument("--initial_checkpoint", type=str, default=None,
                        help="Starting adapter (sft_bach for B2/C2, warmup for B3/C3); also the KL reference")
    parser.add_argument("--group_size", type=int, default=8)
    parser.add_argument("--prompts_per_step", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--beta_kl", type=float, default=0.02)
    parser.add_argument("--clip_eps", type=float, default=0.2)
    parser.add_argument("--max_steps", type=int, default=200)
    parser.add_argument("--save_every", type=int, default=25)
    parser.add_argument("--snapshot_every", type=int, default=50,
                        help="Keep a frozen adapter copy every N steps (checkpoints/<run>/snapshots/step_N) "
                             "so held-out metrics can be evaluated over training")
    parser.add_argument("--chunk_size", type=int, default=8, help="Sequences per forward/backward chunk")
    parser.add_argument("--dtype", type=str, default=default_dtype_name(), choices=["float32", "float16", "bfloat16"])
    args = parser.parse_args()
    if args.smoke == args.train:
        parser.error("pass exactly one of --smoke or --train")

    torch.manual_seed(SEED)
    random.seed(SEED)
    device = get_device()
    dtype = getattr(torch, args.dtype)
    print(f"GRPO on {device}, dtype {dtype}, seed {SEED}, args {vars(args)}")

    with open(f"{PROCESSED_DIR}/melodies.jsonl") as f:
        items = [m for m in map(json.loads, f) if m.get("split") == "rl_train"]
    print(f"Loaded {len(items)} rl_train melodies")

    tokenizer, policy, ref_model, ckpt_dir, resume = load_models(args, device, dtype)
    optimizer = torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad], lr=args.lr)

    start_step = 0
    if args.train and resume:
        start_step = restore_trainer_state(os.path.join(ckpt_dir, "trainer_state.pt"), optimizer, device)
        print(f"Resumed at step {start_step}")

    n_steps = 5 if args.smoke else args.max_steps
    log_dir = os.path.join(OUTPUTS_DIR, args.run_name)
    log_path = os.path.join(log_dir, "log.csv")
    if args.train:
        os.makedirs(log_dir, exist_ok=True)
        if resume and os.path.exists(log_path):
            upgrade_log(log_path)
        else:
            with open(log_path, "w", newline="") as f:
                csv.DictWriter(f, LOG_FIELDS).writeheader()
    sample_steps = {1, max(1, n_steps // 2), n_steps}  # early / mid / late raw samples

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    times, rewards = [], []
    for step in range(start_step, n_steps):
        t0 = time.time()
        batch = [items[i] for i in prompt_schedule(len(items), step, args.prompts_per_step)]
        res = grpo_step(policy, ref_model, tokenizer, batch, optimizer, device, args.group_size,
                        args.beta_kl, args.clip_eps, args.temperature, args.reward_type, args.chunk_size)
        if device.type == "cuda":
            torch.cuda.synchronize()
        dur = time.time() - t0
        times.append(dur); rewards.append(res["mean_reward"])
        print(f"step {step + 1}/{n_steps}  reward {res['mean_reward']:.4f}  valid {res['format_valid_rate']:.2f}  "
              f"eos {res['eos_rate']:.2f}  len {res['mean_completion_len']:.0f}  kl {res['kl']:.4f}  "
              f"loss {res['loss']:.4f}  {dur:.1f}s", flush=True)

        if args.train:
            row = {k: res.get(k, "") for k in LOG_FIELDS}
            row.update(step=step + 1, seed=SEED, sec_per_step=round(dur, 2))
            with open(log_path, "a", newline="") as f:
                csv.DictWriter(f, LOG_FIELDS).writerow(row)
            if step + 1 in sample_steps:
                with open(os.path.join(log_dir, f"samples_step{step + 1}.jsonl"), "w") as f:
                    for s in res["samples"]:
                        f.write(json.dumps(s) + "\n")
            if (step + 1) % args.save_every == 0 or step + 1 == n_steps:
                save_adapter(policy, tokenizer, ckpt_dir)
                torch.save({"optimizer": optimizer.state_dict(), "step": step + 1, "args": vars(args),
                            "torch_rng": torch.get_rng_state(),
                            "cuda_rng": torch.cuda.get_rng_state() if device.type == "cuda" else None},
                           os.path.join(ckpt_dir, "trainer_state.pt"))
                print(f"  checkpoint saved at step {step + 1} -> {ckpt_dir}")
            if (step + 1) % args.snapshot_every == 0:
                save_adapter(policy, tokenizer, os.path.join(ckpt_dir, "snapshots", f"step_{step + 1}"))

    if times:
        print("\n=== GRPO SUMMARY ===")
        print(f"Steps run:             {len(times)} (G={args.group_size}, prompts/step={args.prompts_per_step})")
        print(f"Mean seconds per step: {np.mean(times):.2f} s")
        print(f"Peak memory:           {get_peak_memory_mb(device):.0f} MB")
        print(f"Mean reward:           {np.mean(rewards):.4f}")


if __name__ == "__main__":
    main()
