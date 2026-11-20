"""A3: unit tests for the custom GRPO loop (src/grpo.py), on a tiny random Qwen3."""
import os

import pytest
import torch
from peft import LoraConfig, get_peft_model

from src.config import PROJECT_ROOT
from src.grpo import completion_mask, group_advantages, grpo_loss, token_log_probs

EOS = 9


def tiny_qwen(vocab_size=32, seed=0):
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(seed)
    cfg = Qwen3Config(vocab_size=vocab_size, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=8, tie_word_embeddings=True,
                      max_position_embeddings=1024)
    return Qwen3ForCausalLM(cfg)


def tiny_peft(vocab_size=32, token_ids=(3, 4, 5)):
    cfg = LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj", "down_proj"],
                     trainable_token_indices={"embed_tokens": list(token_ids)}, task_type="CAUSAL_LM")
    return get_peft_model(tiny_qwen(vocab_size), cfg)


def test_completion_mask_keeps_first_eos_and_drops_padding():
    # prompt_len 2 | generated: 5 6 EOS EOS(pad) EOS(pad)   and   5 6 7 8 8 (never stopped)
    seqs = torch.tensor([[1, 2, 5, 6, EOS, EOS, EOS],
                         [1, 2, 5, 6, 7, 8, 8]])
    m = completion_mask(seqs, prompt_len=2, eos_id=EOS)
    assert m[0].tolist() == [False, False, True, True, True, False, False]
    assert m[1].tolist() == [False, False, True, True, True, True, True]


def test_equal_rewards_give_zero_advantage_and_zero_loss():
    adv = group_advantages(torch.tensor([0.7, 0.7, 0.7, 0.7, 0.1, 0.9, 0.5, 0.5]), group_size=4)
    assert torch.all(adv[:4] == 0)
    assert abs(adv[4:].mean().item()) < 1e-6
    logp = torch.randn(4, 6)
    loss, pl, kl = grpo_loss(logp, logp, logp, adv[:4], torch.ones(4, 6, dtype=torch.bool), 0.02, 0.2, 24.0)
    assert loss.item() == 0.0 and pl.item() == 0.0 and kl.item() == 0.0


def test_kl_zero_at_init_and_positive_after_drift():
    policy = tiny_qwen(seed=0)
    ref = tiny_qwen(seed=0)  # identical weights
    ids = torch.randint(0, 32, (2, 10))
    lp, rp = token_log_probs(policy, ids), token_log_probs(ref, ids)
    mask = torch.ones_like(lp, dtype=torch.bool)
    _, _, kl = grpo_loss(lp, lp, rp, torch.zeros(2), mask, 0.02, 0.2, mask.sum().float())
    assert abs(kl.item()) < 1e-6
    _, _, kl2 = grpo_loss(lp + 0.3 * torch.randn_like(lp), lp, rp, torch.zeros(2), mask, 0.02, 0.2, mask.sum().float())
    assert kl2.item() > 0


def test_masked_positions_do_not_affect_loss():
    torch.manual_seed(1)
    lp, ref = torch.randn(2, 8), torch.randn(2, 8)
    adv = torch.tensor([1.0, -1.0])
    mask = torch.zeros(2, 8, dtype=torch.bool)
    mask[:, 3:6] = True
    base, _, _ = grpo_loss(lp, lp.detach(), ref, adv, mask, 0.02, 0.2, mask.sum().float())
    lp2 = lp.clone()
    lp2[~mask] += 100.0  # garbage at prompt / post-EOS positions
    ref2 = ref.clone()
    ref2[~mask] -= 50.0
    other, _, _ = grpo_loss(lp2, lp2.detach(), ref2, adv, mask, 0.02, 0.2, mask.sum().float())
    assert torch.allclose(base, other)


def test_chunked_loss_equals_full_batch():
    torch.manual_seed(2)
    lp, ref = torch.randn(4, 5), torch.randn(4, 5)
    adv = torch.randn(4)
    mask = torch.rand(4, 5) > 0.3
    n = mask.sum().float()
    full, _, _ = grpo_loss(lp, lp, ref, adv, mask, 0.05, 0.2, n)
    parts = sum(grpo_loss(lp[k:k + 2], lp[k:k + 2], ref[k:k + 2], adv[k:k + 2], mask[k:k + 2], 0.05, 0.2, n)[0]
                for k in (0, 2))
    assert torch.allclose(full, parts, atol=1e-6)


def test_gradients_reach_only_lora_and_new_token_rows():
    model = tiny_peft()
    ids = torch.randint(0, 32, (4, 12))
    with torch.no_grad():
        ref = token_log_probs(model, ids)
    lp = token_log_probs(model, ids)
    mask = torch.ones_like(lp, dtype=torch.bool)
    adv = torch.tensor([1.0, -1.0, 0.5, -0.5])
    loss, _, _ = grpo_loss(lp, lp.detach(), ref, adv, mask, 0.02, 0.2, mask.sum().float())
    loss.backward()
    got_grad = []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            assert p.grad is None, f"frozen param got a gradient: {n}"
        else:
            assert "lora_" in n or "trainable_tokens" in n, n
            if p.grad is not None and p.grad.abs().sum() > 0:
                got_grad.append(n)
    assert any("lora_B" in n for n in got_grad)
    assert any("trainable_tokens" in n for n in got_grad)


MODEL_DIR = os.path.join(PROJECT_ROOT, "models", "Qwen3-0.6B-Base")


@pytest.mark.skipif(not os.path.isdir(MODEL_DIR), reason="tokenizer not downloaded")
def test_grpo_step_end_to_end_tiny_model():
    """Real tokenizer + data + rewards, tiny random model: one full step runs and updates weights."""
    import json
    from transformers import AutoTokenizer
    from src.config import PROCESSED_DIR
    from src.sft import get_music_tokens, build_lora_config
    from src.grpo import grpo_step

    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    tok.add_tokens(get_music_tokens())
    model = get_peft_model(tiny_qwen(vocab_size=len(tok)), build_lora_config(tok))
    with open(os.path.join(PROCESSED_DIR, "melodies.jsonl")) as f:
        item = json.loads(next(f))
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    before = {n: p.detach().clone() for n, p in model.named_parameters() if "lora_B" in n}
    torch.manual_seed(0)
    res = grpo_step(model, None, tok, [item], opt, torch.device("cpu"), group_size=2, beta=0.02,
                    clip_eps=0.2, temperature=1.0, reward_type="rules", chunk_size=1)
    assert len(res["samples"]) == 2
    assert 0.0 <= res["mean_reward"] <= 1.0
    assert res["kl"] >= 0.0
    # Random model -> rewards almost surely equal (0) -> zero advantage; the step must still run.
    changed = any(not torch.equal(before[n], p) for n, p in model.named_parameters() if n in before)
    assert changed or res["policy_loss"] == 0.0
