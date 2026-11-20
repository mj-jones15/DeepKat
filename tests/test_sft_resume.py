"""SFT checkpoint/resume: an interrupted-then-resumed run must end with the same weights."""
import json
import os

import pytest
import torch
from peft import PeftModel, get_peft_model
from torch.utils.data import DataLoader

from src.config import PROCESSED_DIR, PROJECT_ROOT
from tests.test_grpo import tiny_qwen

MODEL_DIR = os.path.join(PROJECT_ROOT, "models", "Qwen3-0.6B-Base")
pytestmark = pytest.mark.skipif(not os.path.isdir(MODEL_DIR), reason="tokenizer not downloaded")


class Interrupt(Exception):
    pass


class FlakyAdamW(torch.optim.AdamW):
    """Simulates a walltime kill: raises on the 3rd optimizer step."""
    calls = 0

    def step(self, *a, **k):
        FlakyAdamW.calls += 1
        if FlakyAdamW.calls == 3:
            raise Interrupt()
        return super().step(*a, **k)


def _setup(tok, data):
    from src.sft import SFTDataset, collate_fn
    loader = DataLoader(SFTDataset(data, tok), batch_size=2, shuffle=True,
                        collate_fn=lambda b: collate_fn(b, tok.pad_token_id))
    return loader


def test_resume_matches_uninterrupted(tmp_path):
    from transformers import AutoTokenizer
    from src.sft import get_music_tokens, build_lora_config, train_sft

    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    tok.add_tokens(get_music_tokens())
    with open(os.path.join(PROCESSED_DIR, "bach_windows.jsonl")) as f:
        data = [json.loads(next(f)) for _ in range(8)]  # 4 micro-batches -> 2 opt steps/epoch
    cpu = torch.device("cpu")
    kw = dict(grad_accum_steps=2, epochs=2, save_every=1, val_every=1000)

    def fresh():
        m = get_peft_model(tiny_qwen(vocab_size=len(tok), seed=0), build_lora_config(tok))
        return m, torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-2)

    # A: uninterrupted, 4 optimizer steps
    m_a, opt_a = fresh()
    train_sft(m_a, tok, _setup(tok, data), None, opt_a, cpu, output_dir=str(tmp_path / "a"),
              log_dir=str(tmp_path / "log_a"), **kw)

    # B: crash on the 3rd optimizer step (after steps 1-2 were checkpointed), then resume
    m_b, _ = fresh()
    opt_b = FlakyAdamW([p for p in m_b.parameters() if p.requires_grad], lr=1e-2)
    with pytest.raises(Interrupt):
        train_sft(m_b, tok, _setup(tok, data), None, opt_b, cpu, output_dir=str(tmp_path / "b"),
                  log_dir=str(tmp_path / "log_b"), **kw)

    m_c = PeftModel.from_pretrained(tiny_qwen(vocab_size=len(tok), seed=0), str(tmp_path / "b"), is_trainable=True)
    opt_c = torch.optim.AdamW([p for p in m_c.parameters() if p.requires_grad], lr=1e-2)
    train_sft(m_c, tok, _setup(tok, data), None, opt_c, cpu, output_dir=str(tmp_path / "b"),
              log_dir=str(tmp_path / "log_b"), **kw)

    pa = {n: p for n, p in m_a.named_parameters() if p.requires_grad}
    pc = {n: p for n, p in m_c.named_parameters() if p.requires_grad}
    assert pa.keys() == pc.keys()
    for n in pa:
        assert torch.allclose(pa[n], pc[n], atol=1e-6), n
    with open(tmp_path / "log_b" / "log.csv") as f:
        steps = [line.split(",")[0] for line in f][1:]
    assert steps == ["1", "2", "3", "4"]


def test_smoke_runs_on_non_mps_device():
    """run_smoke_test must not touch torch.mps on CPU/CUDA (torch.mps exists on CUDA builds too)."""
    from transformers import AutoTokenizer
    from src.sft import get_music_tokens, build_lora_config, run_smoke_test

    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    tok.add_tokens(get_music_tokens())
    with open(os.path.join(PROCESSED_DIR, "bach_windows.jsonl")) as f:
        data = [json.loads(next(f)) for _ in range(4)]
    m = get_peft_model(tiny_qwen(vocab_size=len(tok), seed=0), build_lora_config(tok))
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-3)
    res = run_smoke_test(m, _setup(tok, data), opt, torch.device("cpu"), num_steps=2)
    assert res["num_steps"] == 2 and res["mean_sec_step"] > 0
