"""A1: the model must learn to stop. Qwen's pad token == EOS, so check EOS survives in the labels."""
import json
import os

import pytest

from src.config import PROCESSED_DIR, PROJECT_ROOT

MODEL_DIR = os.path.join(PROJECT_ROOT, "models", "Qwen3-0.6B-Base")
pytestmark = pytest.mark.skipif(not os.path.isdir(MODEL_DIR), reason="model weights not downloaded")


@pytest.fixture(scope="module")
def tok_and_data():
    from transformers import AutoTokenizer
    from src.sft import get_music_tokens
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    tok.add_tokens(get_music_tokens())
    with open(os.path.join(PROCESSED_DIR, "bach_windows.jsonl")) as f:
        data = [json.loads(next(f)) for _ in range(4)]
    return tok, data


def test_pad_is_eos_so_labels_must_be_built_explicitly(tok_and_data):
    tok, _ = tok_and_data
    assert tok.eos_token == "<|endoftext|>"
    # If this ever changes, the masking logic below is still correct, just less critical.
    assert tok.pad_token_id is None or tok.pad_token_id == tok.eos_token_id


def test_eos_in_labels_after_padding(tok_and_data):
    from src.sft import SFTDataset, collate_fn
    tok, data = tok_and_data
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    ds = SFTDataset(data, tok)
    # Make lengths differ so collate actually pads.
    items = [ds[0], {k: v[:-20] for k, v in ds[1].items()}]
    batch = collate_fn(items, pad_id)
    for i, item in enumerate(items):
        n = len(item["input_ids"])
        labels = batch["labels"][i]
        assert labels[n - 1].item() == tok.eos_token_id or i == 1  # item 1 was truncated
        assert (labels[n:] == -100).all()               # padding never trained
        assert (batch["attention_mask"][i, n:] == 0).all()
    # Item 0: exactly one EOS label, at the end of the completion.
    lab0 = batch["labels"][0]
    assert (lab0 == tok.eos_token_id).sum().item() == 1
    # Prompt tokens are masked: the first label is -100.
    assert lab0[0].item() == -100


def test_completion_fits_generation_budget(tok_and_data):
    from src.config import MAX_COMPLETION_TOKENS
    tok, data = tok_and_data
    for ex in data:
        n = len(tok.encode(ex["completion"].strip(), add_special_tokens=False)) + 1  # + EOS
        assert n <= MAX_COMPLETION_TOKENS, n
