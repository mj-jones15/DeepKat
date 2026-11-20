"""A2: adapter with trainable_token_indices must reload exactly and keep embed/lm_head tied."""
import os

import pytest
import torch

from src.config import PROJECT_ROOT

MODEL_DIR = os.path.join(PROJECT_ROOT, "models", "Qwen3-0.6B-Base")
pytestmark = pytest.mark.skipif(not os.path.isdir(MODEL_DIR), reason="model weights not downloaded")


def test_adapter_save_reload_exact_and_tied(tmp_path):
    from peft import PeftModel, get_peft_model
    from src.sft import prepare_tokenizer_and_model, build_lora_config, save_adapter, get_music_tokens

    cpu = torch.device("cpu")
    torch.manual_seed(0)
    tok, model = prepare_tokenizer_and_model(MODEL_DIR, device=cpu)
    model = get_peft_model(model, build_lora_config(tok))

    # Only LoRA weights and the music-token rows are trainable.
    trainable = {n: p.numel() for n, p in model.named_parameters() if p.requires_grad}
    assert all("lora_" in n or "trainable_tokens" in n for n in trainable), list(trainable)[:5]
    assert sum(trainable.values()) < 25_000_000

    # Simulate training.
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad:
                p.add_(torch.randn_like(p) * 0.02)

    music_ids = tok.convert_tokens_to_ids(get_music_tokens())
    x = torch.tensor([tok.encode("MELODY\nC5\n_\n|\nHARMONY\nC5 G4 E4 C3\n_ _ _ _\n", add_special_tokens=False)])
    model.eval()
    with torch.no_grad():
        logits_before = model(x).logits
        # Tied: the output score of token t is <hidden, embedding row t>, using the *trained* rows.
        h = model(x, output_hidden_states=True).hidden_states[-1][0, -1]
        emb = model.get_input_embeddings()(torch.tensor(music_ids))
        assert torch.allclose(logits_before[0, -1, music_ids], emb @ h, atol=1e-3)

    save_adapter(model, tok, str(tmp_path))
    size_mb = sum(f.stat().st_size for f in tmp_path.glob("*.safetensors")) / 1e6
    assert size_mb < 200, size_mb  # no full embedding matrix in the file

    _, fresh = prepare_tokenizer_and_model(MODEL_DIR, device=cpu)
    fresh = PeftModel.from_pretrained(fresh, str(tmp_path))
    fresh.eval()
    with torch.no_grad():
        logits_after = fresh(x).logits
    assert (logits_before - logits_after).abs().max().item() < 1e-5
