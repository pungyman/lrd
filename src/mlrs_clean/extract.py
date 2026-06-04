from __future__ import annotations
import torch
from torch import Tensor
from transformers import AutoModelForCausalLM, AutoTokenizer

def load_model_and_tokenizer(cfg, device):
    tok = AutoTokenizer.from_pretrained(cfg.model_name)
    tok.padding_side = "left"                                  # last token must be real, not pad
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_name, dtype=cfg.dtype, device_map=device
    ).eval()
    return model, tok

@torch.no_grad()
def extract_last_token_per_layer(model, tok, prompts: list[str], device,
                                 batch_size: int = 16) -> Tensor:
    """Final-token residual stream at every block output (hidden_states[1:]), fp32/CPU.
    Returns (n_prompts, n_layers, d_model). hidden_states[k+1] = output of block k."""
    chunks = []
    for i in range(0, len(prompts), batch_size):
        batch = [
            tok.apply_chat_template([{"role": "user", "content": p}],
                                    tokenize=False, add_generation_prompt=True)
            for p in prompts[i:i + batch_size]
        ]
        enc = tok(batch, return_tensors="pt", padding=True).to(device)
        hs = model(**enc, output_hidden_states=True, use_cache=False).hidden_states
        stacked = torch.stack(hs[1:], dim=0)[:, :, -1, :]      # drop embeddings; last (left-padded) token
        chunks.append(stacked.transpose(0, 1).float().cpu())   # (batch, layers, d)
    return torch.cat(chunks, dim=0)
