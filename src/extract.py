from __future__ import annotations
from pathlib import Path
import torch
from torch import Tensor
from transformers import AutoModelForCausalLM, AutoTokenizer

from config import RESULTS_DIR, get_device
from corpus import load_parallel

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


def acts_cache_path(cfg, cache_dir=None) -> Path:
    """Where per-language activations for `cfg` are cached (mirrors the notebook convention).

    `cache_dir` defaults to `config.RESULTS_DIR`; notebooks pass a workspace-local dir.
    """
    cache_dir = Path(cache_dir) if cache_dir is not None else RESULTS_DIR
    return cache_dir / f"acts_{cfg.model_name.split('/')[-1]}_n{cfg.n_samples}.pt"


def load_or_extract_acts(cfg, device=None, batch_size: int = 16,
                         force: bool = False, cache_dir=None) -> dict[str, Tensor]:
    """Per-language final-token activations `{lang: (n, n_layers, d)}`, cached on disk.

    Loads `acts_cache_path(cfg, cache_dir)` if it exists (and not `force`); otherwise loads the
    model, extracts for every language in `cfg.langs` over the first `cfg.n_samples` parallel
    prompts, caches the dict, and returns it. The model pass is the only non-CPU work in
    E3 / E4 Phase 0.
    """
    path = acts_cache_path(cfg, cache_dir)
    if path.exists() and not force:
        return torch.load(path, weights_only=True)
    device = device or get_device()
    model, tok = load_model_and_tokenizer(cfg, device)
    prompts = load_parallel(cfg.langs, n=cfg.n_samples, prompt_key=cfg.prompt_key)
    acts = {
        lang: extract_last_token_per_layer(model, tok, prompts[lang], device, batch_size)
        for lang in cfg.langs
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(acts, path)
    return acts
