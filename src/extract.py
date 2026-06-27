from __future__ import annotations
import json
import os
from pathlib import Path
import torch
from torch import Tensor
from transformers import AutoModelForCausalLM, AutoTokenizer

from config import RESULTS_DIR, get_device
from corpus import _load_records, load_parallel, select_problem_indices

_HF_HTTP_CONFIGURED = False


def _configure_hf_http() -> None:
    """Make huggingface_hub's httpx client verify TLS behind a corporate proxy.

    huggingface_hub 1.x uses httpx, which ignores SSL_CERT_FILE/REQUESTS_CA_BUNDLE.
    Behind a TLS-intercepting proxy this breaks downloads. We prefer `truststore`
    (macOS/Windows native verifier via the system keychain) because OpenSSL 3.x
    rejects some corporate CA certs that lack a keyUsage extension; we fall back to
    a CA-bundle env var otherwise. Rebuilding the client via the factory also resets
    the cached (possibly closed) global client.
    """
    global _HF_HTTP_CONFIGURED
    if _HF_HTTP_CONFIGURED:
        return

    # Xet uses a separate Rust HTTP/TLS stack that bypasses the httpx client and
    # truststore configured below, so it stalls behind a TLS-intercepting proxy.
    # Force the standard HTTPS download path instead. The constant is read at import
    # time, so patch it live too (file_download reads constants.HF_HUB_DISABLE_XET).
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    # A slow corporate proxy can exceed HF's default 10s read timeout on larger
    # files; raise it. These constants are read at import time, so patch live too.
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
    os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "60")
    try:
        import huggingface_hub.constants as _hf_constants

        _hf_constants.HF_HUB_DISABLE_XET = True
        _hf_constants.HF_HUB_DOWNLOAD_TIMEOUT = 120
        _hf_constants.HF_HUB_ETAG_TIMEOUT = 60
    except Exception:
        pass

    verify = None
    try:
        import ssl
        import truststore

        verify = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    except Exception:
        ca = (
            os.environ.get("SSL_CERT_FILE")
            or os.environ.get("REQUESTS_CA_BUNDLE")
            or os.environ.get("CURL_CA_BUNDLE")
        )
        if ca and os.path.exists(ca):
            verify = ca

    if verify is None:
        _HF_HTTP_CONFIGURED = True
        return

    import httpx
    from huggingface_hub.utils import _http

    def factory() -> "httpx.Client":
        return httpx.Client(
            event_hooks={"request": [_http.hf_request_event_hook]},
            follow_redirects=True,
            timeout=None,
            verify=verify,
            trust_env=True,  # keep honoring http(s)_proxy / NO_PROXY
        )

    _http.set_client_factory(factory)  # also calls close_session() -> fresh client
    _HF_HTTP_CONFIGURED = True


def load_model_and_tokenizer(cfg, device):
    _configure_hf_http()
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
    """Where per-language activations for `cfg` are cached.

    The filename encodes the sampling scheme + seed (e.g.
    ``acts_<model>_n512_stratified-s0.pt``) so a stratified cache is never confused with a
    legacy first-n one. `cache_dir` defaults to `config.RESULTS_DIR`; notebooks pass a
    workspace-local dir.
    """
    cache_dir = Path(cache_dir) if cache_dir is not None else RESULTS_DIR
    model = cfg.model_name.split("/")[-1]
    return cache_dir / f"acts_{model}_n{cfg.n_samples}_{cfg.sample}-s{cfg.seed}.pt"


def acts_meta_path(cfg, cache_dir=None) -> Path:
    """Sidecar JSON (chosen problem indices + labels + provenance) for `acts_cache_path`."""
    return acts_cache_path(cfg, cache_dir).with_suffix(".meta.json")


def load_acts_meta(cfg, cache_dir=None) -> dict:
    """Read the sidecar metadata (``indices``, ``labels``, provenance) for a cached run."""
    with open(acts_meta_path(cfg, cache_dir)) as f:
        return json.load(f)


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

    # choose the problems once (stratified by default), reuse for every language, and persist
    # the selection so downstream analyses (splits, the E4 content probe) can recover it
    canonical = _load_records(cfg.langs[0], cfg)
    indices, labels = select_problem_indices(
        canonical, cfg.n_samples, sample=cfg.sample, seed=cfg.seed, strata_keys=cfg.strata_keys
    )
    prompts = load_parallel(
        cfg.langs, n=cfg.n_samples, prompt_key=cfg.prompt_key, cfg=cfg, indices=indices
    )
    acts = {
        lang: extract_last_token_per_layer(model, tok, prompts[lang], device, batch_size)
        for lang in cfg.langs
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(acts, path)
    with open(acts_meta_path(cfg, cache_dir), "w") as f:
        json.dump(
            {
                "model": cfg.model_name,
                "n": cfg.n_samples,
                "sample": cfg.sample,
                "seed": cfg.seed,
                "strata_keys": list(cfg.strata_keys),
                "indices": [int(i) for i in indices],
                "labels": labels,
            },
            f,
        )
    return acts
