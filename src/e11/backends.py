"""Forward engines for E11. Each loads the base model once and swaps edited tensors in place.

`set_tensors({name: float32 array})` writes full replacement tensors (base + active deltas) for
every tensor whose edit state changed, and `restore(names)` writes the base back, so committing or
reverting an edit never reloads the model. Names and shapes are HF's.

- `MlxBackend`  — Apple silicon (the Mac). Measured on Qwen2.5-3B bf16, 8-shot Telugu MGSM, 4096
                  cap, batch 16: ~183 tok/s aggregate, 64 problems in ~9 min, 18.9 GB peak. Batch 32
                  ran out of Metal memory on 24 GB.
- `VllmBackend` — a CUDA box. Reuses `vllm_backend.resolve_inner_model` and the model class's own
                  `load_weights`, which maps HF names onto vLLM's fused `qkv_proj` / `gate_up_proj`.
                  Edit read-back validated on Neysa (Phase 1, 26/26); `scripts/e11_gpu_check.py`
                  is the pre-flight to run on any new box.

Decoding (decided on Neysa, 2026-11): sampled, temperature 0.7, top_p 0.8, top_k 20, no repetition
penalty, with one fixed seed per problem (`Harness.item_seeds`), so the same problem draws the same
random numbers on every pass. vLLM honours a seed per request. MLX's batched generator has one
global RNG, so on the Mac the pass is seeded once (with the first problem's seed): reproducible
pass to pass, but not per item. The Mac is for pilots; counted runs use vLLM.

Both return, per prompt, the decoded text and generated token ids. Activations (residual stream,
and optionally attention probabilities) are read with a manual layer loop over the engine's own
modules (MLX) or a HF eager-attention copy kept in sync with the edits (GPU).
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def chat_wrap(tok, prompts: list[str]) -> list[str]:
    from corpus import build_chat_inputs
    return build_chat_inputs(tok, prompts, enable_thinking=False)


class MlxBackend:
    engine = "mlx"

    def __init__(self, model_dir: str, *, batch: int = 16):
        from mlx_lm import load
        self.model, self.tok = load(model_dir)
        self.batch = batch
        self._names = {k for k, _ in _flat_params(self.model)}

    def set_tensors(self, tensors: dict[str, np.ndarray]) -> None:
        import mlx.core as mx
        missing = [n for n in tensors if n not in self._names]
        if missing:
            raise KeyError(f"engine has no parameter(s) {missing[:3]} (tied embeddings have no lm_head)")
        self.model.load_weights([(n, mx.array(v).astype(mx.bfloat16)) for n, v in tensors.items()],
                                strict=False)
        mx.eval(self.model.parameters())

    def generate(self, prompts: list[str], *, max_tokens: int, temperature: float = 0.0,
                 top_p: float = 1.0, top_k: int = 0, seeds: list[int] | None = None) -> list[dict]:
        import mlx.core as mx
        from mlx_lm.generate import batch_generate
        from mlx_lm.sample_utils import make_sampler
        mx.random.seed(seeds[0] if seeds else 0)
        ids = [self.tok.encode(p, add_special_tokens=False) for p in chat_wrap(self.tok, prompts)]
        sampler = make_sampler(temp=temperature, top_p=top_p if top_p < 1.0 else 0.0, top_k=top_k)
        r = batch_generate(self.model, self.tok, ids, max_tokens=max_tokens, return_token_ids=True,
                           completion_batch_size=self.batch, sampler=sampler)
        return [{"text": t, "token_ids": list(tid), "prompt_tokens": len(p)}
                for t, tid, p in zip(r.texts, r.token_ids, ids)]

    def activations(self, texts: list[str], layers: list[int], attention: bool = False) -> list[dict]:
        """Per text: `resid[l]` = raw output of block l (the residual stream after it; equal to HF's
        `hidden_states[l+1]` except at the last layer, where HF applies the final norm), and, if
        `attention`, `attn[l]` = that block's attention probabilities [heads, query, key].

        MLX's attention runs a fused kernel that never materialises the probabilities, so they are
        recomputed here from the block's own q/k projections and RoPE (`_mlx_attn_probs`); checked
        against HF eager attention (`tests/test_e11.py`). Raw text, no chat template.
        """
        import mlx.core as mx
        from mlx_lm.models.base import create_attention_mask
        inner = self.model.model
        out = []
        for t in texts:
            ids = mx.array(self.tok.encode(t))[None]
            h = inner.embed_tokens(ids)
            mask = create_attention_mask(h, None)
            got = {"resid": {}, "attn": {}}
            for i, layer in enumerate(inner.layers):
                if attention and i in layers:
                    got["attn"][i] = _mlx_attn_probs(layer, h)
                h = layer(h, mask, None)
                if i in layers:
                    got["resid"][i] = np.array(h[0].astype(mx.float32))
            out.append(got)
        return out


def _mlx_attn_probs(layer, h) -> np.ndarray:
    """Attention probabilities of one MLX Qwen2 block for input residual `h` [1, L, d]: [heads, L, L]."""
    import mlx.core as mx
    a = layer.self_attn
    x = layer.input_layernorm(h)
    B, L, _ = x.shape
    q = a.q_proj(x).reshape(B, L, a.n_heads, -1).transpose(0, 2, 1, 3)
    k = a.k_proj(x).reshape(B, L, a.n_kv_heads, -1).transpose(0, 2, 1, 3)
    q, k = a.rope(q), a.rope(k)
    k = mx.repeat(k, a.n_heads // a.n_kv_heads, axis=1)          # grouped-query: share kv heads
    s = (q.astype(mx.float32) @ k.astype(mx.float32).transpose(0, 1, 3, 2)) * a.scale
    causal = mx.triu(mx.full((L, L), -mx.inf, dtype=mx.float32), k=1)
    return np.array(mx.softmax(s + causal, axis=-1)[0])


def _flat_params(model):
    from mlx.utils import tree_flatten
    return tree_flatten(model.parameters())


class VllmBackend:
    engine = "vllm"

    def __init__(self, model_dir: str, *, max_model_len: int = 8192, gpu_memory_utilization: float = 0.5,
                 hf_activations: bool = True):
        # Each found by a crash on Neysa (E11_status.md). setdefault, so a job can still override.
        # No FlashInfer sampler: it JIT-compiles and needs ninja/nvcc, absent on most boxes (job 356).
        os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
        # In-process engine core: `resolve_inner_model` and `load_weights` must reach the real module.
        os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
        # vLLM's start-up logging is kept off stdout by `server.main` (stdout is the MCP channel).
        from vllm import LLM
        from vllm_backend import resolve_inner_model
        self.llm = LLM(model=model_dir, dtype="bfloat16", max_model_len=max_model_len,
                       gpu_memory_utilization=gpu_memory_utilization, enforce_eager=True,
                       enable_prefix_caching=True)
        self.tok = self.llm.get_tokenizer()
        self._inner = resolve_inner_model(self.llm)
        self._hf = None
        self._hf_dir = model_dir if hf_activations else None
        self._pending: dict[str, np.ndarray] = {}

    def set_tensors(self, tensors: dict[str, np.ndarray]) -> None:
        import torch
        self._inner.load_weights([(n, torch.from_numpy(np.ascontiguousarray(v)).to(torch.bfloat16))
                                  for n, v in tensors.items()])
        if self._hf is not None:
            self._hf_set(tensors)
        else:
            self._pending.update(tensors)
        # Edited weights invalidate cached prefixes computed under the old weights.
        try:
            self.llm.reset_prefix_cache()
        except Exception:
            pass

    def generate(self, prompts: list[str], *, max_tokens: int, temperature: float = 0.0,
                 top_p: float = 1.0, top_k: int = 0, seeds: list[int] | None = None) -> list[dict]:
        from vllm import SamplingParams
        # Job 361: with prefix caching on, two unedited passes agreed on 16% of completions; cleared
        # before every pass (job 362: 100%). Also cleared on every weight change in `set_tensors`.
        self.llm.reset_prefix_cache()
        seeds = seeds or [0] * len(prompts)
        kw = {"top_k": top_k} if top_k > 0 else {}
        sps = [SamplingParams(max_tokens=max_tokens, temperature=temperature, top_p=top_p,
                              repetition_penalty=1.0, seed=sd, **kw) for sd in seeds]
        outs = self.llm.generate(chat_wrap(self.tok, prompts), sps, use_tqdm=False)
        return [{"text": o.outputs[0].text, "token_ids": list(o.outputs[0].token_ids),
                 "prompt_tokens": len(o.prompt_token_ids)} for o in outs]

    def _hf_set(self, tensors):
        import torch
        params = dict(self._hf.named_parameters())
        with torch.no_grad():
            for n, v in tensors.items():
                params[n].copy_(torch.from_numpy(v).to(params[n].dtype))

    def activations(self, texts: list[str], layers: list[int], attention: bool = False) -> list[dict]:
        """Same contract as `MlxBackend.activations`, from a HF copy of the model kept in sync with
        every edit.

        Attention probabilities are recomputed in fp32 from each block's input (`_hf_attn_probs`),
        not taken from HF's eager attention: eager rounds the q.k scores to bf16 before the softmax,
        and Qwen's large k-projection bias makes layer-0 scores big enough that this moves
        probabilities by up to 0.94 (measured on Qwen2.5-1.5B). The fp32 route is what the MLX side
        does and what a fused attention kernel effectively computes, and it costs memory only for
        the layers asked for, where `output_attentions` materialises every layer."""
        import torch
        from transformers import AutoModelForCausalLM
        if self._hf is None:
            self._hf = AutoModelForCausalLM.from_pretrained(
                self._hf_dir, dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()
            if self._pending:
                self._hf_set(self._pending)
                self._pending = {}
        # Block outputs via hooks, not `hidden_states`: HF applies the final norm to the LAST entry of
        # `hidden_states`, so reading it there would hand the agent a normed state for the last layer
        # and a raw one everywhere else, and disagree with the MLX engine (measured: 1.2-3.0 relative
        # error at layer 27 of Qwen2.5-1.5B, against 0.2% with hooks).
        cap: dict[int, object] = {}
        blocks = self._hf.model.layers
        hooks = [blocks[l].register_forward_hook(
            lambda m, i, o, l=l: cap.__setitem__(l, o[0] if isinstance(o, tuple) else o)) for l in layers]
        out = []
        try:
            with torch.no_grad():
                for t in texts:
                    ids = self.tok(t, return_tensors="pt").input_ids.to(self._hf.device)
                    # hidden_states[l] is block l's INPUT for every l (only the final entry is normed)
                    o = self._hf(ids, output_hidden_states=attention)
                    got = {"resid": {l: cap[l][0].float().cpu().numpy() for l in layers}, "attn": {}}
                    if attention:
                        got["attn"] = {l: _hf_attn_probs(self._hf, l, o.hidden_states[l]) for l in layers}
                    out.append(got)
        finally:
            for h in hooks:
                h.remove()
        return out


def _hf_attn_probs(hf, layer: int, h_in) -> np.ndarray:
    """Attention probabilities of one HF Qwen2 block from its input residual `h_in` [1, L, d]:
    [heads, L, L], scores in fp32. Mirrors `_mlx_attn_probs`."""
    import torch
    from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb
    blk, c = hf.model.layers[layer], hf.config
    a = blk.self_attn
    nh, nkv = c.num_attention_heads, c.num_key_value_heads
    hd = getattr(c, "head_dim", None) or c.hidden_size // nh
    x = blk.input_layernorm(h_in)
    L = x.shape[1]
    q = a.q_proj(x).view(1, L, nh, hd).transpose(1, 2)
    k = a.k_proj(x).view(1, L, nkv, hd).transpose(1, 2)
    cos, sin = hf.model.rotary_emb(x, torch.arange(L, device=x.device)[None])
    q, k = apply_rotary_pos_emb(q, k, cos, sin)
    k = k.repeat_interleave(nh // nkv, dim=1)                   # grouped-query: share kv heads
    s = (q.float() @ k.float().transpose(-1, -2)) * hd ** -0.5
    s = s + torch.triu(torch.full((L, L), float("-inf"), device=x.device), diagonal=1)
    return torch.softmax(s, dim=-1)[0].cpu().numpy()


def make_backend(engine: str, model_dir: str, **kw):
    if engine == "mlx":
        return MlxBackend(model_dir, **kw)
    if engine == "vllm":
        return VllmBackend(model_dir, **kw)
    raise ValueError(f"engine is 'mlx' or 'vllm', got {engine!r}")


def resolve_model_dir(model: str) -> str:
    """HF id -> local snapshot dir (offline-first; downloads only if not cached)."""
    p = Path(model)
    if p.is_dir():
        return str(p)
    from huggingface_hub import snapshot_download
    try:
        return snapshot_download(model, local_files_only=True)
    except Exception:
        return snapshot_download(model)


class Timer:
    def __enter__(self):
        self.t = time.time()
        return self

    def __exit__(self, *a):
        self.s = time.time() - self.t
