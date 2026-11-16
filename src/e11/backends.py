"""Forward engines for E11. Each loads the base model once and swaps edited tensors in place.

`set_tensors({name: float32 array})` writes full replacement tensors (base + active deltas) for
every tensor whose edit state changed, and `restore(names)` writes the base back, so committing or
reverting an edit never reloads the model. Names and shapes are HF's.

- `MlxBackend`  — Apple silicon (the Mac). Measured on Qwen2.5-3B bf16, 8-shot Telugu MGSM, 4096
                  cap, batch 16: ~183 tok/s aggregate, 64 problems in ~9 min, 18.9 GB peak. Batch 32
                  ran out of Metal memory on 24 GB.
- `VllmBackend` — a CUDA box. Reuses `vllm_backend.resolve_inner_model` and the model class's own
                  `load_weights`, which maps HF names onto vLLM's fused `qkv_proj` / `gate_up_proj`.
                  **Not yet validated**: Phase 1's positive control (a known edit through
                  `commit_edit` reproduces its measured effect) is the gate before trusting it.

Both return, per prompt, the decoded text and generated token ids. Activations (residual stream,
and optionally attention probabilities) are read with a manual layer loop over the engine's own
modules (MLX) or a HF eager-attention copy kept in sync with the edits (GPU).
"""
from __future__ import annotations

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
                 seed: int = 0) -> list[dict]:
        import mlx.core as mx
        from mlx_lm.generate import batch_generate
        from mlx_lm.sample_utils import make_sampler
        mx.random.seed(seed)
        ids = [self.tok.encode(p, add_special_tokens=False) for p in chat_wrap(self.tok, prompts)]
        r = batch_generate(self.model, self.tok, ids, max_tokens=max_tokens, return_token_ids=True,
                           completion_batch_size=self.batch, sampler=make_sampler(temp=temperature))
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

    def __init__(self, model_dir: str, *, max_model_len: int = 8192, gpu_memory_utilization: float = 0.6,
                 hf_activations: bool = True):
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
                 seed: int = 0) -> list[dict]:
        from vllm import SamplingParams
        sp = SamplingParams(max_tokens=max_tokens, temperature=temperature, seed=seed)
        outs = self.llm.generate(chat_wrap(self.tok, prompts), sp, use_tqdm=False)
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
        every edit. Eager attention, so the probabilities can be returned (SDPA cannot)."""
        import torch
        from transformers import AutoModelForCausalLM
        if self._hf is None:
            self._hf = AutoModelForCausalLM.from_pretrained(
                self._hf_dir, torch_dtype=torch.bfloat16, attn_implementation="eager").cuda().eval()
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
                    ids = self.tok(t, return_tensors="pt").input_ids.cuda()
                    o = self._hf(ids, output_attentions=attention)
                    got = {"resid": {l: cap[l][0].float().cpu().numpy() for l in layers}, "attn": {}}
                    if attention:
                        got["attn"] = {l: o.attentions[l][0].float().cpu().numpy() for l in layers}
                    out.append(got)
        finally:
            for h in hooks:
                h.remove()
        return out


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
