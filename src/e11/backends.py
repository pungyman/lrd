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

Qwen3.5 (the math task, `math_task`) is a vision-language checkpoint whose text model lives under
`model.language_model` and mixes linear-attention blocks (Gated DeltaNet) with one softmax-attention
block in four. vLLM serves it from the same HF names (its loader maps them); the HF copy is the
checkpoint's own class, so its parameter names are the checkpoint's; attention probabilities exist
only for the softmax blocks (`attention_layers`). Only the vLLM engine runs it; MLX is Qwen2-only.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def chat_wrap(tok, prompts: list[str], thinking: bool = False) -> list[str]:
    from corpus import build_chat_inputs
    return build_chat_inputs(tok, prompts, enable_thinking=thinking)


def text_config(cfg: dict) -> dict:
    """The language model's config: nested under `text_config` in vision-language checkpoints."""
    return cfg.get("text_config", cfg)


def attention_layers(cfg: dict) -> list[int]:
    """Blocks with softmax attention (all of them, except in hybrids such as Qwen3.5)."""
    tc = text_config(cfg)
    types = tc.get("layer_types")
    return ([i for i, t in enumerate(types) if t == "full_attention"] if types
            else list(range(tc["num_hidden_layers"])))


def hf_text_model(hf):
    """The decoder stack (`.layers`, `.norm`, `.rotary_emb`) of a HF model, plain or vision-language."""
    m = hf.model
    return getattr(m, "language_model", m)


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
                 top_p: float = 1.0, top_k: int = 0, seeds: list[int] | None = None,
                 presence_penalty: float = 0.0, thinking: bool = False) -> list[dict]:
        if presence_penalty or thinking:
            raise NotImplementedError("the MLX engine runs the mgsm task only (no presence penalty, thinking off)")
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
                 hf_activations: bool = True, enforce_eager: bool = True, prefix_caching: bool = True):
        # Each found by a crash on Neysa (E11_status.md). setdefault, so a job can still override.
        # No FlashInfer sampler: it JIT-compiles and needs ninja/nvcc, absent on most boxes (job 356).
        os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
        # In-process engine core: `resolve_inner_model` and `load_weights` must reach the real module.
        os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
        # vLLM's start-up logging is kept off stdout by `server.main` (stdout is the MCP channel).
        import json
        from vllm import LLM
        from vllm_backend import resolve_inner_model
        self.config = json.loads((Path(model_dir) / "config.json").read_text())
        # A vision-language checkpoint run on text: no image/video inputs, so vLLM reserves no memory
        # for the vision encoder's profiling.
        mm = {"limit_mm_per_prompt": {"image": 0, "video": 0}} if "vision_config" in self.config else {}
        self.llm = LLM(model=model_dir, dtype="bfloat16", max_model_len=max_model_len,
                       gpu_memory_utilization=gpu_memory_utilization, enforce_eager=enforce_eager,
                       enable_prefix_caching=prefix_caching, **mm)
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
                 top_p: float = 1.0, top_k: int = 0, seeds: list[int] | None = None,
                 presence_penalty: float = 0.0, thinking: bool = False) -> list[dict]:
        from vllm import SamplingParams
        # Job 361: with prefix caching on, two unedited passes agreed on 16% of completions; cleared
        # before every pass (job 362: 100%). Also cleared on every weight change in `set_tensors`.
        self.llm.reset_prefix_cache()
        seeds = seeds or [0] * len(prompts)
        kw = {"top_k": top_k} if top_k > 0 else {}
        sps = [SamplingParams(max_tokens=max_tokens, temperature=temperature, top_p=top_p,
                              repetition_penalty=1.0, presence_penalty=presence_penalty, seed=sd, **kw)
               for sd in seeds]
        outs = self.llm.generate(chat_wrap(self.tok, prompts, thinking), sps, use_tqdm=False)
        return [{"text": o.outputs[0].text, "token_ids": list(o.outputs[0].token_ids),
                 "prompt_tokens": len(o.prompt_token_ids), "finish_reason": o.outputs[0].finish_reason}
                for o in outs]

    def _ensure_hf(self):
        if self._hf is None:
            self._hf = load_hf(self._hf_dir, self.config)
            if self._pending:
                self._hf_set(self._pending)
                self._pending = {}
        return self._hf

    def hf_set(self, tensors: dict[str, np.ndarray]) -> None:
        """Write tensors into the HF copy only (vLLM untouched): a teacher-forced read of the
        original weights while edits are active swaps the base in here and back afterwards."""
        self._ensure_hf()
        self._hf_set(tensors)

    def teacher_forced(self, ids_list: list[list[int]], **kw) -> list[dict]:
        """Blog-protocol reads on the HF copy (`hf_teacher_forced`)."""
        return hf_teacher_forced(self._ensure_hf(), ids_list, **kw)

    def answer_acts(self, items: list[tuple[list[int], int]], hidden: list[int], mlp: bool,
                    max_answer: int = 8192) -> dict[str, np.ndarray]:
        """Blog-protocol activations of generated answers (`hf_answer_acts`)."""
        return hf_answer_acts(self._ensure_hf(), items, hidden, mlp, max_answer)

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
        self._ensure_hf()
        # Block outputs via hooks, not `hidden_states`: HF applies the final norm to the LAST entry of
        # `hidden_states`, so reading it there would hand the agent a normed state for the last layer
        # and a raw one everywhere else, and disagree with the MLX engine (measured: 1.2-3.0 relative
        # error at layer 27 of Qwen2.5-1.5B, against 0.2% with hooks).
        cap: dict[int, object] = {}
        cap_in: dict[int, object] = {}
        blocks = hf_text_model(self._hf).layers
        hooks = [blocks[l].register_forward_hook(
            lambda m, i, o, l=l: cap.__setitem__(l, o[0] if isinstance(o, tuple) else o)) for l in layers]
        if attention:   # each block's input, for the attention recompute
            hooks += [blocks[l].register_forward_pre_hook(
                lambda m, a, kw, l=l: cap_in.__setitem__(l, a[0] if a else kw["hidden_states"]), with_kwargs=True)
                for l in layers]
        out = []
        try:
            with torch.no_grad():
                for t in texts:
                    ids = self.tok(t, return_tensors="pt").input_ids.to(self._hf.device)
                    self._hf(input_ids=ids)
                    got = {"resid": {l: cap[l][0].float().cpu().numpy() for l in layers}, "attn": {}}
                    if attention:
                        got["attn"] = {l: _hf_attn_probs(self._hf, l, cap_in[l]) for l in layers}
                    out.append(got)
        finally:
            for h in hooks:
                h.remove()
        return out


def load_hf(model_dir: str, config: dict):
    """The checkpoint's own HF class (named in its config), so parameter names are the checkpoint's:
    `Qwen2ForCausalLM` for Qwen2.5, `Qwen3_5ForConditionalGeneration` for Qwen3.5."""
    import torch
    import transformers
    cls = getattr(transformers, config["architectures"][0])
    return cls.from_pretrained(model_dir, dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()


def _hf_qk(hf, layer: int, h_in):
    """Block `layer`'s rotated queries and keys [1, heads, L, hd] (keys not yet shared across the
    query groups) from its input residual `h_in`, exactly as the block computes them: Qwen2's plain
    projections, or Qwen3.5's gated query (q_proj emits query and gate per head), per-head q/k norms
    and partial rotary embedding. Also returns the normed block input and the block."""
    import sys as _sys
    import torch
    tm = hf_text_model(hf)
    blk = tm.layers[layer]
    a = blk.self_attn
    hd = a.head_dim
    x = blk.input_layernorm(h_in)
    L = x.shape[1]
    if hasattr(a, "q_norm"):            # Qwen3.5
        q, _gate = torch.chunk(a.q_proj(x).view(1, L, -1, hd * 2), 2, dim=-1)
        q = a.q_norm(q).transpose(1, 2)
        k = a.k_norm(a.k_proj(x).view(1, L, -1, hd)).transpose(1, 2)
    else:
        q = a.q_proj(x).view(1, L, -1, hd).transpose(1, 2)
        k = a.k_proj(x).view(1, L, -1, hd).transpose(1, 2)
    cos, sin = tm.rotary_emb(x, torch.arange(L, device=x.device)[None])
    rope = _sys.modules[type(a).__module__].apply_rotary_pos_emb   # the model's own (partial) RoPE
    q, k = rope(q, k, cos, sin)
    return q, k, x, blk


def _hf_attn_probs(hf, layer: int, h_in) -> np.ndarray:
    """Attention probabilities of one HF softmax-attention block from its input residual `h_in`
    [1, L, d]: [heads, L, L], scores in fp32. Mirrors `_mlx_attn_probs`."""
    import torch
    q, k, x, blk = _hf_qk(hf, layer, h_in)
    L, hd = x.shape[1], q.shape[-1]
    k = k.repeat_interleave(q.shape[1] // k.shape[1], dim=1)    # grouped-query: share kv heads
    s = (q.float() @ k.float().transpose(-1, -2)) * getattr(blk.self_attn, "scaling", hd ** -0.5)
    s = s + torch.triu(torch.full((L, L), float("-inf"), device=x.device), diagonal=1)
    return torch.softmax(s, dim=-1)[0].cpu().numpy()


# --- blog-protocol reads (Takehi et al. 2026's forward-pass tool) ----------------------------------
# Layer numbering, as in the blog's tool: hidden state h = 0 is the embeddings and h >= 1 the output of
# block h-1 (blocks 0..23 on Qwen3.5, so h = 24 is the last block's raw output, before the final norm);
# MLP index h >= 1 is the input to block h-1's down_proj (width 3,584: the gated activation);
# attention is by block number and exists only on softmax-attention blocks.

def _capture(hf, hidden: list[int], mlp: list[int], attn_in: list[int]):
    """Hooks that record, on the next forward: hidden states (h numbering), down_proj inputs (h
    numbering) and block inputs for the attention recompute. Returns (store, hooks)."""
    tm = hf_text_model(hf)
    store: dict = {"hidden": {}, "mlp": {}, "block_in": {}}
    hooks = []
    for h in hidden:
        if h == 0:
            hooks.append(tm.layers[0].register_forward_pre_hook(
                lambda m, a, kw: store["hidden"].__setitem__(0, a[0] if a else kw["hidden_states"]), with_kwargs=True))
        else:
            hooks.append(tm.layers[h - 1].register_forward_hook(
                lambda m, i, o, h=h: store["hidden"].__setitem__(h, o[0] if isinstance(o, tuple) else o)))
    for h in mlp:
        hooks.append(tm.layers[h - 1].mlp.down_proj.register_forward_pre_hook(
            lambda m, a, h=h: store["mlp"].__setitem__(h, a[0])))
    for l in attn_in:
        hooks.append(tm.layers[l].register_forward_pre_hook(
            lambda m, a, kw, l=l: store["block_in"].__setitem__(l, a[0] if a else kw["hidden_states"]), with_kwargs=True))
    return store, hooks


def hf_teacher_forced(hf, ids_list: list[list[int]], *, hidden: list[int] = (), mlp: list[int] = (),
                      attn_layers: list[int] = (), logprobs: bool = False, topk: int = 0,
                      chunk: int = 2048) -> list[dict]:
    """One text at a time (no padding): per text, `token_logprobs` [T] (log-prob of each token given
    the ones before it; NaN for the first), `topk_ids` / `topk_logprobs` [T, k] (the next-token
    distribution after each position), `hidden` [T, len(hidden), d], `mlp` [T, len(mlp), d_ff] (both
    float16) and `attn` {block: [heads, T, T]}. Logits are formed in chunks of `chunk` positions,
    so a 32k-token text never materialises a [T, vocab] matrix."""
    import torch
    tm = hf_text_model(hf)
    lm_w = hf.get_output_embeddings().weight
    out = []
    with torch.no_grad():
        for ids in ids_list:
            store, hooks = _capture(hf, list(hidden), list(mlp), list(attn_layers))
            try:
                x = torch.tensor([ids], device=lm_w.device)
                last = tm(input_ids=x).last_hidden_state[0]           # [T, d], after the final norm
            finally:
                for hk in hooks:
                    hk.remove()
            T = len(ids)
            got: dict = {"n_tokens": T}
            if logprobs or topk:
                lp = np.full(T, np.nan, np.float32)
                tk_i = np.zeros((T, topk), np.int64) if topk else None
                tk_v = np.zeros((T, topk), np.float32) if topk else None
                for a in range(0, T, chunk):
                    b = min(T, a + chunk)
                    ls = torch.log_softmax((last[a:b] @ lm_w.T).float(), dim=-1)      # [b-a, vocab]
                    if logprobs and b > 1:
                        nxt = x[0, a + 1:b + 1]                         # the token after each position
                        k = len(nxt)
                        lp[a + 1:a + 1 + k] = ls[:k].gather(1, nxt[:, None])[:, 0].cpu().numpy()
                    if topk:
                        v, i = ls.topk(topk, dim=-1)
                        tk_i[a:b], tk_v[a:b] = i.cpu().numpy(), v.cpu().numpy()
                if logprobs:
                    got["token_logprobs"] = lp
                if topk:
                    got["topk_ids"], got["topk_logprobs"] = tk_i, tk_v
            if hidden:
                got["hidden"] = torch.stack([store["hidden"][h][0] for h in hidden], 1).half().cpu().numpy()
            if mlp:
                got["mlp"] = torch.stack([store["mlp"][h][0] for h in mlp], 1).half().cpu().numpy()
            if attn_layers:
                got["attn"] = {l: _hf_attn_probs(hf, l, store["block_in"][l]) for l in attn_layers}
            out.append(got)
    return out


def hf_answer_acts(hf, items: list[tuple[list[int], int]], hidden: list[int], mlp: bool,
                   max_answer: int = 8192) -> dict[str, np.ndarray]:
    """For each (token ids of prompt + answer, prompt length): the hidden states at `hidden` (and,
    with `mlp`, the down_proj inputs at the same indices, h >= 1) at the prompt's last token and
    averaged over the answer's first `max_answer` tokens. Arrays [items, layers, width], float32."""
    import torch
    tm = hf_text_model(hf)
    m_idx = [h for h in hidden if h >= 1] if mlp else []
    res = {"hidden_last_prompt": [], "hidden_mean_answer": [], "mlp_last_prompt": [], "mlp_mean_answer": []}
    with torch.no_grad():
        for ids, plen in items:
            ids = ids[:plen + max_answer]
            store, hooks = _capture(hf, list(hidden), m_idx, [])
            try:
                tm(input_ids=torch.tensor([ids], device=next(hf.parameters()).device))
            finally:
                for hk in hooks:
                    hk.remove()
            for kind, idx in (("hidden", hidden), ("mlp", m_idx)):
                if not idx:
                    continue
                a = torch.stack([store[kind][h][0] for h in idx], 0).float()      # [layers, T, w]
                res[f"{kind}_last_prompt"].append(a[:, plen - 1].cpu().numpy())
                ans = a[:, plen:] if len(ids) > plen else a[:, plen - 1:plen]
                res[f"{kind}_mean_answer"].append(ans.mean(1).cpu().numpy())
    return {k: np.stack(v) for k, v in res.items() if v}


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
