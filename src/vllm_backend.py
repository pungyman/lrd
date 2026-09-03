"""vLLM inference backend for the intervention arms — continuous batching without losing the hook seam.

Why this exists: the generative MGSM path is dominated by *straggler* batches — HF `generate`
runs a batch until its slowest member hits EOS or the 512-token cap, so one rambling Bengali
sample idles 127 other rows. vLLM's continuous batching refills those slots. The blocker was
believed to be that interventions are forward-hook-based; that belief was wrong. vLLM's decoder
layers are ordinary `nn.Module`s and accept `register_forward_hook`, which is exactly how Zhao
et al. steer (`mlrs/vllms/ForSteering_vllm.py`, class `ForSteeringVLLM`).

TWO CORRECTNESS TRAPS this module handles, both invisible until you diff against HF:

1. **vLLM defers the residual add.** An HF decoder layer returns the true residual stream. A vLLM
   layer returns `(hidden_states, residual)` where the *stream* is `hidden_states + residual` —
   the add is fused into the next layer's RMSNorm for speed. Editing `output[0]` alone (what
   Zhao's `def_hook_steer_fn` does) therefore edits only the branch output, NOT the residual
   stream, and is **not** equivalent to the HF-path ablation this repo measures. We reconstruct
   `s = hidden_states + residual`, project *that*, and subtract the delta from `hidden_states`
   so the next layer sees exactly `s - λ·P·s`. Models that return a bare tensor (no deferred
   residual) are handled by the plain path.

2. **Layer identity must be bound, not counted.** Zhao infer the current layer from a global
   call counter mod `layer_num`; that desynchronizes the moment two forward passes interleave or
   a hook raises. We bind the layer index in the closure, like `intervene.build_layer_hooks`.

Scope: `prompt_only` (the reported setting, and Zhao's `steering_level="prompt"`) means edit the
prompt tokens only. In vLLM those are exactly the **prefill** pass, so the hook no-ops on decode
batches. Prefill/decode is distinguished from the `positions` tensor (decode positions are all
≥1); this requires chunked prefill OFF, which `VllmRunner` sets, otherwise a continuation chunk
would look like decode.

Nothing here is trusted until `scripts/validate_vllm_vs_hf.py` shows per-item agreement with the
HF path — kernel and batching differences are expected, silent semantic drift is not.
"""
from __future__ import annotations

import contextlib
import os

import pandas as pd
import torch

from corpus import build_chat_inputs
from intervene import AffineSpec, InterventionSpec
from progress import Progress
from scoring import (detlang, extract_mgsm_answer, is_correct, script_dom,
                     strip_reasoning)

_INNER_MODEL_PATHS = (
    # vLLM V1 (>=0.8): the engine core owns the model runner
    "llm_engine.engine_core.engine_core.model_executor.driver_worker.model_runner.model",
    "llm_engine.engine_core.model_executor.driver_worker.model_runner.model",
    # vLLM V0 (Zhao's path)
    "llm_engine.model_executor.driver_worker.model_runner.model",
)


def _dig(obj, dotted: str):
    for part in dotted.split("."):
        obj = getattr(obj, part)
    return obj


def resolve_inner_model(llm):
    """The real `nn.Module` behind an `LLM`, across vLLM engine versions."""
    errors = []
    for path in _INNER_MODEL_PATHS:
        try:
            return _dig(llm, path)
        except AttributeError as e:  # noqa: PERF203 - probing distinct layouts
            errors.append(f"{path}: {e}")
    raise RuntimeError(
        "could not reach vLLM's inner model; tried:\n  " + "\n  ".join(errors)
        + "\nInspect `llm.llm_engine` and add the layout to _INNER_MODEL_PATHS."
    )


# `model.layers` / `layers` cover every text-only arch in the ladder. The `language_model` entries
# are vLLM's multimodal layout: Gemma 3 12B/27B register as `Gemma3ForConditionalGeneration`, so
# the decoder blocks hang off the text tower rather than the top-level module.
_LAYER_PATHS = (
    "model.layers",
    "layers",
    "language_model.model.layers",
    "model.language_model.layers",
    "transformer.h",
    "model.decoder.layers",
)


def resolve_layers(inner):
    """The decoder-layer ModuleList (`model.layers` on text-only archs; deeper on multimodal)."""
    for path in _LAYER_PATHS:
        try:
            layers = _dig(inner, path)
        except AttributeError:
            continue
        if hasattr(layers, "__len__") and len(layers):
            return layers
    raise RuntimeError(f"no decoder-layer list found on {type(inner).__name__}")


def _is_prefill(positions) -> bool:
    """True when this forward is a prompt (prefill) pass.

    Decode steps continue sequences, so every position is >=1; a prefill batch always contains
    position 0. Requires chunked prefill OFF (VllmRunner sets it) so a continuation chunk — which
    carries no zero — can't masquerade as decode.
    """
    if positions is None or not torch.is_tensor(positions) or positions.numel() == 0:
        return True                                    # unknown layout: treat as prompt (edit)
    return bool((positions == 0).any())


def _layer_hook(fn, scope: str):
    """Adapt an `intervene` edit `fn(h)->h` into a vLLM forward hook.

    Handles the deferred-residual layout: when a layer returns `(hidden_states, residual)`, the
    residual stream is their sum, so we project the SUM and subtract that delta from
    `hidden_states` — leaving `hidden_states + residual` equal to the intended edited stream.
    """
    def hook(module, inputs, output):
        positions = inputs[0] if inputs else None
        if scope == "prompt_only" and not _is_prefill(positions):
            return output                              # decode step: prompt-only edits nothing

        if isinstance(output, tuple):
            hidden = output[0]
            residual = output[1] if len(output) > 1 and torch.is_tensor(output[1]) else None
            if residual is not None and residual.shape == hidden.shape:
                stream = hidden + residual             # the true residual stream
                edited = fn(stream)
                return (hidden + (edited - stream),) + tuple(output[1:])
            return (fn(hidden),) + tuple(output[1:])
        return fn(output)

    return hook


class VllmRunner:
    """A warm vLLM engine whose decoder layers accept this repo's intervention specs."""

    def __init__(self, model_name: str, *, dtype: str = "bfloat16",
                 max_model_len: int = 8192, tensor_parallel_size: int = 1,
                 gpu_memory_utilization: float = 0.85, enforce_eager: bool = False,
                 seed: int = 0):
        # max_model_len default: 8192, NOT 4096. The 8-shot MGSM prompt is ~2k tokens only in
        # English; on byte-fallback BPEs the Telugu prompt reaches 4.9k (Qwen2.5), 5.5k (Mistral),
        # 5.7k (Llama-3.1). vLLM 0.7 admits over-long TEXT prompts without error and finishes them
        # immediately (finish_reason="length", 0 tokens), which silently zeroed every te row of the
        # first E7 campaign. 8192 covers the longest prompt + the 512 cap and is still within every
        # roster model's context (gemma-2's hard limit is exactly 8192). KV-pool size is set by
        # gpu_memory_utilization, not by this cap — raising it costs no VRAM.
        # The hook seam needs the model IN THIS PROCESS. vLLM 0.8.5's V1 engine defaults to
        # running EngineCore -- and therefore the model -- in a child process (`SyncMPClient`), so
        # no attribute walk from `LLM` can reach it and `resolve_inner_model` fails outright
        # (job 301937, 2026-09-03). Disabling V1 multiprocessing puts EngineCore back in-process
        # (`InprocClient`), which is what `_INNER_MODEL_PATHS[0]` was written for, and removes the
        # forked-CUDA hazard (job 301929) at the same time: there is no fork left to poison.
        # 0.7.3 ran V0 in-process and never needed this. `setdefault`, so an explicit override
        # still wins -- and then fails loudly at `resolve_inner_model` rather than silently.
        os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
        from vllm import LLM                            # heavy; import only when used
        self.model_name = model_name
        self.max_model_len = max_model_len
        self.llm = LLM(
            model=model_name, dtype=dtype, max_model_len=max_model_len,
            tensor_parallel_size=tensor_parallel_size,
            gpu_memory_utilization=gpu_memory_utilization,
            enable_chunked_prefill=False,               # keeps prefill/decode separable (see _is_prefill)
            enforce_eager=enforce_eager,                # prefill runs eager regardless; graphs cover decode
            seed=seed,
        )
        self.inner = resolve_inner_model(self.llm)
        self.layers = resolve_layers(self.inner)
        self.n_layers = len(self.layers)

    @contextlib.contextmanager
    def interventions(self, spec):
        """Register `spec`'s per-layer edits for the duration of the block (no-op if `spec` None)."""
        if spec is None:
            yield
            return
        from intervene import build_affine_hooks, build_layer_hooks
        build = build_affine_hooks if isinstance(spec, AffineSpec) else build_layer_hooks
        fns = build(spec, mask_holder=None)             # {layer: fn(h)->h}; scope handled per-hook
        handles = []
        try:
            for idx, fn in fns.items():
                handles.append(self.layers[int(idx)].register_forward_hook(
                    _layer_hook(fn, spec.scope)))
            yield
        finally:
            for h in handles:
                h.remove()

    def generate(self, prompts, *, max_new_tokens: int, spec=None, desc: str = "",
                 temperature: float = 0.0, top_p: float = 1.0, top_k: int = -1,
                 repetition_penalty: float | None = None, seed: int | None = None):
        """Greedy (or sampled) continuations for `prompts`, with `spec` applied via hooks."""
        from vllm import SamplingParams
        sp_kw = dict(temperature=temperature, top_p=top_p, top_k=top_k,
                     max_tokens=max_new_tokens, n=1, seed=seed)
        if repetition_penalty is not None:
            sp_kw["repetition_penalty"] = repetition_penalty
        sp = SamplingParams(**sp_kw)
        prog = Progress(len(prompts), desc or "vllm", min_interval=60.0)
        with self.interventions(spec):
            outs = self.llm.generate(prompts, sampling_params=sp, use_tqdm=False)
        prog.update(len(prompts), info="generated")
        prog.close()
        return outs


def check_context_window(tok, prompts, *, max_new_tokens: int, max_model_len: int) -> int:
    """Fail fast when any templated prompt cannot fit `max_new_tokens` inside `max_model_len`.

    vLLM (0.7, text models) does NOT reject over-long prompts — it admits them and finishes the
    request immediately with finish_reason="length" and zero generated tokens, so an undersized
    window shows up as silently empty outputs, not as an error. Returns the longest prompt length.
    """
    longest = max(len(tok.encode(p)) for p in prompts)
    if longest + max_new_tokens > max_model_len:
        raise ValueError(
            f"longest templated prompt is {longest} tokens; +{max_new_tokens} new tokens "
            f"exceeds the engine's max_model_len={max_model_len}. vLLM would emit EMPTY "
            f"generations for those items (finish_reason='length', 0 tokens) instead of "
            f"erroring. Raise E5_VLLM_MAX_MODEL_LEN (or VllmRunner(max_model_len=...)) to at "
            f"least {longest + max_new_tokens}.")
    return longest


def run_eval_vllm(runner: VllmRunner, tok, items, *, spec=None, cond: str | None = None,
                  max_new_tokens: int | None = None, model_name: str | None = None,
                  enable_thinking: bool = False, gen=None) -> pd.DataFrame:
    """`evaluate.run_eval`'s generative path on vLLM — same row schema, same scoring functions.

    Deliberately reuses `build_chat_inputs` and the `scoring` helpers so templating and answer
    extraction cannot drift from the HF path; only the generation engine differs.
    """
    tag = (model_name or runner.model_name).split("/")[-1]
    cond = cond or ("clean" if spec is None else "intervention")
    max_new_tokens = max_new_tokens or int(os.environ.get("E5_MAX_NEW_TOKENS", "512"))
    prompts = build_chat_inputs(tok, [it.prompt for it in items],
                                enable_thinking=enable_thinking)
    check_context_window(tok, prompts, max_new_tokens=max_new_tokens,
                         max_model_len=runner.max_model_len)
    kw = {}
    if gen is not None and getattr(gen, "do_sample", False):
        kw = {"temperature": gen.temperature, "top_p": gen.top_p, "seed": gen.seed}
        if gen.top_k is not None:
            kw["top_k"] = gen.top_k
        if gen.repetition_penalty is not None:
            kw["repetition_penalty"] = gen.repetition_penalty
    outs = runner.generate(prompts, max_new_tokens=max_new_tokens, spec=spec,
                           desc=f"vllm[{cond} n={len(items)}]", **kw)

    keep_trace = os.environ.get("E5_KEEP_TRACE") not in (None, "", "0")
    rows = []
    for it, out in zip(items, outs):
        o = out.outputs[0]
        full = o.text
        n_new = len(o.token_ids)
        truncated = bool(o.finish_reason == "length")
        answer = strip_reasoning(full, expect_trace=enable_thinking)
        close = full.rfind("</think>")
        if close != -1:
            reasoning, has_trace = full[:close].replace("<think>", ""), True
        elif enable_thinking or "<think>" in full:
            reasoning, has_trace = full.replace("<think>", ""), True
        else:
            reasoning, has_trace = "", False
        pred = extract_mgsm_answer(answer, it.lang)
        rows.append({
            "task": it.task, "lang": it.lang, "id": it.meta.get("id"),
            "pred": pred, "gold": it.gold,
            "correct": bool(is_correct(pred, it.gold)),
            "output_script": script_dom(answer),
            "output_lang": detlang(answer),
            "reasoning_lang": detlang(reasoning) if has_trace else "",
            "n_new_tokens": n_new, "truncated": truncated,
            "max_new_tokens": int(max_new_tokens),
            "output": (full if keep_trace else answer),
        })
    df = pd.DataFrame(rows)
    df.insert(0, "model", tag)
    df["cond"] = cond
    df["engine"] = "vllm"        # open.md Q1: engine provenance, stamped at the source
    return df
