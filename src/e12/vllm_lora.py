"""Position-gated LoRA inside vLLM: the fast path for the E12 read and write adapters.

`src/e12/lora.py` is the exact path (HF, one forward per token); this is the same arithmetic done
inside vLLM's continuous batching, so 36 adapters can be scored on the held-out sets. Nothing here
is trusted until `scripts/e12_validate_vllm_lora.py` has compared it with the exact path.

How a token is told apart. A vLLM forward is one flat list of tokens from many requests: one
request's prompt chunk sits next to another's single decode token. Whether a token is prompt or
answer cannot be read from its shape or its position alone; it needs the request's own prompt
length. vLLM 0.33's model runner (`vllm.v1.worker.gpu.model_runner`, the one this box runs; the
older `gpu_model_runner.py` in the same package is a different class with different fields) builds
an `InputBatch` in `prepare_inputs` for every step: `query_start_loc_np` gives each request's span
in the flat list, `idx_mapping_np` its slot in `runner.req_states`, and
`req_states.prompt_len.np[slot]` is the length of the prompt as the user sent it. `positions[j]`
is the token's absolute index in its own sequence. So, per token,

    read  = position <  P                (every prompt token)
    write = position >= P - n_suffix     (the chat template's closing tokens and every answer token)

which is the definition in `lora.train_masks`. `prepare_inputs` is wrapped to keep the batch it
returns; a pre-hook on the model turns it into masks once per forward; hooks on the four
projection modules add the gated low-rank updates.

Two things that follow from how vLLM is built:

- vLLM fuses projections: q/k/v are one `qkv_proj` whose output is their concatenation, gate/up
  one `gate_up_proj`. An adapter on `k_proj` is therefore an update to one slice of the fused
  output. Hooks (not module replacement) keep every parameter name as it was, so the E11
  `load_weights` path still works on the same engine.
- Prefix caching stays on and stays correct: a cached block was computed under masks that depend
  only on the token's position and its prompt, and a block is reused only by a prompt with the same
  leading tokens. The closing template tokens end a prompt, so a block holding them can only be
  reused by an identical prompt. What does invalidate the cache is changing which adapters are on:
  `set_arm` and `load` reset it.

Needs the in-process engine (`VLLM_ENABLE_V1_MULTIPROCESSING=0`, which `VllmBackend` sets) and eager
mode (`enforce_eager=True`): a captured CUDA graph would replay without the Python-side masks.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vllm_backend import resolve_inner_model, resolve_layers, resolve_model_runner  # noqa: E402

# our projection name -> (owner attribute, vLLM module, index of its slice in the fused output)
_WHERE = {
    "q_proj": ("self_attn", "qkv_proj", 0), "k_proj": ("self_attn", "qkv_proj", 1),
    "v_proj": ("self_attn", "qkv_proj", 2), "o_proj": ("self_attn", "o_proj", 0),
    "gate_proj": ("mlp", "gate_up_proj", 0), "up_proj": ("mlp", "gate_up_proj", 1),
    "down_proj": ("mlp", "down_proj", 0),
}
# "at" acts on the single token at position P + offset: a probe for validating the boundary, since
# one token of a real adapter is lost in bf16 noise but one token of a strong probe is not.
KINDS = ("read", "write", "all", "at")


class VllmAdapters:
    """Gated LoRA adapters on a live vLLM engine.

        ad = VllmAdapters(backend.llm, n_suffix=lora.suffix_len(tok))
        ad.load("read", state, kind="read", alpha=32)      # state: lora.state() / adapter.pt["state"]
        ad.load("write", state2, kind="write", alpha=32)
        ad.set_arm(read=True, write=False)                 # which adapters act; resets the prefix cache
    """

    def __init__(self, llm, n_suffix: int, check: bool = False):
        self.llm = llm
        self.inner = resolve_inner_model(llm)
        self.runner = resolve_model_runner(llm)
        rs = getattr(self.runner, "req_states", None)
        if not hasattr(self.runner, "prepare_inputs") or getattr(rs, "prompt_len", None) is None:
            raise RuntimeError(f"{type(self.runner).__module__}.{type(self.runner).__name__} has no prepare_inputs / "
                               "req_states.prompt_len: a prompt token cannot be told from an answer token on this "
                               "vLLM build, so nothing is gated")
        if not llm.llm_engine.vllm_config.model_config.enforce_eager:
            raise RuntimeError("gated adapters need enforce_eager=True (a CUDA graph replays without the masks)")
        self.layers = resolve_layers(self.inner)
        self.n_suffix = int(n_suffix)
        self.adapters: dict[str, dict] = {}
        self._mask: dict[str, torch.Tensor | float | None] = {}
        self._hooks: dict[tuple[int, str], object] = {}
        self._parts: dict[tuple[int, str], list] = {}
        self._batch = None
        # check=True records, for every forward, which tokens of which request ran and the prompt
        # length the masks used: `trace` rows are (request id, P, first position, token ids,
        # {adapter: the 0/1 mask applied to each of those tokens}, forward number).
        self.check = check
        self.trace: list[tuple] = []
        self._step = 0
        self._orig_prepare = self.runner.prepare_inputs

        def prepare(*a, **k):
            self._batch = self._orig_prepare(*a, **k)
            return self._batch
        self.runner.prepare_inputs = prepare
        self._pre = self.inner.register_forward_pre_hook(self._before_forward, with_kwargs=True)

    # --- masks, once per forward -------------------------------------------------------------
    def _before_forward(self, module, args, kwargs):
        positions = kwargs.get("positions", args[1] if len(args) > 1 else None)
        ib, self._batch = self._batch, None
        self._mask = {}
        if not self.adapters and not self.check:
            return None
        if ib is None or positions is None or positions.numel() != ib.num_tokens_after_padding:
            # A forward that did not come from prepare_inputs (warm-up, profiling): leave it alone,
            # but never silently when adapters are meant to be acting.
            if any(ad["on"] for ad in self.adapters.values()):
                raise RuntimeError("a forward ran without a matching input batch: the adapters cannot be gated")
            return None
        n_reqs, n_tok = ib.num_reqs, ib.num_tokens
        starts = ib.query_start_loc_np[: n_reqs + 1]
        plen_req = self.runner.req_states.prompt_len.np[ib.idx_mapping_np[:n_reqs]]
        plen_np = np.full(positions.numel(), np.iinfo(np.int32).max, dtype=np.int64)   # padding: neither mask
        plen_np[:n_tok] = np.repeat(plen_req, np.diff(starts))
        plen = torch.from_numpy(plen_np).to(positions.device)
        is_prompt = positions < plen
        late = (positions >= plen - self.n_suffix) & (plen < np.iinfo(np.int32).max)
        is_prompt = is_prompt & (plen < np.iinfo(np.int32).max)
        by_kind = {"read": is_prompt, "write": late}
        applied = {}
        for name, ad in self.adapters.items():
            if not ad["on"]:
                self._mask[name] = None
            elif ad["kind"] == "all":
                self._mask[name] = 1.0
            else:
                m = (positions == plen + ad["offset"]) if ad["kind"] == "at" else by_kind[ad["kind"]]
                self._mask[name] = m[:, None].to(ad["dtype"]) if bool(m.any()) else None
            if self.check and ad["on"]:
                # read back from the tensor the hooks will multiply by, not from the rule above
                mk = self._mask[name]
                applied[name] = ([0] * n_tok if mk is None else [1] * n_tok if isinstance(mk, float)
                                 else mk[:n_tok, 0].to(torch.int32).tolist())
        if self.check:
            self._step += 1
            ids, pos = ib.input_ids[:n_tok].tolist(), positions[:n_tok].tolist()
            for i in range(n_reqs):
                lo, hi = int(starts[i]), int(starts[i + 1])
                if hi > lo:
                    self.trace.append((ib.req_ids[i], int(plen_req[i]), pos[lo], ids[lo:hi],
                                       {k: v[lo:hi] for k, v in applied.items()}, self._step))
                    if pos[lo:hi] != list(range(pos[lo], pos[lo] + hi - lo)):
                        raise RuntimeError(f"request {ib.req_ids[i]}: positions in one step are not consecutive")
        return None

    # --- the update itself ---------------------------------------------------------------------
    def _hook(self, key):
        parts = self._parts[key]

        def fn(module, inputs, output):
            x = inputs[0]
            out = output[0] if isinstance(output, tuple) else output
            for name, lo, hi, A, B, scale in parts:
                m = self._mask.get(name)
                if m is None:
                    continue
                d = torch.nn.functional.linear(torch.nn.functional.linear(x, A), B) * scale
                out[..., lo:hi] += d if isinstance(m, float) else d * m
            return output
        return fn

    def load(self, name: str, state: dict[str, torch.Tensor], *, kind: str, alpha: float, on: bool = True,
             offset: int = 0) -> None:
        """Attach adapter `name`. `state` has keys '<layer>.<proj>.A' (r, d_in) and '.B' (d_out, r)."""
        if kind not in KINDS:
            raise ValueError(f"kind is one of {KINDS}, got {kind!r}")
        if name in self.adapters:
            raise ValueError(f"adapter {name!r} is already loaded")
        w = next(self.inner.parameters())
        n = 0
        for k in sorted(state):
            if not k.endswith(".A"):
                continue
            i, proj = k[:-2].split(".")
            owner, mod_name, idx = _WHERE[proj]
            mod = getattr(getattr(self.layers[int(i)], owner), mod_name)
            A = state[k].to(w.device, w.dtype)
            B = state[k[:-2] + ".B"].to(w.device, w.dtype)
            sizes = list(getattr(mod, "output_sizes", None) or [mod.weight.shape[0]])
            lo = sum(sizes[:idx])
            if B.shape[0] != sizes[idx] or A.shape[1] != mod.weight.shape[1]:
                raise ValueError(f"{k}: adapter is {tuple(B.shape)}x{tuple(A.shape)} but the layer slice is "
                                 f"{sizes[idx]}x{mod.weight.shape[1]}")
            key = (int(i), mod_name)
            self._parts.setdefault(key, []).append((name, lo, lo + sizes[idx], A, B, float(alpha) / A.shape[0]))
            if key not in self._hooks:
                self._hooks[key] = mod.register_forward_hook(self._hook(key))
            n += 1
        if not n:
            raise ValueError("the state holds no adapter tensors")
        self.adapters[name] = {"kind": kind, "on": on, "dtype": w.dtype, "tensors": n, "offset": int(offset)}
        self.llm.reset_prefix_cache()

    def set_arm(self, **on: bool) -> None:
        """Switch adapters on or off by name, e.g. set_arm(read=True, write=False)."""
        for name, flag in on.items():
            self.adapters[name]["on"] = bool(flag)
        self.llm.reset_prefix_cache()

    def set_offset(self, name: str, offset: int) -> None:
        self.adapters[name]["offset"] = int(offset)
        self.llm.reset_prefix_cache()

    def unload(self, name: str) -> None:
        """Detach one adapter; the engine and the others stay."""
        del self.adapters[name]
        for key in list(self._parts):
            self._parts[key][:] = [x for x in self._parts[key] if x[0] != name]   # in place: the hook holds the list
            if not self._parts[key]:
                self._hooks.pop(key).remove()
                del self._parts[key]
        self.llm.reset_prefix_cache()

    def remove(self) -> None:
        for h in self._hooks.values():
            h.remove()
        self._pre.remove()
        self.runner.prepare_inputs = self._orig_prepare
        self._hooks, self._parts, self.adapters, self._mask = {}, {}, {}, {}
        self.llm.reset_prefix_cache()
