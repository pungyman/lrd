"""Position-gated LoRA inside vLLM: the fast path for the E12 read and write adapters.

`src/e12/lora.py` is the exact path (HF, one forward per token); this is the same arithmetic done
inside vLLM's continuous batching, so 36 adapters can be scored on the held-out sets. Nothing here
is trusted until `scripts/e12_validate_vllm_lora.py` has compared it with the exact path.

How a token is told apart. A vLLM forward is one flat list of tokens from many requests: one
request's prompt chunk sits next to another's single decode token. Whether a token is prompt or
answer cannot be read from its shape or its position alone; it needs the request's own prompt
length. The model runner writes both down for every step in `_prepare_inputs` (vLLM 0.33):
`runner.req_indices.gpu[j]` is the request slot of flat token j and
`runner.input_batch.num_prompt_tokens[slot]` is that request's prompt length, while `positions[j]`
is the token's absolute index in its own sequence. So, per token,

    read  = position <  P                (every prompt token)
    write = position >= P - n_suffix     (the chat template's closing tokens and every answer token)

which is the definition in `lora.train_masks`. A pre-hook on the model computes the masks once per
forward; hooks on the four projection modules add the gated low-rank updates.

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
KINDS = ("read", "write", "all")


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
        ib = getattr(self.runner, "input_batch", None)
        if getattr(self.runner, "req_indices", None) is None or getattr(ib, "num_prompt_tokens_cpu_tensor", None) is None:
            raise RuntimeError("this vLLM build does not expose runner.req_indices / input_batch.num_prompt_tokens: "
                               "a prompt token cannot be told from an answer token, so nothing is gated")
        cfg = llm.llm_engine.vllm_config
        if not cfg.compilation_config.cudagraph_mode.name == "NONE" and not getattr(cfg.model_config, "enforce_eager", False):
            raise RuntimeError("gated adapters need enforce_eager=True (a CUDA graph replays without the masks)")
        self.layers = resolve_layers(self.inner)
        self.n_suffix = int(n_suffix)
        self.adapters: dict[str, dict] = {}
        self._mask: dict[str, torch.Tensor | None] = {}
        self._hooks: dict[tuple[int, str], object] = {}
        self._parts: dict[tuple[int, str], list] = {}
        # check=True verifies every token of every forward against the engine's own request state.
        self.check = check
        self.stats = {"forwards": 0, "tokens": 0, "prompt": 0, "suffix": 0, "answer": 0, "mismatch": 0, "unknown": 0}
        self._pre = self.inner.register_forward_pre_hook(self._before_forward, with_kwargs=True)

    # --- masks, once per forward -------------------------------------------------------------
    def _before_forward(self, module, args, kwargs):
        positions = kwargs.get("positions", args[1] if len(args) > 1 else None)
        self._mask = {}
        if positions is None or not self.adapters:
            return None
        n = positions.numel()
        slot = self.runner.req_indices.gpu[:n]
        plen = self.runner.input_batch.num_prompt_tokens_cpu_tensor.to(positions.device)[slot].to(positions.dtype)
        is_prompt = positions < plen
        late = positions >= plen - self.n_suffix
        by_kind = {"read": is_prompt, "write": late, "all": None}
        for name, ad in self.adapters.items():
            if not ad["on"]:
                self._mask[name] = None
            elif ad["kind"] == "all":
                self._mask[name] = 1.0
            else:
                m = by_kind[ad["kind"]]
                self._mask[name] = m[:, None].to(ad["dtype"]) if bool(m.any()) else None
        if self.check:
            self._check(kwargs.get("input_ids", args[0] if args else None), positions, slot, plen, is_prompt, late)
        return None

    def _check(self, input_ids, positions, slot, plen, is_prompt, late):
        """Every token against vLLM's own record of its request: the id at (request, position) must be
        the id in the batch, and 'prompt' must mean what the request state says it means."""
        st = self.stats
        ib = self.runner.input_batch
        total = int(self.runner.query_start_loc.np[ib.num_reqs]) if hasattr(self.runner, "query_start_loc") else positions.numel()
        st["forwards"] += 1
        st["tokens"] += total
        st["prompt"] += int((is_prompt & ~late)[:total].sum())
        st["suffix"] += int((is_prompt & late)[:total].sum())
        st["answer"] += int((~is_prompt)[:total].sum())
        if input_ids is None:
            return
        ids, pos, sl = input_ids[:total].tolist(), positions[:total].tolist(), slot[:total].tolist()
        for j in range(total):
            req = self.runner.requests[ib.req_ids[sl[j]]]
            if (pos[j] < req.num_prompt_tokens) != bool(is_prompt[j]):
                st["mismatch"] += 1
                continue
            want = req.get_token_id(pos[j])
            if want == -1:
                st["unknown"] += 1       # sampled on the GPU and not yet written back to the request
            elif want != ids[j]:
                st["mismatch"] += 1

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

    def load(self, name: str, state: dict[str, torch.Tensor], *, kind: str, alpha: float, on: bool = True) -> None:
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
        self.adapters[name] = {"kind": kind, "on": on, "dtype": w.dtype, "tensors": n}
        self.llm.reset_prefix_cache()

    def set_arm(self, **on: bool) -> None:
        """Switch adapters on or off by name, e.g. set_arm(read=True, write=False)."""
        for name, flag in on.items():
            self.adapters[name]["on"] = bool(flag)
        self.llm.reset_prefix_cache()

    def remove(self) -> None:
        for h in self._hooks.values():
            h.remove()
        self._pre.remove()
        self._hooks, self._parts, self.adapters, self._mask = {}, {}, {}, {}
        self.llm.reset_prefix_cache()
