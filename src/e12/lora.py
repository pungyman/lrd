"""Position-gated LoRA for E12: a *read* adapter that acts while the model reads the prompt and a
*write* adapter that acts on the chat template's closing tokens and every generated token.

Design: docs/experiments/E12_reading_vs_reasoning.md, *Method 3*. This is PAD's two-adapter idea
(QRE-LoRA plus the native-output adapter on `origin/lrl-math-mech`) rebuilt small: one wrapper
around each `nn.Linear`, any number of named adapters on it, each gated by a per-token mask.

    read  mask = 1 on every prompt token (opening template, question, closing template tokens)
    write mask = 1 on the closing template tokens and on every answer token

so the two overlap on the closing tokens, where the answer language is set. A gate whose mask is
`None` switches its adapter off; `1.0` switches it on everywhere (a decode step, where the input
is the single newest token).

No dependency on `peft`: the box has none, and peft has no per-position gate.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

PROJ = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


@dataclass
class Gate:
    """Where one adapter acts. `mask`: None (off), a float (every position), or a (B, T, 1) tensor."""
    mask: torch.Tensor | float | None = None


class _Adapter(nn.Module):
    def __init__(self, d_in: int, d_out: int, r: int, alpha: float, dropout: float, gate: Gate,
                 gen: torch.Generator):
        super().__init__()
        self.gate, self.scale = gate, alpha / r
        a = torch.empty(r, d_in)
        bound = 1.0 / math.sqrt(d_in)          # kaiming_uniform(a=sqrt(5)), as LoRA's reference init
        a.uniform_(-bound, bound, generator=gen)
        self.A = nn.Parameter(a)
        self.B = nn.Parameter(torch.zeros(d_out, r))   # zero: an untrained adapter is a no-op
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()


class LoRALinear(nn.Module):
    """A frozen `nn.Linear` plus gated low-rank updates. LoRA parameters stay fp32 (the optimiser's
    precision); the update is computed in the activation's dtype, so a bf16 model stays bf16."""

    def __init__(self, base: nn.Linear):
        super().__init__()
        self.base = base
        self.adapters = nn.ModuleDict()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        for ad in self.adapters.values():
            m = ad.gate.mask
            if m is None:
                continue
            d = F.linear(F.linear(ad.drop(x), ad.A.to(x.dtype)), ad.B.to(x.dtype)) * ad.scale
            y = y + (d * m if isinstance(m, torch.Tensor) else d * float(m))
        return y


def _layers(model) -> nn.ModuleList:
    m = model
    for attr in ("model", "language_model"):
        if hasattr(m, attr) and not hasattr(m, "layers"):
            m = getattr(m, attr)
    return m.layers


def _owner(layer, proj: str):
    return layer.self_attn if proj in ("q_proj", "k_proj", "v_proj", "o_proj") else layer.mlp


def inject(model, name: str, *, r: int = 16, alpha: float = 32.0, dropout: float = 0.05,
           gate: Gate | None = None, layers: list[int] | None = None, targets: tuple[str, ...] = PROJ,
           seed: int = 0) -> Gate:
    """Add adapter `name` to every target projection of every listed layer (default: all layers).
    Returns its gate. Base weights are frozen; the new A/B are trainable."""
    gate = gate or Gate()
    gen = torch.Generator().manual_seed(seed)
    blocks = _layers(model)
    for p in model.parameters():
        if not getattr(p, "_e12_lora", False):
            p.requires_grad_(False)
    for i in (range(len(blocks)) if layers is None else layers):
        for proj in targets:
            owner = _owner(blocks[i], proj)
            lin = getattr(owner, proj)
            if not isinstance(lin, LoRALinear):
                lin = LoRALinear(lin)
                setattr(owner, proj, lin)
            if name in lin.adapters:
                raise ValueError(f"adapter {name!r} already on layer {i} {proj}")
            ad = _Adapter(lin.base.in_features, lin.base.out_features, r, alpha, dropout, gate, gen)
            ad.to(lin.base.weight.device)
            for p in ad.parameters():
                p._e12_lora = True
            lin.adapters[name] = ad
    return gate


def adapter_modules(model, name: str):
    for i, layer in enumerate(_layers(model)):
        for proj in PROJ:
            lin = getattr(_owner(layer, proj), proj)
            if isinstance(lin, LoRALinear) and name in lin.adapters:
                yield f"{i}.{proj}", lin.adapters[name]


def parameters(model, name: str) -> list[nn.Parameter]:
    return [p for _, ad in adapter_modules(model, name) for p in (ad.A, ad.B)]


def set_trainable(model, name: str, flag: bool) -> None:
    for p in parameters(model, name):
        p.requires_grad_(flag)


def state(model, name: str) -> dict[str, torch.Tensor]:
    out = {}
    for key, ad in adapter_modules(model, name):
        out[f"{key}.A"] = ad.A.detach().float().cpu().clone()
        out[f"{key}.B"] = ad.B.detach().float().cpu().clone()
    return out


def load_state(model, name: str, sd: dict[str, torch.Tensor]) -> None:
    seen = set()
    for key, ad in adapter_modules(model, name):
        for part in ("A", "B"):
            k = f"{key}.{part}"
            getattr(ad, part).data.copy_(sd[k].to(getattr(ad, part).device, getattr(ad, part).dtype))
            seen.add(k)
    if seen != set(sd):
        raise ValueError(f"adapter {name!r}: state has {len(set(sd) - seen)} tensors the model does not")


def n_params(model, name: str) -> int:
    return sum(p.numel() for p in parameters(model, name))


# --- masks ---------------------------------------------------------------------------------------

def suffix_len(tok) -> int:
    """Tokens the chat template puts after the user's text (Qwen: `<|im_end|>\\n<|im_start|>assistant\\n`,
    five). Found as the common tail of two wrapped prompts, so it follows the template, not a constant."""
    def wrap(s):
        text = tok.apply_chat_template([{"role": "user", "content": s}], tokenize=False,
                                       add_generation_prompt=True)
        return tok(text, add_special_tokens=False).input_ids
    a, b = wrap("alpha"), wrap("beta gamma")
    n = 0
    while n < min(len(a), len(b)) and a[-1 - n] == b[-1 - n]:
        n += 1
    return n


def train_masks(prompt_lens: list[int], seq_lens: list[int], T: int, n_suffix: int, device, dtype):
    """Right-padded batch of prompt+answer. Returns (read, write) masks, each (B, T, 1)."""
    pos = torch.arange(T, device=device)[None, :]
    P = torch.tensor(prompt_lens, device=device)[:, None]
    L = torch.tensor(seq_lens, device=device)[:, None]
    read = (pos < P)
    write = (pos >= P - n_suffix) & (pos < L)
    return read.to(dtype)[..., None], write.to(dtype)[..., None]


# --- generation: the exact (slow) reference path ---------------------------------------------------

def _sample(logits: torch.Tensor, temperature: float, top_p: float, top_k: int,
            gens: list[torch.Generator]) -> torch.Tensor:
    if temperature <= 0:
        return logits.argmax(-1)
    logits = logits.float() / temperature
    if top_k and top_k > 0:
        kth = torch.topk(logits, min(top_k, logits.shape[-1]), dim=-1).values[:, -1:]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    probs = torch.softmax(logits, -1)
    if top_p < 1.0:
        sp, si = torch.sort(probs, dim=-1, descending=True)
        drop = (sp.cumsum(-1) - sp) > top_p
        sp = sp.masked_fill(drop, 0.0)
        probs = torch.zeros_like(probs).scatter(-1, si, sp)
        probs = probs / probs.sum(-1, keepdim=True)
    probs = probs.cpu()
    return torch.stack([torch.multinomial(probs[i], 1, generator=g)[0] for i, g in enumerate(gens)]).to(logits.device)


@torch.no_grad()
def generate(model, prompt_ids: list[list[int]], *, read: Gate | None, write: Gate | None,
             read_on: bool, write_on: bool, n_suffix: int, max_new_tokens: int, eos_ids: set[int],
             pad_id: int, temperature: float = 0.0, top_p: float = 1.0, top_k: int = 0,
             seeds: list[int] | None = None) -> list[list[int]]:
    """Left-padded batched generation with the adapters gated by position: the prompt pass runs with
    `read` on every prompt token and `write` on the closing template tokens; each answer token runs
    with `write` only. Arms: any combination of `read_on` / `write_on`."""
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    B, T = len(prompt_ids), max(len(p) for p in prompt_ids)
    ids = torch.full((B, T), pad_id, dtype=torch.long, device=device)
    att = torch.zeros((B, T), dtype=torch.long, device=device)
    for b, p in enumerate(prompt_ids):
        ids[b, T - len(p):] = torch.tensor(p, device=device)
        att[b, T - len(p):] = 1
    pos = torch.arange(T, device=device)[None, :]
    if read is not None:
        read.mask = att.to(dtype)[..., None] if read_on else None
    if write is not None:
        write.mask = ((pos >= T - n_suffix).expand(B, T).to(dtype)[..., None]) if write_on else None
    gens = [torch.Generator().manual_seed(int(s)) for s in (seeds or [0] * B)]
    # The body and the output layer are called separately so that only the last position is
    # projected to the vocabulary: a long 8-shot prompt times 150k words does not fit otherwise.
    out = model.model(input_ids=ids, attention_mask=att, use_cache=True)
    past, logits = out.past_key_values, model.lm_head(out.last_hidden_state[:, -1])
    if read is not None:
        read.mask = None
    if write is not None:
        write.mask = 1.0 if write_on else None
    done = torch.zeros(B, dtype=torch.bool, device=device)
    eos = torch.tensor(sorted(eos_ids), device=device)
    toks: list[list[int]] = [[] for _ in range(B)]
    for _ in range(max_new_tokens):
        nxt = _sample(logits, temperature, top_p, top_k, gens)
        for b in range(B):
            if not done[b]:
                toks[b].append(int(nxt[b]))
        done |= torch.isin(nxt, eos)
        if bool(done.all()):
            break
        att = torch.cat([att, torch.ones((B, 1), dtype=torch.long, device=device)], 1)
        out = model.model(input_ids=nxt[:, None], attention_mask=att, past_key_values=past, use_cache=True)
        past, logits = out.past_key_values, model.lm_head(out.last_hidden_state[:, -1])
    if write is not None:
        write.mask = None
    return [[t for t in row if t not in eos_ids] for row in toks]
