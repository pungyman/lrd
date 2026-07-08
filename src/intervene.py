from __future__ import annotations
import contextlib
from dataclasses import dataclass
import torch
from torch import Tensor

def ablate(h: Tensor, M_s: Tensor, lam: float = 1.0) -> Tensor:
    """Remove language-subspace component: h - lam * (h @ M_s) @ M_s.T.

    lam scales the ablation extent: 0 is identity, 1 full removal, >1 over-ablation.
    lam < 0 *re-injects* (amplifies the subspace component) — the high-layer band of E5's
    mid-ablate / high-reinject schedule (benchmarks.md §5).
    """
    M_s = M_s.to(device=h.device, dtype=h.dtype)
    return h - lam * (h @ M_s) @ M_s.T

def swap(h: Tensor, M_s: Tensor, mu_s: Tensor, mu_t: Tensor, alpha: float = 1.0) -> Tensor:
    """Eq. 3': strip source subspace coords, recenter source->target mean."""
    M_s = M_s.to(device=h.device, dtype=h.dtype)
    mu_s = mu_s.to(device=h.device, dtype=h.dtype)
    mu_t = mu_t.to(device=h.device, dtype=h.dtype)
    return ablate(h, M_s) - mu_s + alpha * mu_t

@contextlib.contextmanager
def interventions(model, hooks: dict[int, callable]):
    """Register residual-stream forward hooks on decoder blocks {layer_idx: fn(h)->h}.
    Applies on every forward (prompt + each generation step). Removes cleanly on exit."""
    handles = []
    layers = model.model.layers
    def _make(fn):
        def hook(module, inputs, output):
            if isinstance(output, tuple):
                return (fn(output[0]),) + tuple(output[1:])
            return fn(output)
        return hook
    try:
        for idx, fn in hooks.items():
            handles.append(layers[idx].register_forward_hook(_make(fn)))
        yield
    finally:
        for h in handles:
            h.remove()


# --- E5 P2: per-layer, scope-aware intervention wrapping `ablate` ------------------------------

@dataclass(frozen=True)
class InterventionSpec:
    """A frozen, per-layer intervention (benchmarks.md §5, hyperparameter_search.md lever 2).

    - `subspaces`: `{layer -> M_s (d, r)}`, one per layer, built from parallel MATH (E5 §2).
    - `lam`: `{layer -> strength}`. Sign encodes the two bands of the edit `h - lam·(h@M_s)@M_sᵀ`:
      `lam>0` ablates (mid layers, remove language), `lam<0` re-injects (high layers, keep output
      fluent). Layers absent from `lam` (or set to exactly 0) are left untouched.
    - `scope`: `"prompt_only"` (reported) edits only the prefill pass (generative) / context
      positions (likelihood); `"all_steps"` edits every decode step / all positions.
    """
    subspaces: dict[int, Tensor]
    lam: dict[int, float]
    scope: str = "prompt_only"


@dataclass
class MaskHolder:
    """Mutable per-forward position mask for the likelihood scope (set by the harness).

    The likelihood path has no decode loop, so `prompt_only` vs `all_steps` becomes a position
    mask over the single `[context + candidate]` forward. The harness calls `set_from_ctx(...)`
    before each teacher-forced forward; every layer hook reads `.mask` and edits only the True
    positions. `scope` lets the harness build the right mask from a context length without
    re-plumbing it. `.mask` is `None` outside a masked forward (e.g. during generation), which is
    the signal the generative hook branch uses to fall back to prefill detection.
    """
    scope: str = "prompt_only"
    mask: Tensor | None = None

    def set_from_ctx(self, seq_len: int, ctx_len: int) -> None:
        self.mask = edit_mask(seq_len, ctx_len, self.scope)

    def clear(self) -> None:
        self.mask = None


def edit_mask(seq_len: int, ctx_len: int, scope: str = "prompt_only") -> Tensor:
    """Boolean `(seq_len,)` mask of positions to edit in a likelihood `[context+candidate]` forward.

    `prompt_only` -> True over the `ctx_len` context positions only (the candidate tokens, i.e. the
    scored continuation, pass through untouched); `all_steps` -> True everywhere.
    """
    m = torch.zeros(seq_len, dtype=torch.bool)
    if scope == "all_steps":
        m[:] = True
    else:
        m[:min(ctx_len, seq_len)] = True
    return m


def _apply_masked(h: Tensor, M_s: Tensor, lam: float, mask: Tensor) -> Tensor:
    """Ablate only the `mask`-True positions of `h` (`(..., seq, d)`), leave the rest unchanged."""
    edited = ablate(h, M_s, lam)
    m = mask.to(device=h.device).view(*([1] * (h.dim() - 2)), -1, 1)
    return torch.where(m, edited, h)


def _layer_fn(M_s: Tensor, lam: float, scope: str, mask_holder: "MaskHolder | None"):
    def fn(h: Tensor) -> Tensor:
        mask = mask_holder.mask if mask_holder is not None else None
        if mask is not None:                       # likelihood path: scope lives in the mask
            return _apply_masked(h, M_s, lam, mask)
        # generative path: prompt_only edits the prefill (seq>1) only; decode steps (seq==1) pass
        if scope == "prompt_only" and h.shape[-2] == 1:
            return h
        return ablate(h, M_s, lam)
    return fn


def build_layer_hooks(spec: InterventionSpec, mask_holder: "MaskHolder | None" = None
                      ) -> dict[int, callable]:
    """Turn an `InterventionSpec` into `{layer: fn(h)->h}` for `interventions(model, hooks)`.

    Each `fn` applies `ablate(h, spec.subspaces[layer], spec.lam[layer])` with the scope logic
    above. Layers whose `lam` is exactly 0 are dropped (no-op ablation), so an ablate-only sweep
    (`lam_high=0`) naturally registers no re-injection hooks. Pass `mask_holder` to enable the
    likelihood position-masking path; leave it `None` for the generative / clean path. The return
    is a plain dict, so it drops straight into `run_eval(..., hooks=...)` (the P1 seam).
    """
    hooks: dict[int, callable] = {}
    for layer, lam in spec.lam.items():
        if lam == 0.0:
            continue
        hooks[int(layer)] = _layer_fn(spec.subspaces[layer], lam, spec.scope, mask_holder)
    return hooks
