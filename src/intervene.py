from __future__ import annotations
import contextlib
import torch
from torch import Tensor

def ablate(h: Tensor, M_s: Tensor, lam: float = 1.0) -> Tensor:
    """Remove language-subspace component: h - lam * (h @ M_s) @ M_s.T.

    lam scales the ablation extent: 0 is identity, 1 full removal, >1 over-ablation.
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
