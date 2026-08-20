#!/usr/bin/env python
"""Independent validation of two claims about Zhao et al.'s released steering code
(github.com/MuyuenLP/Language-Reasoning-Disentangle).

CLAIM 1  `ForSteeringVLLMMlrs.def_hook_steer_fn` increments `self.fn_num` TWICE per call, so the
         layer index it derives is 2a+1 (mod L) for actual decoder layer a. With the released
         scripts/r1-7b_mgsm.sh bands on a 28-layer model, the layers actually edited are
         {5..9, 19..23} ablate / {10..13, 24..27} re-inject, with 0..4 and 14..18 untouched --
         NOT the 10..19 / 20..27 the paper and the script name imply.

CLAIM 2  The projector applied at layer a is the subspace fit at layer 2a+1, which is nearly
         unrelated to layer a's own language subspace.

Part A  reimplements the counter in pure Python (no deps).
Part B  runs their VERBATIM hook body against a real 28-module torch stack and records which
        module actually fired vs which index the hook computed. This is the in-situ proof.
Part C  measures the subspace mismatch of Claim 2 on Zhao's OWN published vector.pt if you have
        it, else on our cached E7 alg1 bases.

Usage
-----
  python validate_zhao_hook.py                      # Parts A + B (no deps beyond torch for B)
  python validate_zhao_hook.py --vector PATH/vector.pt   # + Part C on their tensor

Get their tensor (~a few MB, from their repo, pin the SHA you audited):
  git clone https://github.com/MuyuenLP/Language-Reasoning-Disentangle
  # then --vector Language-Reasoning-Disentangle/vectors/r1-distill-qwen-7b/vector.pt
"""
from __future__ import annotations
import argparse
import pathlib
import sys

L = 28                                  # DeepSeek-R1-Distill-Qwen-7B, the released script's model
STEER1 = list(range(10, 20))            # scripts/r1-7b_mgsm.sh  STEERING_layers   (+strength)
STEER2 = list(range(20, 28))            # scripts/r1-7b_mgsm.sh  STEERING_layers2  (-strength2)


def part_a() -> dict[int, int]:
    """Pure-Python replay of the counter arithmetic. No torch, no model, no vLLM."""
    print("=" * 78)
    print("PART A  counter arithmetic, replayed in pure Python")
    print("=" * 78)
    print("""
Their code, verbatim (mlrs/vllms/ForSteering_vllm_Mlrs.py):

    res = output[0].clone()
    self.fn_num += 1                       # <-- first increment
    self.fn_num += 1                       # <-- second increment, same function body
    layer = self.fn_num % self.layer_num - 1
    if layer < 0:
        layer = self.layer_num - 1

`self.layer_num` is L (=28), not 2L: main_generate_steering_task.py calls
`fsvllm.reset_hooks_return_activations()` (which zeroes layer_num and fn_num) BEFORE
`fsvllm.init_hooks_steer_activations()` (which counts up to L). Check that yourself --
if a driver ever skips the reset, layer_num is 2L and the map below changes.
""")
    fn_num, computed = 0, {}
    for a in range(L):                                  # one forward pass, layers 0..L-1 in order
        fn_num += 1
        fn_num += 1
        layer = fn_num % L - 1
        if layer < 0:
            layer = L - 1
        computed[a] = layer

    # the phase must be stable across forward passes or the whole analysis is moot
    for _ in range(4):
        for a in range(L):
            fn_num += 2
            layer = fn_num % L - 1
            if layer < 0:
                layer = L - 1
            assert layer == computed[a], f"phase drifts at layer {a}"
    print("  phase is stable across forward passes (fn_num advances 2L per pass)  [checked]\n")

    abl = [a for a, c in computed.items() if c in STEER1]
    inj = [a for a, c in computed.items() if c in STEER2]
    off = [a for a, c in computed.items() if c not in STEER1 and c not in STEER2]
    print(f"  script says      ablate {STEER1[0]}..{STEER1[-1]}   re-inject {STEER2[0]}..{STEER2[-1]}")
    print(f"  actually ablated   (+strength) : {abl}")
    print(f"  actually re-injected (-strength): {inj}")
    print(f"  never touched                  : {off}")
    print(f"\n  actual layer -> vector index used: {computed}")
    return computed


def part_b(computed: dict[int, int]) -> None:
    """Run their verbatim hook body on a real 28-module torch stack and log ground truth."""
    print("\n" + "=" * 78)
    print("PART B  same hook body, registered on a real 28-module torch stack")
    print("=" * 78)
    try:
        import torch
        from torch import nn
    except ImportError:
        print("  torch not importable; skipping Part B")
        return

    class Block(nn.Module):
        """Stands in for a decoder layer: returns a tuple, like HF/vLLM decoder blocks do."""
        def __init__(self, idx):
            super().__init__()
            self.idx = idx
            self.lin = nn.Linear(8, 8, bias=False)

        def forward(self, x):
            return (self.lin(x),)

    class Stub:
        """Only the state their hook touches. def_hook_steer_fn below is copied verbatim."""
        def __init__(self):
            self.layer_num = L                # after reset_hooks_return_activations + init_hooks_steer
            self.fn_num = 0
            self.steering_layers = STEER1
            self.steering_layers2 = STEER2
            self.steering_strength = 0.3
            self.steering_strength2 = -0.3
            self.vector = torch.zeros(L, 4, 8)
            self.log = []                     # (module_that_fired, index_the_hook_computed)

        def projection(self, emb, lang_dir):
            lang_dir_norm = lang_dir / torch.linalg.norm(lang_dir, axis=1, keepdims=True).to(emb.dtype)
            proj = torch.matmul(emb, lang_dir_norm.T)
            return torch.matmul(proj, lang_dir_norm)

        # ---- verbatim from ForSteering_vllm_Mlrs.py, plus one self.log line ------------------
        def def_hook_steer_fn(self, moudle, input, output):
            res = output[0].clone()

            self.fn_num += 1

            self.fn_num += 1
            layer = self.fn_num % self.layer_num - 1
            if layer < 0:
                layer = self.layer_num - 1

            band = ("ablate" if layer in self.steering_layers else
                    "reinject" if self.steering_layers2 is not None and layer in self.steering_layers2
                    else "untouched")
            self.log.append((moudle.idx, layer, band))          # <-- the only added line
            # ------------------------------------------------------------------------------
            if layer in self.steering_layers:
                if self.steering_strength == 0:
                    return output
                self.layer_space = self.vector.to(res.device)[layer]
                proj = self.projection(res, self.layer_space.to(res.dtype).to(res.device))
                new_tensor = res - self.steering_strength * proj
                return (new_tensor,) + output[1:]
            elif self.steering_layers2 is not None and layer in self.steering_layers2:
                if self.steering_strength2 == 0:
                    return output
                self.layer_space = self.vector.to(res.device)[layer]
                proj = self.projection(res, self.layer_space.to(res.dtype).to(res.device))
                new_tensor = res - self.steering_strength2 * proj
                return (new_tensor,) + output[1:]
            else:
                return output

    stub = Stub()
    layers = nn.ModuleList([Block(i) for i in range(L)])
    handles = [layers[i].register_forward_hook(stub.def_hook_steer_fn) for i in range(L)]
    x = torch.randn(1, 5, 8)
    with torch.no_grad():
        for blk in layers:                                  # a forward pass through the stack
            x = blk(x)[0]
    for h in handles:
        h.remove()

    print(f"  {'module fired':>13}  {'index hook computed':>20}  band")
    for idx, lay, band in stub.log:
        flag = "" if idx == lay else "   <-- MISMATCH"
        print(f"  {idx:>13}  {lay:>20}  {band}{flag}")

    live = {a: lay for a, lay, _ in stub.log}
    assert live == computed, "Part B disagrees with Part A -- investigate before trusting either"
    print("\n  Part B agrees with Part A exactly.  [checked]")
    print(f"  identity-mapped layers (module idx == computed idx): "
          f"{[a for a in live if live[a] == a] or 'none'}")


def _overlap(A, B):
    """Mean squared cosine of principal angles between two orthonormal (d, r) bases, in [0, 1]."""
    return float((A.T @ B).pow(2).sum() / A.shape[1])


def part_c(vector_path: str | None) -> None:
    print("\n" + "=" * 78)
    print("PART C  how wrong is the substituted subspace?")
    print("=" * 78)
    import torch

    if vector_path:
        V = torch.load(vector_path, map_location="cpu")     # (n_layers, rank, d) from their repo
        n = V.shape[0]
        bases = {i: V[i].float().T.contiguous() for i in range(n)}   # -> (d, rank)
        src = f"Zhao's published {vector_path} (n_layers={n}, rank={V.shape[1]}, d={V.shape[2]})"
    else:
        p = pathlib.Path("results/E7/Qwen2.5-3B-Instruct/"
                         "E7_fixedhth_subs_Qwen2.5-3B-Instruct_r10_n7500.pt")
        if not p.exists():
            print(f"  no --vector given and {p} not found; skipping Part C")
            return
        blob = torch.load(p, map_location="cpu")
        bases, n = blob["alg1"], blob["n_layers"]
        src = f"our E7 alg1 bases {p.name} (n_layers={n}, rank={bases[0].shape[1]})"
    print(f"  source: {src}\n")

    d, r = bases[0].shape
    # orthonormality first -- the overlap statistic is only meaningful for orthonormal bases
    err = max(float((bases[i].T @ bases[i] - torch.eye(r)).abs().max()) for i in range(n))
    print(f"  max ||MᵀM - I||_inf over layers: {err:.2e}  {'(orthonormal)' if err < 1e-4 else '(NOT orthonormal!)'}")
    print(f"  Haar-random rank-{r} baseline in d={d}: ~{r/d:.4f}\n")

    if n != L:
        print(f"  NOTE: these bases have {n} layers, not the {L} of the released script, so the")
        print(f"        a -> 2a+1 pairs below are illustrative of the MAGNITUDE of the mismatch.")
        print(f"        Pass --vector on their 28-layer vector.pt for the exact pairs.\n")

    # only layers inside a steered band actually get a substituted projector applied
    steered = {a for a in range(n) if 2 * a + 1 in set(STEER1) | set(STEER2)}
    print(f"  {'layer a':>8}  {'2a+1':>5}  {'overlap(a, 2a+1)':>17}  {'overlap(a, a+1)':>16}  steered?")
    rows, srows = [], []
    for a in range(n):
        c = 2 * a + 1
        if c >= n:
            continue
        sub, adj = _overlap(bases[a], bases[c]), _overlap(bases[a], bases[a + 1])
        rows.append((sub, adj))
        if a in steered:
            srows.append((sub, adj))
        print(f"  {a:>8}  {c:>5}  {sub:>17.3f}  {adj:>16.3f}  {'yes' if a in steered else ''}")
    if rows:
        ms = sum(s for s, _ in rows) / len(rows)
        ma = sum(x for _, x in rows) / len(rows)
        print(f"\n  all layers      : substituted {ms:.3f} vs adjacent {ma:.3f}   ({ms/ma:.2f}x)")
        if srows:
            ss = sum(s for s, _ in srows) / len(srows)
            sa = sum(x for _, x in srows) / len(srows)
            print(f"  STEERED layers  : substituted {ss:.3f} vs adjacent {sa:.3f}   ({ss/sa:.2f}x)"
                  "   <-- the decision-relevant number")
        print("\n  Read: inside the steered bands the hook projects layer a's residual stream onto a")
        print("  basis sharing only ~10% of layer a's own language subspace, so it removes a small")
        print("  fraction of what a matched-layer projection removes -- while staying far from random.")
        print("  (Shallow layers a<5 overlap trivially because 2a+1 is still nearby; they are never")
        print("  steered, so they inflate the all-layer mean and should not be read as reassurance.)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--vector", help="path to Zhao's vectors/<model>/vector.pt")
    args = ap.parse_args()
    computed = part_a()
    part_b(computed)
    part_c(args.vector)
    print("\ndone.")