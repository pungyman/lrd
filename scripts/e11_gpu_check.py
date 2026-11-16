"""Pre-flight for E11 on a new GPU box: does the vLLM harness do what the agent is told it does?

    python scripts/e11_gpu_check.py                                   # ~10 min on one GPU
    python scripts/e11_gpu_check.py --time-pass                       # + one full 128-problem bn pass,
                                                                      #   to set --pass-minutes honestly
    CUDA_VISIBLE_DEVICES=3 python scripts/e11_gpu_check.py ...        # pick the card

Run it once per box, before any agent run, through the real `Harness` with the real `VllmBackend`.
Every check prints PASS/FAIL; the exit code is non-zero if any fails. The report goes to
`results/E11/<model_tag>/gpu_check/<host>-<timestamp>.json`.

What it checks, and why each matters:

A. Reproducibility. Two unedited passes on the same panel give identical completions. The agent is
   told an unedited pass reproduces exactly (fixed seed per problem); job 361 found it did not while
   prefix caching was left on.
B. Edit read-back. After a commit, vLLM's own parameters (inside the fused `qkv_proj` /
   `gate_up_proj` blocks too) equal the bf16 cast of base + delta, bit for bit; after the revert they
   equal the base. This is Phase 1's check (26/26 on Neysa), rerun on this box's vLLM.
C. The activation copy is in sync. Activations come from a separate HF model kept in step with the
   edits; its parameters must equal vLLM's after the commit and after the revert.
D. The two engines are the same model, before and after the edit: HF's argmax first token is in
   vLLM's top 5 on every prompt, and any prompt where the greedy tokens differ is a near-tie in HF's
   own logits (top-2 gap < 0.5). This is the repo's engine gate (CLAUDE.md, Corrections #2), not
   exact agreement: bf16 kernels differ, and the first L40S run disagreed on 2/16 unedited prompts
   and 0/16 edited ones, i.e. on near-ties that a small weight change flipped back.
E. Edits act and reverts undo. The edit changes some completions and the residual at and after the
   edited layer (not before it); the revert restores completions and activations exactly.
F. Activation reads are what the tool says. `resid[l]` is block l's raw output (equals HF
   `hidden_states[l+1]` below the last layer; at the last layer the final norm of it equals
   `hidden_states[-1]`), and `attn[l]` is causal, sums to 1 per row, and is the attention the model
   actually uses: P @ V through `o_proj` reproduces the block's real attention output. (The tool
   computes P in fp32 from q/k; HF's own eager probabilities round scores to bf16 and are off by up
   to 0.94 at layer 0, so they are not the reference.)
"""
from __future__ import annotations

import argparse
import json
import socket
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from e11 import practice as P  # noqa: E402
from e11.backends import chat_wrap  # noqa: E402
from e11.harness import Harness  # noqa: E402

REPORT: dict = {"checks": []}


def check(name: str, ok: bool, detail: str = "") -> bool:
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""), flush=True)
    REPORT["checks"].append({"name": name, "ok": bool(ok), "detail": detail})
    return ok


def vllm_tensor(params: dict, cfg: dict, name: str):
    """HF tensor name -> the matching block of vLLM's (possibly fused) parameter."""
    nh, nkv = cfg["num_attention_heads"], cfg["num_key_value_heads"]
    hd = cfg.get("head_dim") or cfg["hidden_size"] // nh
    inter = cfg["intermediate_size"]
    for hf, fused, sizes in ((("q_proj", "k_proj", "v_proj"), "qkv_proj", (nh * hd, nkv * hd, nkv * hd)),
                             (("gate_proj", "up_proj"), "gate_up_proj", (inter, inter))):
        for i, part in enumerate(hf):
            if f".{part}." in name:
                t = params[name.replace(part, fused)]
                start = sum(sizes[:i])
                return t[start:start + sizes[i]]
    return params[name]


def first_tokens_vllm(llm, prompts):
    """Greedy first token and the top-5 set, per prompt."""
    from vllm import SamplingParams
    llm.reset_prefix_cache()
    outs = llm.generate(prompts, SamplingParams(max_tokens=1, temperature=0.0, logprobs=5), use_tqdm=False)
    return [(o.outputs[0].token_ids[0], set(o.outputs[0].logprobs[0])) for o in outs]


def first_tokens_hf(hf, tok, prompts):
    """Argmax first token and its logit margin over the runner-up, per prompt."""
    import torch
    out = []
    with torch.no_grad():
        for p in prompts:
            ids = tok(p, return_tensors="pt", add_special_tokens=False).input_ids.cuda()
            top = hf(ids).logits[0, -1].float().topk(2)
            out.append((int(top.indices[0]), float(top.values[0] - top.values[1])))
    return out


NEAR_TIE = 0.5   # logits; bf16 spacing near typical top logits (16-32) is 0.125-0.25


def engines_agree(v, f) -> tuple[bool, str]:
    """The repo's engine gate (CLAUDE.md, Corrections #2): HF's top-1 is in vLLM's top-5 on every
    prompt, and where the greedy tokens differ, HF's own top-2 gap is a near-tie. Exact first-token
    agreement is reported, not gated: on 16 prompts one bf16 near-tie costs 6 points."""
    agree = [vt == ft for (vt, _), (ft, _) in zip(v, f)]
    in5 = [ft in v5 for (_, v5), (ft, _) in zip(v, f)]
    gaps = [round(m, 3) for a, (_, m) in zip(agree, f) if not a]
    ok = all(in5) and all(g < NEAR_TIE for g in gaps)
    return ok, (f"first token {sum(agree)}/{len(agree)} identical, HF top-1 in vLLM top-5 "
                f"{sum(in5)}/{len(in5)}, HF top-2 gap where they differ {gaps or '-'}")


def attn_output_from_probs(hf, layer: int, h_in, probs: np.ndarray):
    """What block `layer`'s attention would output if its probabilities were `probs`: P @ V, then
    o_proj. Compared with the block's real attention output, this checks that the probabilities
    the tool returns are the ones the model uses, independently of how the tool computed them."""
    import torch
    blk, c = hf.model.layers[layer], hf.config
    a = blk.self_attn
    nh, nkv = c.num_attention_heads, c.num_key_value_heads
    hd = getattr(c, "head_dim", None) or c.hidden_size // nh
    x = blk.input_layernorm(h_in)
    L = x.shape[1]
    v = a.v_proj(x).view(1, L, nkv, hd).transpose(1, 2).repeat_interleave(nh // nkv, dim=1).float()
    p = torch.from_numpy(probs).to(v.device)[None]
    o = (p @ v).transpose(1, 2).reshape(1, L, nh * hd).to(x.dtype)
    return a.o_proj(o)[0].float().cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--lang", default="bn")
    ap.add_argument("--n", type=int, default=16, help="panel size for the checks")
    ap.add_argument("--max-tokens", type=int, default=512, help="cap for the check passes (not the run's)")
    ap.add_argument("--rel", type=float, default=0.1, help="edit size, relative Frobenius norm per tensor")
    ap.add_argument("--gpu-mem", type=float, default=0.5)
    ap.add_argument("--time-pass", action="store_true",
                    help="also time one full pass (128 problems, 4096 tokens) for --pass-minutes")
    a = ap.parse_args()
    import torch

    tag = a.model.split("/")[-1]
    out_dir = ROOT / "results" / "E11" / tag / "gpu_check"
    out_dir.mkdir(parents=True, exist_ok=True)
    REPORT.update({"model": a.model, "host": socket.gethostname(), "t": time.time(),
                   "gpu": torch.cuda.get_device_name(0), "args": vars(a)})
    import vllm
    REPORT["vllm"] = vllm.__version__
    print(f"{REPORT['host']}  {REPORT['gpu']}  vllm {vllm.__version__}  torch {torch.__version__}", flush=True)

    scratch = Path(tempfile.mkdtemp(prefix="e11_gpu_check_"))
    h = Harness(scratch / "run", model=a.model, engine="vllm", panel={a.lang: a.n}, forward_budget=10,
                acts_budget=10, max_tokens=a.max_tokens, backend_kw={"gpu_memory_utilization": a.gpu_mem})
    be, cfg = h.backend, h.ns["config"]
    n_layers = cfg["num_hidden_layers"]
    mid = n_layers // 2
    layers = [0, mid - 1, mid, n_layers - 1]
    texts = [h.panel[a.lang][0]["question"], "The quick brown fox jumps over the lazy dog. 12 + 30 = 42."]
    prompts = chat_wrap(be.tok, [P.build_prompt(p["question"], a.lang, h._exemplars[a.lang])
                                 for p in h.panel[a.lang]])

    # A. reproducibility
    t0 = time.time()
    h.forward(a.lang)
    h.forward(a.lang)
    r0, r1 = h.results[0]["rows"], h.results[1]["rows"]
    same = sum(x["text"] == y["text"] for x, y in zip(r0, r1))
    check("A  two unedited passes give identical completions", same == len(r0), f"{same}/{len(r0)}; "
          f"accuracy {h.results[0]['summary']['accuracy']:.3f}, {time.time() - t0:.0f} s for two passes")

    # F. activation reads, unedited (this also builds the HF copy)
    h.activations(texts, layers, attention=True)
    pre = h.acts[-1]
    hf, tok = be._hf, be.tok
    worst_res, worst_attn, attn_rows, acausal = 0.0, 0.0, 0.0, 0.0
    attn_out: dict = {}
    hooks = [hf.model.layers[l].self_attn.register_forward_hook(
        lambda m, i, o, l=l: attn_out.__setitem__(l, (o[0] if isinstance(o, tuple) else o)[0].float().cpu().numpy()))
        for l in layers]
    with torch.no_grad():
        for i, t in enumerate(texts):
            ids = tok(t, return_tensors="pt").input_ids.cuda()
            o = hf(ids, output_hidden_states=True)
            hs = o.hidden_states
            for l in layers:
                got = pre["resid"][i][l]
                if l < n_layers - 1:
                    ref = hs[l + 1][0].float().cpu().numpy()
                else:   # last block: the final norm of the raw output is HF's last hidden state
                    got = hf.model.norm(torch.from_numpy(got).cuda().to(torch.bfloat16)[None])[0].float().cpu().numpy()
                    ref = hs[-1][0].float().cpu().numpy()
                worst_res = max(worst_res, float(np.abs(got - ref).max() / (np.abs(ref).max() + 1e-6)))
                att = pre["attn"][i][l]
                attn_rows = max(attn_rows, float(np.abs(att.sum(-1) - 1).max()))
                upper = np.triu(np.ones(att.shape[-2:], bool), 1)
                if upper.any():
                    acausal = max(acausal, float(np.abs(att[:, upper]).max()))
                rec = attn_output_from_probs(hf, l, hs[l], att)
                worst_attn = max(worst_attn, float(np.abs(rec - attn_out[l]).max() / (np.abs(attn_out[l]).max() + 1e-6)))
    for hk in hooks:
        hk.remove()
    check("F1 resid[l] is block l's raw output (last layer: pre-final-norm)", worst_res < 1e-2,
          f"max rel err {worst_res:.2e}")
    check("F2 attention rows sum to 1 and are causal", attn_rows < 1e-3 and acausal == 0.0,
          f"max |sum-1| {attn_rows:.2e}, max weight on a future token {acausal:.2e}")
    check("F3 attention probabilities reproduce the block's attention output (P @ V, o_proj)",
          worst_attn < 3e-2, f"max rel err {worst_attn:.2e}")

    # D (before). first-token agreement, unedited
    v0, f0 = first_tokens_vllm(be.llm, prompts), first_tokens_hf(hf, tok, prompts)
    ok, detail = engines_agree(v0, f0)
    check("D1 vLLM and the HF copy are the same model (unedited)", ok, detail)

    # The edit: a random rank-4 delta of relative size `rel` on every projection of the middle block.
    names = [f"model.layers.{mid}.self_attn.{p}.weight" for p in ("q_proj", "k_proj", "v_proj", "o_proj")]
    names += [f"model.layers.{mid}.mlp.{p}.weight" for p in ("gate_proj", "up_proj", "down_proj")]
    h.python(f"""
rng = np.random.default_rng(0)
edit = []
for name in {names!r}:
    W = weights[name]; U = rng.standard_normal((W.shape[0], 4)); V = rng.standard_normal((W.shape[1], 4))
    s = {a.rel} * np.linalg.norm(W) / np.linalg.norm(U @ V.T)
    edit.append({{"tensor": name, "kind": "lowrank", "U": U * s, "V": V}})
""")
    msg = h.commit_edit("edit", "gpu check")
    if not check("   commit_edit accepted the edit", msg.startswith("committed"), msg[:120]):
        sys.exit(1)
    eid = h.store.active[-1]

    vparams = dict(be._inner.named_parameters())
    hparams = dict(hf.named_parameters())

    def readback(expect_base: bool):
        bad_v, bad_h = [], []
        for n in names + [f"model.layers.{mid - 1}.mlp.down_proj.weight"]:   # + one untouched tensor
            want = torch.from_numpy(h.store.current(n)).to(torch.bfloat16)
            if expect_base:
                want = torch.from_numpy(h.base[n]).to(torch.bfloat16)
            v = vllm_tensor(vparams, cfg, n).detach().cpu()
            if not torch.equal(v, want):
                bad_v.append(n)
            if not torch.equal(hparams[n].detach().cpu(), want):
                bad_h.append(n)
        return bad_v, bad_h

    bad_v, bad_h = readback(False)
    check("B1 vLLM holds bf16(base + delta) exactly, fused blocks included", not bad_v, f"mismatched {bad_v}")
    check("C1 the HF activation copy holds the same tensors", not bad_h, f"mismatched {bad_h}")

    v1, f1 = first_tokens_vllm(be.llm, prompts), first_tokens_hf(hf, tok, prompts)
    ok, detail = engines_agree(v1, f1)
    check("D2 vLLM and the HF copy are the same model (edited)", ok,
          f"{detail}; the edit moved {sum(a[0] != b[0] for a, b in zip(v0, v1))}/{len(v0)} vLLM first tokens")

    h.forward(a.lang)
    r2 = h.results[-1]["rows"]
    changed = sum(x["text"] != y["text"] for x, y in zip(r0, r2))
    check("E1 the edit changes completions", changed > 0, f"{changed}/{len(r0)} changed, accuracy "
          f"{h.results[-1]['summary']['accuracy']:.3f}")
    h.activations(texts, layers, attention=False)
    post = h.acts[-1]
    before = all(np.array_equal(post["resid"][i][mid - 1], pre["resid"][i][mid - 1]) for i in range(len(texts)))
    after = all(not np.array_equal(post["resid"][i][l], pre["resid"][i][l])
                for i in range(len(texts)) for l in (mid, n_layers - 1))
    check("E2 the edit moves the residual at and after its layer, not before", before and after,
          f"layer {mid - 1} unchanged={before}, layers {mid},{n_layers - 1} changed={after}")

    h.revert_edit(eid)
    bad_v, bad_h = readback(True)
    check("B2 after revert vLLM holds the base exactly", not bad_v, f"mismatched {bad_v}")
    check("C2 after revert the HF copy holds the base exactly", not bad_h, f"mismatched {bad_h}")
    h.forward(a.lang)
    r3 = h.results[-1]["rows"]
    same = sum(x["text"] == y["text"] for x, y in zip(r0, r3))
    check("E3 revert restores the unedited completions", same == len(r0), f"{same}/{len(r0)}")
    h.activations(texts, layers, attention=True)
    back = h.acts[-1]
    exact = all(np.array_equal(back["resid"][i][l], pre["resid"][i][l]) and
                np.array_equal(back["attn"][i][l], pre["attn"][i][l]) for i in range(len(texts)) for l in layers)
    check("E4 revert restores activations and attention exactly", exact)

    if a.time_pass:
        # Same engine (now back at the base weights), a fresh harness with the real run's panel shape.
        h2 = Harness(scratch / "timing", model=a.model, engine="vllm", panel={a.lang: 128, "en": 64},
                     forward_budget=2, acts_budget=1, max_tokens=4096, backend=be)
        for lang in (a.lang, "en"):
            h2.forward(lang)
            r = h2.results[-1]
            REPORT[f"pass_seconds_{lang}"] = r["seconds"]
            print(f"TIME  {lang} pass, {r['summary']['n']} problems at 4096 tokens: {r['seconds'] / 60:.1f} min, "
                  f"accuracy {r['summary']['accuracy']:.3f}, native {r['summary']['native_accuracy']:.3f}, "
                  f"mean tokens {r['summary']['mean_tokens']:.0f}", flush=True)

    ok = all(c["ok"] for c in REPORT["checks"])
    REPORT["ok"] = ok
    path = out_dir / f"{REPORT['host']}-{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps(REPORT, indent=1))
    print(f"\n{'ALL PASS' if ok else 'SOME CHECKS FAILED'}; report {path}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
