"""Pre-flight for E11 on a new GPU box: does the vLLM harness do what the agent is told it does?

    python scripts/e11_gpu_check.py                                   # ~10 min on one GPU
    python scripts/e11_gpu_check.py --model Qwen/Qwen3.5-0.8B --task math --time-pass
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

Qwen3.5 (`--task math`): attention is read only on its softmax-attention blocks (one in four; the
others are linear attention), the edit covers one linear-attention and one softmax-attention block,
and the read-back finds each edited HF tensor inside vLLM's parameters by content (`locate`) rather
than by a table of fused names, since vLLM fuses Qwen3.5's linear-attention projections too.
"""
from __future__ import annotations

import argparse
import json
import re
import socket
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from e11.backends import attention_layers, chat_wrap, hf_text_model, text_config  # noqa: E402
from e11.harness import TASKS, Harness, build_prompt  # noqa: E402

REPORT: dict = {"checks": []}


def check(name: str, ok: bool, detail: str = "") -> bool:
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""), flush=True)
    REPORT["checks"].append({"name": name, "ok": bool(ok), "detail": detail})
    return ok


def locate(params: dict, name: str, base):
    """Where HF tensor `name` (its bf16 base value `base`, 2-D) sits among vLLM's parameters:
    (vLLM parameter name, first row). vLLM fuses projections by stacking their rows (q/k/v into
    `qkv_proj`, gate/up into `gate_up_proj`, and on Qwen3.5 the linear-attention input projections
    too), so the HF tensor is a row block of some parameter of the same layer; it is found by
    content, before any edit. None if no parameter holds it verbatim."""
    import torch
    m = re.search(r"layers\.(\d+)\.", name)
    tag = f"layers.{m.group(1)}." if m else None
    for vn, t in params.items():
        if "mtp" in vn or (tag and tag not in vn) or t.ndim != 2 or t.shape[1] != base.shape[1] \
                or t.shape[0] < base.shape[0]:
            continue
        tc = t.detach().cpu()
        for r in (tc == base[0]).all(dim=1).nonzero().flatten().tolist():
            if r + base.shape[0] <= tc.shape[0] and torch.equal(tc[r:r + base.shape[0]], base):
                return vn, r
    return None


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
    (Qwen3.5) the sigmoid output gate, then o_proj. Compared with the block's real attention output,
    this checks that the probabilities the tool returns are the ones the model uses, independently
    of how the tool computed them."""
    import torch
    blk = hf_text_model(hf).layers[layer]
    a = blk.self_attn
    hd, nh = a.head_dim, probs.shape[0]
    x = blk.input_layernorm(h_in)
    L = x.shape[1]
    v = a.v_proj(x).view(1, L, -1, hd).transpose(1, 2)
    v = v.repeat_interleave(nh // v.shape[1], dim=1).float()
    p = torch.from_numpy(probs).to(v.device)[None]
    o = (p @ v).transpose(1, 2).reshape(1, L, nh * hd).to(x.dtype)
    if hasattr(a, "q_norm"):            # Qwen3.5: the query projection also emits a per-head gate
        _, gate = torch.chunk(a.q_proj(x).view(1, L, -1, hd * 2), 2, dim=-1)
        o = o * torch.sigmoid(gate.reshape(1, L, -1))
    return a.o_proj(o)[0].float().cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--task", choices=sorted(TASKS), default="mgsm")
    ap.add_argument("--lang", default=None, help="panel for the checks (default: bn, or math on the math task)")
    ap.add_argument("--n", type=int, default=16, help="panel size for the checks")
    ap.add_argument("--max-tokens", type=int, default=512, help="cap for the check passes (not the run's)")
    ap.add_argument("--rel", type=float, default=0.1, help="edit size, relative Frobenius norm per tensor")
    ap.add_argument("--gpu-mem", type=float, default=0.5)
    ap.add_argument("--cuda-graphs", action="store_true",
                    help="check the engine as runs with --cuda-graphs use it (vLLM captures CUDA graphs)")
    ap.add_argument("--time-pass", action="store_true",
                    help="also time full passes (the run's panel shape and token cap) for --pass-minutes")
    a = ap.parse_args()
    a.lang = a.lang or ("math" if a.task == "math" else "bn")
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
    # the check passes are short (--max-tokens); the run's own cap sets vLLM's context length
    h = Harness(scratch / "run", model=a.model, engine="vllm", panel={a.lang: a.n}, forward_budget=10,
                acts_budget=10, task=a.task, max_tokens=a.max_tokens,
                backend_kw={"gpu_memory_utilization": a.gpu_mem,
                            "max_model_len": max(8192, TASKS[a.task]["max_tokens"] + 2048),
                            "enforce_eager": not a.cuda_graphs})
    be, cfg = h.backend, text_config(h.ns["config"])
    n_layers = cfg["num_hidden_layers"]
    soft = attention_layers(h.ns["config"])
    # the edited block: the softmax-attention block nearest the middle; in a hybrid, also the
    # linear-attention block before it
    mid = min(soft, key=lambda l: abs(l - n_layers // 2))
    hybrid = len(soft) < n_layers
    first = mid - 1 if hybrid else mid
    layers = sorted({0, first - 1, mid, n_layers - 1})                      # residual reads
    att_layers = sorted({soft[0], mid, soft[-1]})                           # attention reads
    texts = [h.panel[a.lang][0]["question"], "The quick brown fox jumps over the lazy dog. 12 + 30 = 42."]
    prompts = chat_wrap(be.tok, [build_prompt(a.task, p, h._exemplars) for p in h.panel[a.lang]],
                        h.cfg["thinking"])

    # A. reproducibility
    t0 = time.time()
    h.forward(a.lang)
    h.forward(a.lang)
    r0, r1 = h.results[0]["rows"], h.results[1]["rows"]
    same = sum(x["text"] == y["text"] for x, y in zip(r0, r1))
    check("A  two unedited passes give identical completions", same == len(r0), f"{same}/{len(r0)}; "
          f"accuracy {h.results[0]['summary']['accuracy']:.3f}, {time.time() - t0:.0f} s for two passes")

    # F. activation reads, unedited (this also builds the HF copy)
    h.activations(texts, layers, attention=False)
    pre = h.acts[-1]
    h.activations(texts, att_layers, attention=True)
    pre_att = h.acts[-1]
    hf, tok = be._hf, be.tok
    tm = hf_text_model(hf)
    worst_res, worst_attn, attn_rows, acausal = 0.0, 0.0, 0.0, 0.0
    attn_out: dict = {}
    block_in: dict = {}
    hooks = [tm.layers[l].self_attn.register_forward_hook(
        lambda m, i, o, l=l: attn_out.__setitem__(l, (o[0] if isinstance(o, tuple) else o)[0].float().cpu().numpy()))
        for l in att_layers]
    # every block's input, captured independently of the tool's output hooks: block l's raw output
    # is block l+1's input
    hooks += [blk.register_forward_pre_hook(
        lambda m, args, kw, l=l: block_in.__setitem__(l, args[0] if args else kw["hidden_states"]), with_kwargs=True)
        for l, blk in enumerate(tm.layers)]
    with torch.no_grad():
        for i, t in enumerate(texts):
            ids = tok(t, return_tensors="pt").input_ids.cuda()
            last = tm(input_ids=ids).last_hidden_state
            for l in layers:
                got = pre["resid"][i][l]
                if l < n_layers - 1:
                    ref = block_in[l + 1][0].float().cpu().numpy()
                else:   # last block: the final norm of the raw output is the model's last hidden state
                    got = tm.norm(torch.from_numpy(got).cuda().to(torch.bfloat16)[None])[0].float().cpu().numpy()
                    ref = last[0].float().cpu().numpy()
                worst_res = max(worst_res, float(np.abs(got - ref).max() / (np.abs(ref).max() + 1e-6)))
            for l in att_layers:
                att = pre_att["attn"][i][l]
                attn_rows = max(attn_rows, float(np.abs(att.sum(-1) - 1).max()))
                upper = np.triu(np.ones(att.shape[-2:], bool), 1)
                if upper.any():
                    acausal = max(acausal, float(np.abs(att[:, upper]).max()))
                rec = attn_output_from_probs(hf, l, block_in[l], att)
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

    # The edit: a random rank-4 delta of relative size `rel` on every projection (2-D weight) of the
    # edited block(s); one untouched tensor from the block before is read back too.
    pre_layer = lambda l: re.compile(rf"(^|\.)layers\.{l}\.")  # noqa: E731
    names = [n for n in h.base.names() if not n.startswith(("mtp.", "model.visual."))
             and any(pre_layer(l).search(n) for l in range(first, mid + 1)) and len(h.base.shape(n)) == 2]
    untouched = next(n for n in h.base.names() if not n.startswith(("mtp.", "model.visual."))
                     and pre_layer(first - 1).search(n) and n.endswith("mlp.down_proj.weight"))
    print(f"edit: layers {first}..{mid}, {len(names)} tensors: {names}", flush=True)
    h.python(f"""
rng = np.random.default_rng(0)
edit = []
for name in {names!r}:
    W = weights[name]; U = rng.standard_normal((W.shape[0], 4)); V = rng.standard_normal((W.shape[1], 4))
    s = {a.rel} * np.linalg.norm(W) / np.linalg.norm(U @ V.T)
    edit.append({{"tensor": name, "kind": "lowrank", "U": U * s, "V": V}})
""")
    vparams = dict(be._inner.named_parameters())
    where = {n: locate(vparams, n, torch.from_numpy(h.base[n]).to(torch.bfloat16)) for n in names + [untouched]}
    REPORT["vllm_locations"] = {n: list(w) if w else None for n, w in where.items()}
    msg = h.commit_edit("edit", "gpu check")
    if not check("   commit_edit accepted the edit", msg.startswith("committed"), msg[:120]):
        sys.exit(1)
    eid = h.store.active[-1]

    hparams = dict(hf.named_parameters())

    def readback(expect_base: bool):
        bad_v, bad_h = [], []
        for n in names + [untouched]:
            want = torch.from_numpy(h.store.current(n)).to(torch.bfloat16)
            if expect_base:
                want = torch.from_numpy(h.base[n]).to(torch.bfloat16)
            if where[n] is None:
                bad_v.append(f"{n} (not found in vLLM)")
            else:
                vn, r = where[n]
                if not torch.equal(vparams[vn][r:r + want.shape[0]].detach().cpu(), want):
                    bad_v.append(n)
            if n not in hparams or not torch.equal(hparams[n].detach().cpu(), want):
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
    before = all(np.array_equal(post["resid"][i][first - 1], pre["resid"][i][first - 1]) for i in range(len(texts)))
    after = all(not np.array_equal(post["resid"][i][l], pre["resid"][i][l])
                for i in range(len(texts)) for l in (mid, n_layers - 1))
    check("E2 the edit moves the residual at and after its layer, not before", before and after,
          f"layer {first - 1} unchanged={before}, layers {mid},{n_layers - 1} changed={after}")

    h.revert_edit(eid)
    bad_v, bad_h = readback(True)
    check("B2 after revert vLLM holds the base exactly", not bad_v, f"mismatched {bad_v}")
    check("C2 after revert the HF copy holds the base exactly", not bad_h, f"mismatched {bad_h}")
    h.forward(a.lang)
    r3 = h.results[-1]["rows"]
    same = sum(x["text"] == y["text"] for x, y in zip(r0, r3))
    check("E3 revert restores the unedited completions", same == len(r0), f"{same}/{len(r0)}")
    h.activations(texts, layers, attention=False)
    back = h.acts[-1]
    h.activations(texts, att_layers, attention=True)
    back_att = h.acts[-1]
    exact = (all(np.array_equal(back["resid"][i][l], pre["resid"][i][l]) for i in range(len(texts)) for l in layers)
             and all(np.array_equal(back_att["attn"][i][l], pre_att["attn"][i][l])
                     for i in range(len(texts)) for l in att_layers))
    check("E4 revert restores activations and attention exactly", exact)

    if a.time_pass:
        # Same engine (now back at the base weights), a fresh harness with the real run's panel shape.
        shape = {"math": 128, "gsm8k": 64} if a.task == "math" else {a.lang: 128, "en": 64}
        h2 = Harness(scratch / "timing", model=a.model, engine="vllm", panel=shape, task=a.task,
                     forward_budget=2, acts_budget=1, backend=be)
        cap = h2.cfg["max_tokens"]
        for lang in shape:
            h2.forward(lang)
            r = h2.results[-1]
            REPORT[f"pass_seconds_{lang}"] = r["seconds"]
            print(f"TIME  {lang} pass, {r['summary']['n']} problems at {cap} tokens: {r['seconds'] / 60:.1f} min, "
                  f"accuracy {r['summary']['accuracy']:.3f}, native {r['summary']['native_accuracy']:.3f}, "
                  f"cut {r['summary']['truncated']:.3f}, mean tokens {r['summary']['mean_tokens']:.0f}", flush=True)

    ok = all(c["ok"] for c in REPORT["checks"])
    REPORT["ok"] = ok
    path = out_dir / f"{REPORT['host']}-{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps(REPORT, indent=1))
    print(f"\n{'ALL PASS' if ok else 'SOME CHECKS FAILED'}; report {path}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
