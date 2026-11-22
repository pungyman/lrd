"""GPU smoke test of the blog protocol (`--protocol blog`) on the real engine: Qwen3.5-0.8B, vLLM + HF copy.

    CUDA_VISIBLE_DEVICES=1 python scripts/e11_blog_smoke.py        # ~15-30 min, short answers

What it checks, each PASS/FAIL (exit code non-zero if any fails); report in
`results/E11/Qwen3.5-0.8B/blog_smoke/<host>-<time>.json`:

1. "both" with no edits gives identical original and edited answers, and a repeat of the request
   reproduces them (fixed seeds, prefix cache cleared).
2. With the blog's released edit committed, a "both" pass reproduces the unedited answers exactly on
   its original half (the weight swap goes there and back) and changes the edited half; afterwards
   vLLM holds the edited tensors.
3. teacher_forced returns finite log-probs, top-k and hidden states / MLP inputs / attention of the
   right shapes; its hidden state h equals the activation read of block h-1; "original" and
   "edited" differ, and the HF copy holds the edit again afterwards.
4. generate's `activations` writes per-answer arrays of the right shapes.
"""
from __future__ import annotations

import json
import socket
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from e11.edits import BaseWeights  # noqa: E402
from e11.harness import Harness  # noqa: E402
from e11_known_edit import BASE, BASE_REV, EDITED, blog_parts  # noqa: E402

REPORT: dict = {"checks": []}


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""), flush=True)
    REPORT["checks"].append({"name": name, "ok": bool(ok), "detail": detail})


def main():
    import torch
    from huggingface_hub import snapshot_download
    from e11.backends import resolve_model_dir
    base_dir = snapshot_download(BASE, revision=BASE_REV)
    run = Path(tempfile.mkdtemp(prefix="e11_blog_smoke_"))
    h = Harness(run, model=base_dir, engine="vllm", panel={}, task="math", protocol="blog", forward_budget=10,
                acts_budget=1, python_budget=100, full_budget=False, backend_kw={"gpu_memory_utilization": 0.5})
    REPORT.update({"host": socket.gethostname(), "t": time.time(), "gpu": torch.cuda.get_device_name(0)})
    probs = [p["id"] for p in h.practice["gsm8k"][:8]] + [p["id"] for p in h.practice["math"][:8]]
    cap = 1024

    def texts(k, model):
        return [json.loads(l)["text"] for l in Path(h.results[k]["files"][model]).read_text().split("\n") if l.strip()]

    t0 = time.time()
    print(h.generate("both", probs, max_tokens=cap)[:400], flush=True)
    same = texts(0, "original") == texts(0, "edited")
    h.generate("original", probs, max_tokens=cap)
    rep = texts(1, "original") == texts(0, "original")
    check("1  'both' without edits: identical halves; a repeated request reproduces them", same and rep,
          f"halves identical {same}, repeat identical {rep}, {time.time() - t0:.0f} s")

    parts = blog_parts(BaseWeights(base_dir), BaseWeights(resolve_model_dir(EDITED)))
    h.ns["blog_edit"] = parts
    print(h.commit_edit("blog_edit", "the blog's released edit")[:200], flush=True)
    out = h.generate("both", probs, max_tokens=cap)
    print(out[:900], flush=True)
    orig_same = texts(2, "original") == texts(0, "original")
    changed = sum(a != b for a, b in zip(texts(2, "edited"), texts(0, "edited")))
    vp = dict(h.backend._inner.named_parameters())
    # vLLM keeps down_proj unfused: find the parameter by suffix
    name = parts[0]["tensor"]
    suffix = name.split("language_model.")[-1]
    vn = next(n for n in vp if n.endswith(suffix))
    holds = torch.equal(vp[vn].detach().cpu(), torch.from_numpy(h.store.current(name)).to(torch.bfloat16))
    check("2  with the edit: original half reproduces the unedited answers, edited half changes, vLLM keeps the edit",
          orig_same and changed > 0 and holds, f"original identical {orig_same}, edited changed {changed}/16, "
          f"vLLM holds edit {holds}")

    gen = json.loads(Path(h.results[2]["files"]["edited"]).read_text().split("\n")[0])
    prompt = h._tok.apply_chat_template([{"role": "user", "content": h.ns["prompt_for"](h.by_id[gen["id"]])}],
                                        tokenize=False, add_generation_prompt=True, enable_thinking=True)
    text = prompt + gen["text"][:3000]
    ret = {"token_logprobs": True, "topk": 5, "hidden_states": [0, 12, 24], "mlp_act": [12], "attn_layers": [3]}
    print(h.teacher_forced("edited", texts=[text, "12 + 30 = 42."], ret=ret)[:300], flush=True)
    print(h.teacher_forced("original", texts=[text, "12 + 30 = 42."], ret=ret)[:200], flush=True)
    fe, fo = h.ns["load_fwd"](3), h.ns["load_fwd"](4)
    n0 = fe["meta"]["lengths"][0]
    lp = np.asarray(fe["token_logprobs"][0, 1:n0])
    finite = bool(np.isfinite(lp).all() and (lp <= 1e-4).all())
    shapes = (fe["hidden"].shape[2:] == (3, 1024) and fe["mlp"].shape[2:] == (1, 3584)
              and fe["topk_ids"].shape[2] == 5 and np.load(Path(h.results[3]["dir"]) / "attn_layer3_text0.npy").shape[1] == n0)
    acts = h.backend.activations([text], [11, 23])[0]["resid"]          # raw text, same tokens
    hid = np.asarray(fe["hidden"][0, :n0], np.float32)
    err = max(float(np.abs(hid[:, 1] - acts[11]).max() / (np.abs(acts[11]).max() + 1e-6)),
              float(np.abs(hid[:, 2] - acts[23]).max() / (np.abs(acts[23]).max() + 1e-6)))
    differ = not np.array_equal(np.asarray(fe["hidden"][0, :n0, 2]), np.asarray(fo["hidden"][0, :n0, 2]))
    hp = dict(h.backend._hf.named_parameters())
    hf_back = torch.equal(hp[name].detach().cpu(), torch.from_numpy(h.store.current(name)).to(torch.bfloat16))
    check("3  teacher_forced: finite log-probs, shapes, hidden h = block h-1 output, original != edited, HF edit restored",
          finite and shapes and err < 1e-2 and differ and hf_back,
          f"finite {finite}, shapes {shapes}, hidden vs activation read rel err {err:.1e}, differ {differ}, "
          f"HF restored {hf_back}")

    out = h.generate("edited", probs[:8], max_tokens=512, activations={"layers": [0, 12, 24], "mlp": True})
    d = Path(h.results[5]["activations"]["edited"])
    idx = json.loads((d / "index.json").read_text())
    ok = (idx["files"]["hidden_last_prompt.npy"] == [8, 3, 1024] and idx["files"]["mlp_mean_answer.npy"] == [8, 2, 3584])
    check("4  generate activations: per-answer arrays of the right shapes", ok, json.dumps(idx["files"]))

    REPORT["ok"] = all(c["ok"] for c in REPORT["checks"])
    out_dir = ROOT / "results" / "E11" / "Qwen3.5-0.8B" / "blog_smoke"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{REPORT['host']}-{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps(REPORT, indent=1))
    print(f"\n{'ALL PASS' if REPORT['ok'] else 'SOME CHECKS FAILED'}; report {path}")
    sys.exit(0 if REPORT["ok"] else 1)


if __name__ == "__main__":
    main()
