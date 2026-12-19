"""The gate for the fast adapter path: vLLM with position-gated LoRA against the exact HF path.

    python scripts/e12_validate_vllm_lora.py vllm --model Qwen/Qwen2.5-3B-Instruct --lang te --out DIR
    python scripts/e12_validate_vllm_lora.py hf   --out DIR

Two processes so the two copies of the model never share a card. `vllm` greedy-decodes a few
tokens per prompt in each arm (no adapter, read, write, both) and stores the tokens with their
log-probabilities; `hf` then teacher-forces the same tokens through `src/e12/lora.py` under the
training masks and compares, token by token.

Why token by token and not answer by answer (CLAUDE.md, Corrections #2): greedy decoding is
chaotic, so one bf16 rounding flip changes a whole continuation and end-to-end agreement measures
nothing. Feeding HF the tokens vLLM actually produced removes the chaos and tests exactly the
thing in question: at every step, under the same context, do the two paths compute the same
distribution?

What is reported, per arm:
- **match**: HF's top token equals the token vLLM chose (all steps, and the first step alone);
- **|d logp|**: the difference in the log-probability of that token, median and 95th percentile;
- **dist**: the distance between the two distributions over vLLM's five likeliest tokens, in
  probability (half the summed absolute difference). This is what the verdict uses. The
  no-adapter arm is the floor: it is the two engines' ordinary kernel noise.
- **controls**: HF with the boundary deliberately wrong by one token (write starting one token
  late or early, read stopping one token early). These must disagree with vLLM clearly more than
  the exact masks do, or the test could not have seen a boundary error.
- **bookkeeping**: `VllmAdapters(check=True)` records which tokens of which request every forward
  ran and the prompt length its masks used; these are checked against the finished outputs (each
  token must be the token at that position of that request's sequence). Any mismatch fails.

Adapters: pass `--read-adapter/--write-adapter` (adapter.pt from the trainer), or leave them out
for random ones of the real shape (rank 16, every layer, all seven projections), which perturb
every projection and so test the mechanics harder than a trained adapter does.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from e11 import practice as P  # noqa: E402
from e11.backends import chat_wrap, make_backend, resolve_model_dir  # noqa: E402
from e12 import lora  # noqa: E402

ARMS = {"base": (False, False), "read": (True, False), "write": (False, True), "both": (True, True)}


def random_state(cfg: dict, rank: int, seed: int, b_std: float) -> dict[str, torch.Tensor]:
    d, inter = cfg["hidden_size"], cfg["intermediate_size"]
    kv = d // cfg["num_attention_heads"] * cfg["num_key_value_heads"]
    shapes = {"q_proj": (d, d), "k_proj": (kv, d), "v_proj": (kv, d), "o_proj": (d, d),
              "gate_proj": (inter, d), "up_proj": (inter, d), "down_proj": (d, inter)}
    g = torch.Generator().manual_seed(seed)
    out = {}
    for i in range(cfg["num_hidden_layers"]):
        for proj, (d_out, d_in) in shapes.items():
            out[f"{i}.{proj}.A"] = (torch.rand(rank, d_in, generator=g) * 2 - 1) / d_in ** 0.5
            out[f"{i}.{proj}.B"] = torch.randn(d_out, rank, generator=g) * b_std
    return out


def bookkeeping(trace, outs, n_suffix: int) -> dict:
    """The engine-side record against the public outputs. Every token the model was run on must be
    the token at that position of that request's final sequence, the prompt length the masks used
    must be the request's real prompt length, and every step must be one of: prompt tokens only, or
    exactly one answer token. Counts which classes of token were seen, and what the cache skipped."""
    seqs = {}
    for o in outs:
        seqs[str(o.request_id)] = (list(o.prompt_token_ids), list(o.prompt_token_ids) + list(o.outputs[0].token_ids))
    st = {"forward_spans": len(trace), "tokens": 0, "prompt_body": 0, "suffix": 0, "answer": 0, "mismatch": 0,
          "unmatched_requests": 0, "prompt_tokens_from_cache": 0, "mixed_spans": 0}
    seen: dict[str, set] = {}
    for rid, plen, start, ids in trace:
        key = rid if rid in seqs else next((k for k in seqs if rid.startswith(k + "-")), None)
        if key is None:
            st["unmatched_requests"] += 1
            continue
        prompt, seq = seqs[key]
        if plen != len(prompt):
            st["mismatch"] += len(ids)
            continue
        end = start + len(ids)
        if start < plen < end:
            st["mixed_spans"] += 1
        for j, tok in enumerate(ids):
            pos = start + j
            st["tokens"] += 1
            if pos >= len(seq) or seq[pos] != tok:
                st["mismatch"] += 1
            st["prompt_body" if pos < plen - n_suffix else "suffix" if pos < plen else "answer"] += 1
            seen.setdefault(key, set()).add(pos)
    for key, (prompt, _) in seqs.items():
        st["prompt_tokens_from_cache"] += sum(1 for pos in range(len(prompt)) if pos not in seen.get(key, ()))
    return st


def phase_vllm(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model_dir = resolve_model_dir(a.model)
    cfg = json.loads((Path(model_dir) / "config.json").read_text())
    adapters = {}
    for name, path, seed in (("read", a.read_adapter, 11), ("write", a.write_adapter, 12)):
        if path:
            ck = torch.load(path, map_location="cpu")
            adapters[name] = {"state": ck["state"], "alpha": ck["config"]["alpha"], "source": path}
        else:
            adapters[name] = {"state": random_state(cfg, a.rank, seed, a.b_std), "alpha": 2.0 * a.rank,
                              "source": f"random, B std {a.b_std}"}
        torch.save(adapters[name], out / f"{name}.pt")

    practice = P.load("practice", a.lang)[: a.n]
    ex = P.mgsm_exemplars(a.lang)
    prompts = [P.build_prompt(p["question"], a.lang, ex) for p in practice]
    be = make_backend("vllm", model_dir, max_model_len=a.max_model_len, gpu_memory_utilization=a.gpu_mem,
                      hf_activations=False)
    from vllm import SamplingParams
    from e12.vllm_lora import VllmAdapters
    texts = chat_wrap(be.tok, prompts)
    n_suffix = lora.suffix_len(be.tok)
    ad = VllmAdapters(be.llm, n_suffix=n_suffix, check=True)
    for name, x in adapters.items():
        ad.load(name, x["state"], kind=name, alpha=x["alpha"], on=False)
    sp = SamplingParams(temperature=0.0, max_tokens=a.steps, logprobs=5)
    res = {"model": a.model, "lang": a.lang, "n_suffix": n_suffix, "steps": a.steps,
           "adapters": {k: v["source"] for k, v in adapters.items()}, "arms": {}}
    for arm, (r, w) in ARMS.items():
        ad.set_arm(read=r, write=w)
        ad.trace = []
        outs = be.llm.generate(texts, sp, use_tqdm=False)
        rows = []
        for o in outs:
            c = o.outputs[0]
            rows.append({"prompt_ids": list(o.prompt_token_ids), "ids": list(c.token_ids),
                         "top": [{str(t): lp.logprob for t, lp in step.items()} for step in c.logprobs]})
        stats = bookkeeping(ad.trace, outs, n_suffix)
        res["arms"][arm] = {"rows": rows, "stats": stats}
        print(f"vllm {arm:5s}: {len(rows)} prompts, bookkeeping {stats}", flush=True)
    (out / "vllm.json").write_text(json.dumps(res))


def phase_hf(a):
    out = Path(a.out)
    res = json.loads((out / "vllm.json").read_text())
    n_suffix = res["n_suffix"]
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(resolve_model_dir(res["model"]), dtype=torch.bfloat16).to("cuda").eval()
    gates = {}
    for name in ("read", "write"):
        ck = torch.load(out / f"{name}.pt", map_location="cpu")
        rank = next(v.shape[0] for k, v in ck["state"].items() if k.endswith(".A"))
        gates[name] = lora.inject(model, name, r=rank, alpha=ck["alpha"], dropout=0.0)
        lora.load_state(model, name, ck["state"])

    @torch.no_grad()
    def logp(row, read_on, write_on, suffix=n_suffix, read_cut=0):
        """log-probabilities HF assigns at each answer step, teacher-forced on vLLM's own tokens."""
        Pn = len(row["prompt_ids"])
        seq = row["prompt_ids"] + row["ids"][:-1]
        ids = torch.tensor([seq], device="cuda")
        pos = torch.arange(len(seq), device="cuda")[None, :, None]
        gates["read"].mask = (pos < Pn - read_cut).to(torch.bfloat16) if read_on else None
        gates["write"].mask = (pos >= Pn - suffix).to(torch.bfloat16) if write_on else None
        h = model.model(input_ids=ids).last_hidden_state[0, Pn - 1:]
        return torch.log_softmax(model.lm_head(h).float(), -1).cpu()

    def compare(rows, **kw):
        match, first, in5, diffs, tvs = [], [], [], [], []
        for row in rows:
            lp = logp(row, **kw)
            for t, tok in enumerate(row["ids"]):
                top = int(lp[t].argmax())
                match.append(top == tok)
                in5.append(str(top) in row["top"][t])
                diffs.append(abs(float(lp[t, tok]) - row["top"][t][str(tok)]))
                # distance between the two distributions over vLLM's five likeliest tokens, in
                # probability: unlike the chosen token's log-probability it does not go quiet
                # when the model is certain, and it is not blown up by far-tail tokens
                tvs.append(0.5 * sum(abs(math.exp(float(lp[t, int(k)])) - math.exp(v)) for k, v in row["top"][t].items()))
                if t == 0:
                    first.append(top == tok)
        diffs.sort()
        tvs.sort()
        return {"match": sum(match) / len(match), "first": sum(first) / len(first), "top1_in_top5": sum(in5) / len(in5),
                "median": statistics.median(diffs), "p95": diffs[int(0.95 * (len(diffs) - 1))],
                "tv": sum(tvs) / len(tvs), "tv_p95": tvs[int(0.95 * (len(tvs) - 1))], "steps": len(match)}

    report, lines = {}, []
    hdr = f"{'arm':28s} {'match':>7s} {'first':>7s} {'in top5':>8s} {'med |dlogp|':>12s} {'p95':>8s} {'mean dist':>10s} {'p95':>8s}"
    lines.append(hdr)

    def show(label, r):
        report[label] = r
        lines.append(f"{label:28s} {r['match']:7.3f} {r['first']:7.3f} {r['top1_in_top5']:8.3f} {r['median']:12.4f} {r['p95']:8.4f} "
                     f"{r['tv']:10.4f} {r['tv_p95']:8.4f}")
        print(lines[-1], flush=True)

    print(hdr)
    for arm, (r, w) in ARMS.items():
        show(arm, compare(res["arms"][arm]["rows"], read_on=r, write_on=w))
    # controls: the right adapters, the boundary wrong by one token
    show("write, starts 1 late", compare(res["arms"]["write"]["rows"], read_on=False, write_on=True, suffix=n_suffix - 1))
    show("write, starts 1 early", compare(res["arms"]["write"]["rows"], read_on=False, write_on=True, suffix=n_suffix + 1))
    show("read, stops 1 early", compare(res["arms"]["read"]["rows"], read_on=True, write_on=False, read_cut=1))
    show("read arm, adapter off", compare(res["arms"]["read"]["rows"], read_on=False, write_on=False))
    show("write arm, adapter off", compare(res["arms"]["write"]["rows"], read_on=False, write_on=False))

    base = report["base"]
    fails = []
    for arm in ARMS:
        st = res["arms"][arm]["stats"]
        if st["mismatch"] or st["unmatched_requests"]:
            fails.append(f"{arm}: bookkeeping failed ({st['mismatch']} tokens were not the token at their position, "
                         f"{st['unmatched_requests']} spans matched no request)")
        r = report[arm]
        if r["match"] < base["match"] - 0.02:
            fails.append(f"{arm}: top-token match {r['match']:.3f} is more than 0.02 below the no-adapter floor {base['match']:.3f}")
        if r["tv"] > max(2 * base["tv"], 0.005):
            fails.append(f"{arm}: mean distance {r['tv']:.4f} is above twice the no-adapter floor {base['tv']:.4f}")
    for ctl, arm in (("write, starts 1 late", "write"), ("write, starts 1 early", "write"), ("read, stops 1 early", "read"),
                     ("read arm, adapter off", "read"), ("write arm, adapter off", "write")):
        if report[ctl]["tv"] < 3 * report[arm]["tv"]:
            fails.append(f"control '{ctl}' is not clearly worse than the exact masks "
                         f"({report[ctl]['tv']:.4f} vs {report[arm]['tv']:.4f}): the test lacks the power to see it")
    verdict = "PASS" if not fails else "FAIL"
    print(f"\n{verdict}" + "".join(f"\n  {f}" for f in fails))
    (out / "report.json").write_text(json.dumps({"verdict": verdict, "fails": fails, "report": report,
                                                 "bookkeeping": {k: v["stats"] for k, v in res["arms"].items()},
                                                 "adapters": res["adapters"]}, indent=1))
    (out / "report.txt").write_text("\n".join(lines) + f"\n\n{verdict}\n" + "\n".join(fails) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="phase", required=True)
    v = sub.add_parser("vllm")
    v.add_argument("--model", required=True)
    v.add_argument("--lang", default="te")
    v.add_argument("--out", required=True)
    v.add_argument("--n", type=int, default=48)
    v.add_argument("--steps", type=int, default=24)
    v.add_argument("--read-adapter", default=None)
    v.add_argument("--write-adapter", default=None)
    v.add_argument("--rank", type=int, default=16)
    v.add_argument("--b-std", type=float, default=0.03)
    v.add_argument("--gpu-mem", type=float, default=0.24)
    v.add_argument("--max-model-len", type=int, default=10240)
    h = sub.add_parser("hf")
    h.add_argument("--out", required=True)
    a = ap.parse_args()
    (phase_vllm if a.phase == "vllm" else phase_hf)(a)


if __name__ == "__main__":
    main()
