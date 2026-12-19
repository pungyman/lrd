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

Three checks, all of which must hold:

1. **Bookkeeping, exact.** `VllmAdapters(check=True)` records, for every forward, which tokens of
   which request ran, the prompt length it used and the 0/1 mask it actually applied for each
   adapter. Against the finished outputs: every token must be the token at that position of that
   request's sequence, and every mask value must be what the rule gives for the request's true
   prompt length. This has no rounding noise in it, so it is what proves the boundary.
2. **The arms agree with HF.** Per arm: how often HF's top token is the token vLLM chose, and the
   distance between the two distributions over vLLM's five likeliest tokens (half the summed
   absolute difference in probability). The same arm scored against HF with the adapter switched
   off must be at least three times further away, or the adapter was not really acting.
3. **Single-token probes.** A real adapter that is wrong by one token moves the output less than
   bf16 noise accumulated over a 5,000-token prompt does (measured: the off-by-one rows below are
   printed but not judged). So a strong third adapter is applied to exactly one token, at
   P-6, P-5, P-1 and P in turn (the last prompt-body token, the first closing token, the last
   prompt token, the first answer token), and HF must match with the probe on that token and
   clearly not match with it one token to either side. This checks numerically that "position
   relative to the end of the prompt" means the same token in both engines, on both sides of both
   boundaries.

The bound on check 2 is a fixed 0.02 unless the precision floor is measured: `hf --dtype float32`
followed by `noise` compares HF with itself at another precision, per arm, and re-judges an arm
against 1.5 times that. It is needed when the adapters are strong enough to make the model's
distributions flat, where rounding alone moves them. The float32 copy of a 3B model takes 15 GB.

Adapters: pass `--read-adapter/--write-adapter` (adapter.pt from the trainer), or leave them out
for random ones of the real shape (rank 16, every layer, all seven projections), which perturb
every projection and so test the mechanics harder than a trained adapter does.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from e11 import practice as P  # noqa: E402
from e11.backends import chat_wrap, make_backend, resolve_model_dir  # noqa: E402
from e12 import lora  # noqa: E402

ARMS = {"base": (False, False), "read": (True, False), "write": (False, True), "both": (True, True)}
PROBES = (-6, -5, -1, 0)      # single-token probe positions, relative to the prompt length P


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


def rule(kind, pos: int, plen: int, n_suffix: int) -> int:
    if kind == "read":
        return int(pos < plen)
    if kind == "write":
        return int(pos >= plen - n_suffix)
    return int(pos == plen + kind[1])          # ("at", offset)


def bookkeeping(trace, outs, n_suffix: int, kinds: dict) -> dict:
    """The engine-side record against the public outputs (check 1 in the module docstring)."""
    seqs = {}
    for o in outs:
        seqs[str(o.request_id)] = (list(o.prompt_token_ids), list(o.prompt_token_ids) + list(o.outputs[0].token_ids))
    st = {"forward_spans": len(trace), "tokens": 0, "prompt_body": 0, "suffix": 0, "answer": 0, "mismatch": 0,
          "unmatched_requests": 0, "mask_values": 0, "mask_wrong": 0, "mask_ones": 0, "prompt_tokens_from_cache": 0}
    seen: dict[str, set] = {}
    # how hard the batching was: forwards that carried one request's prompt tokens beside another's
    # answer token, and requests whose prompt was computed over more than one forward
    in_step: dict[int, set] = {}
    prompt_steps: dict[str, set] = {}
    for rid, plen, start, ids, masks, step in trace:
        in_step.setdefault(step, set()).update({"prompt"} if start < plen else {"answer"})
        if start < plen:
            prompt_steps.setdefault(rid, set()).add(step)
        key = rid if rid in seqs else next((k for k in seqs if rid.startswith(k + "-")), None)
        if key is None:
            st["unmatched_requests"] += 1
            continue
        prompt, seq = seqs[key]
        if plen != len(prompt):
            st["mismatch"] += len(ids)
            continue
        if set(masks) != set(kinds):
            st["mask_wrong"] += len(ids)
        for j, tok in enumerate(ids):
            pos = start + j
            st["tokens"] += 1
            if pos >= len(seq) or seq[pos] != tok:
                st["mismatch"] += 1
            st["prompt_body" if pos < plen - n_suffix else "suffix" if pos < plen else "answer"] += 1
            for name, m in masks.items():
                st["mask_values"] += 1
                st["mask_ones"] += m[j]
                st["mask_wrong"] += int(m[j] != rule(kinds[name], pos, len(prompt), n_suffix))
            seen.setdefault(key, set()).add(pos)
    for key, (prompt, _) in seqs.items():
        st["prompt_tokens_from_cache"] += sum(1 for pos in range(len(prompt)) if pos not in seen.get(key, ()))
    st["forwards"] = len(in_step)
    st["forwards_mixing_prompt_and_answer"] = sum(1 for v in in_step.values() if len(v) == 2)
    st["prompts_split_over_forwards"] = sum(1 for v in prompt_steps.values() if len(v) > 1)
    return st


def phase_vllm(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model_dir = resolve_model_dir(a.model)
    cfg = json.loads((Path(model_dir) / "config.json").read_text())
    adapters = {}
    for name, path, seed, std in (("read", a.read_adapter, 11, a.b_std), ("write", a.write_adapter, 12, a.b_std),
                                  ("probe", None, 13, a.probe_std)):
        if path:
            ck = torch.load(path, map_location="cpu")
            adapters[name] = {"state": ck["state"], "alpha": ck["config"]["alpha"], "source": path}
        else:
            adapters[name] = {"state": random_state(cfg, a.rank, seed, std), "alpha": 2.0 * a.rank,
                              "source": f"random, B std {std}"}
        torch.save(adapters[name], out / f"{name}.pt")

    # several languages interleaved: prompts of very different lengths with different leading
    # tokens, so prefills are chunked, miss the cache and run beside other requests' decode steps
    langs = a.lang.split(",")
    prompts, row_lang = [], []
    for k in range(a.n):
        lang = langs[k % len(langs)]
        row_lang.append(lang)
        prompts.append(P.build_prompt(P.load("practice", lang)[k]["question"], lang, P.mgsm_exemplars(lang)))
    be = make_backend("vllm", model_dir, max_model_len=a.max_model_len, gpu_memory_utilization=a.gpu_mem,
                      hf_activations=False, prefix_caching=not a.no_prefix_cache)
    from vllm import SamplingParams
    from e12.vllm_lora import VllmAdapters
    texts = chat_wrap(be.tok, prompts)
    n_suffix = lora.suffix_len(be.tok)
    ad = VllmAdapters(be.llm, n_suffix=n_suffix, check=True)
    for name, x in adapters.items():
        ad.load(name, x["state"], kind="at" if name == "probe" else name, alpha=x["alpha"], on=False)
    sp = SamplingParams(temperature=0.0, max_tokens=a.steps, logprobs=5)
    res = {"model": a.model, "lang": a.lang, "n_suffix": n_suffix, "steps": a.steps, "prefix_cache": not a.no_prefix_cache,
           "adapters": {k: v["source"] for k, v in adapters.items()}, "arms": {}, "probes": {}}

    def run(label, kinds):
        ad.trace = []
        outs = be.llm.generate(texts, sp, use_tqdm=False)
        rows = []
        for o, lang in zip(outs, row_lang):
            c = o.outputs[0]
            rows.append({"lang": lang, "prompt_ids": list(o.prompt_token_ids), "ids": list(c.token_ids),
                         "top": [{str(t): lp.logprob for t, lp in step.items()} for step in c.logprobs]})
        stats = bookkeeping(ad.trace, outs, n_suffix, kinds)
        print(f"vllm {label:9s}: {len(rows)} prompts, bookkeeping {stats}", flush=True)
        return {"rows": rows, "stats": stats}

    for arm, (r, w) in ARMS.items():
        ad.set_arm(read=r, write=w, probe=False)
        res["arms"][arm] = run(arm, {k: k for k, flag in (("read", r), ("write", w)) if flag})
    for off in PROBES:
        ad.set_arm(read=False, write=False, probe=True)
        ad.set_offset("probe", off)
        res["probes"][str(off)] = run(f"probe {off:+d}", {"probe": ("at", off)})
    (out / "vllm.json").write_text(json.dumps(res))


def phase_hf(a):
    out = Path(a.out)
    res = json.loads((out / "vllm.json").read_text())
    n_suffix = res["n_suffix"]
    from transformers import AutoModelForCausalLM
    dtype = getattr(torch, a.dtype)
    model = AutoModelForCausalLM.from_pretrained(resolve_model_dir(res["model"]), dtype=dtype).to("cuda").eval()
    ref: dict[str, list] = {}       # HF's own log-probs on vLLM's top-5 tokens, kept for the `noise` comparison
    gates = {}
    for name in ("read", "write", "probe"):
        ck = torch.load(out / f"{name}.pt", map_location="cpu")
        rank = next(v.shape[0] for k, v in ck["state"].items() if k.endswith(".A"))
        gates[name] = lora.inject(model, name, r=rank, alpha=ck["alpha"], dropout=0.0)
        lora.load_state(model, name, ck["state"])

    @torch.no_grad()
    def logp(row, masks):
        """log-probabilities HF assigns at each answer step, teacher-forced on vLLM's own tokens.
        `masks`: adapter name -> rule(pos, P) giving where it acts; adapters not named are off."""
        Pn = len(row["prompt_ids"])
        seq = row["prompt_ids"] + row["ids"][:-1]
        ids = torch.tensor([seq], device="cuda")
        pos = torch.arange(len(seq), device="cuda")[None, :, None]
        for name, g in gates.items():
            g.mask = masks[name](pos, Pn).to(dtype) if name in masks else None
        h = model.model(input_ids=ids).last_hidden_state[0, Pn - 1:]
        return torch.log_softmax(model.lm_head(h).float(), -1).cpu()

    def compare(rows, masks, keep=None):
        match, first, tvs = [], [], []
        by_lang: dict[str, list] = {}
        for row in rows:
            lp = logp(row, masks)
            if keep is not None:
                ref.setdefault(keep, []).append([{k: float(lp[t, int(k)]) for k in row["top"][t]} for t in range(len(row["ids"]))])
            for t, tok in enumerate(row["ids"]):
                top = int(lp[t].argmax())
                match.append(top == tok)
                if t == 0:
                    first.append(top == tok)
                tvs.append(0.5 * sum(abs(math.exp(float(lp[t, int(k)])) - math.exp(v)) for k, v in row["top"][t].items()))
                by_lang.setdefault(row.get("lang", "?"), []).append(tvs[-1])
        tvs.sort()
        return {"match": sum(match) / len(match), "first": sum(first) / len(first),
                "dist": sum(tvs) / len(tvs), "dist_p95": tvs[int(0.95 * (len(tvs) - 1))], "steps": len(match),
                "dist_by_lang": {k: sum(v) / len(v) for k, v in sorted(by_lang.items())}}

    read = lambda cut=0: (lambda pos, Pn: pos < Pn - cut)                      # noqa: E731
    write = lambda suffix=n_suffix: (lambda pos, Pn: pos >= Pn - suffix)       # noqa: E731
    at = lambda off: (lambda pos, Pn: pos == Pn + off)                         # noqa: E731
    arm_masks = {"base": {}, "read": {"read": read()}, "write": {"write": write()},
                 "both": {"read": read(), "write": write()}}

    report, lines, fails = {}, [], []
    hdr = f"{'vLLM run':10s} {'HF reference':34s} {'match':>7s} {'first':>7s} {'dist':>8s} {'p95':>8s}"
    lines.append(hdr)
    print(hdr)

    def show(run, label, rows, masks, keep=None):
        r = report[f"{run} | {label}"] = compare(rows, masks, keep)
        lines.append(f"{run:10s} {label:34s} {r['match']:7.3f} {r['first']:7.3f} {r['dist']:8.4f} {r['dist_p95']:8.4f}"
                     + ("   " + " ".join(f"{k} {v:.4f}" for k, v in r["dist_by_lang"].items()) if len(r["dist_by_lang"]) > 1 else ""))
        print(lines[-1], flush=True)
        return r

    base = show("base", "no adapter", res["arms"]["base"]["rows"], {}, keep="base")
    for arm in ("read", "write", "both"):
        rows = res["arms"][arm]["rows"]
        exact = show(arm, "same masks", rows, arm_masks[arm], keep=arm)
        off = show(arm, "adapter off", rows, {})
        if exact["match"] < base["match"] - 0.02:
            fails.append(f"{arm}: top-token match {exact['match']:.3f} is more than 0.02 below the no-adapter run's {base['match']:.3f}")
        if exact["dist"] > 0.02:
            fails.append(f"{arm}: distance {exact['dist']:.4f} from HF under the same masks is above 0.02")
        if off["dist"] < 3 * exact["dist"]:
            fails.append(f"{arm}: HF with the adapter off is not clearly further away ({off['dist']:.4f} vs {exact['dist']:.4f})")
    # printed, not judged: one token of a real adapter is below the two engines' rounding noise
    show("write", "starts 1 late  (not judged)", res["arms"]["write"]["rows"], {"write": write(n_suffix - 1)})
    show("write", "starts 1 early (not judged)", res["arms"]["write"]["rows"], {"write": write(n_suffix + 1)})
    show("read", "stops 1 early  (not judged)", res["arms"]["read"]["rows"], {"read": read(1)})
    for off_s, pr in res["probes"].items():
        o = int(off_s)
        run = f"probe {o:+d}"
        exact = show(run, f"probe at P{o:+d}", pr["rows"], {"probe": at(o)})
        others = {f"probe at P{o - 1:+d}": {"probe": at(o - 1)}, f"probe at P{o + 1:+d}": {"probe": at(o + 1)}, "probe off": {}}
        if exact["dist"] > 0.02:
            fails.append(f"{run}: distance {exact['dist']:.4f} from HF with the probe on the same token is above 0.02")
        for label, masks in others.items():
            r = show(run, label, pr["rows"], masks)
            if r["dist"] < 3 * exact["dist"]:
                fails.append(f"{run}: HF with '{label}' is not clearly further away than the same token "
                             f"({r['dist']:.4f} vs {exact['dist']:.4f})")
    for label, x in list(res["arms"].items()) + [(f"probe {int(k):+d}", v) for k, v in res["probes"].items()]:
        st = x["stats"]
        if st["mismatch"] or st["unmatched_requests"] or st["mask_wrong"]:
            fails.append(f"{label}: bookkeeping failed ({st['mismatch']} tokens were not the token at their position, "
                         f"{st['unmatched_requests']} spans matched no request, {st['mask_wrong']} mask values wrong)")
    verdict = "PASS" if not fails else "FAIL"
    book = {k: v["stats"] for k, v in list(res["arms"].items()) + [(f"probe {k}", v) for k, v in res["probes"].items()]}
    tail = (f"\nbookkeeping: {sum(b['tokens'] for b in book.values())} tokens and {sum(b['mask_values'] for b in book.values())} "
            f"mask values checked, {sum(b['mismatch'] for b in book.values())} wrong tokens, "
            f"{sum(b['mask_wrong'] for b in book.values())} wrong mask values\n\n{verdict}" + "".join(f"\n  {f}" for f in fails))
    print(tail)
    (out / f"hf_ref_{a.dtype}.json").write_text(json.dumps(ref))
    if a.dtype != "bfloat16":
        print(f"(reference at {a.dtype}: hf_ref_{a.dtype}.json written, the bf16 report is left as it was)")
        return
    (out / "report.json").write_text(json.dumps({"verdict": verdict, "fails": fails, "report": report, "bookkeeping": book,
                                                 "adapters": res["adapters"], "model": res["model"], "lang": res["lang"]}, indent=1))
    (out / "report.txt").write_text("\n".join(lines) + tail + "\n")


def phase_noise(a):
    """How far HF is from itself at another precision, per arm: the honest floor for that arm. A
    strong random adapter can push the model into flat distributions where rounding alone moves
    the top five a lot (measured on 3B, four languages interleaved: read 0.031 HF-vs-HF against
    0.033 vLLM-vs-HF). An arm that fails the fixed 0.02 bound is therefore re-judged here: it
    passes if vLLM is no more than 1.5 times as far from HF as HF is from itself."""
    out = Path(a.out)
    x, y = (json.loads((out / f"hf_ref_{d}.json").read_text()) for d in ("bfloat16", "float32"))
    rep = json.loads((out / "report.json").read_text())
    lines = [f"{'arm':8s} {'HF bf16 vs HF fp32':>20s} {'vLLM vs HF bf16':>18s}"]
    floors = {}
    for arm in x:
        d = [0.5 * sum(abs(math.exp(sx[k]) - math.exp(sy[k])) for k in sx) for rx, ry in zip(x[arm], y[arm]) for sx, sy in zip(rx, ry)]
        floors[arm] = sum(d) / len(d)
        key = f"{arm} | " + ("no adapter" if arm == "base" else "same masks")
        lines.append(f"{arm:8s} {floors[arm]:20.4f} {rep['report'][key]['dist']:18.4f}")
    fails = []
    for f in rep["fails"]:
        arm = f.split(":")[0]
        within = arm in floors and rep["report"][f"{arm} | same masks"]["dist"] <= 1.5 * floors[arm]
        if within and ("is above 0.02" in f or "top-token match" in f):
            lines.append(f"  re-judged, passes: {f}")
        else:
            fails.append(f)
    verdict = "PASS" if not fails else "FAIL"
    lines += ["", f"{verdict} (against the measured precision floor)"] + [f"  {f}" for f in fails]
    print("\n".join(lines))
    rep.update({"verdict_fixed_bound": rep.get("verdict_fixed_bound", rep["verdict"]), "verdict": verdict,
                "fails_after_floor": fails, "precision_floor": floors})
    (out / "report.json").write_text(json.dumps(rep, indent=1))
    with open(out / "report.txt", "a") as fh:
        fh.write("\n" + "\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="phase", required=True)
    v = sub.add_parser("vllm")
    v.add_argument("--model", required=True)
    v.add_argument("--lang", default="te", help="one language, or several comma-separated (interleaved)")
    v.add_argument("--out", required=True)
    v.add_argument("--n", type=int, default=48)
    v.add_argument("--steps", type=int, default=24)
    v.add_argument("--read-adapter", default=None)
    v.add_argument("--write-adapter", default=None)
    v.add_argument("--rank", type=int, default=16)
    v.add_argument("--b-std", type=float, default=0.03)
    v.add_argument("--probe-std", type=float, default=0.1)
    v.add_argument("--gpu-mem", type=float, default=0.24)
    v.add_argument("--max-model-len", type=int, default=10240)
    v.add_argument("--no-prefix-cache", action="store_true")
    h = sub.add_parser("hf")
    h.add_argument("--out", required=True)
    h.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    nz = sub.add_parser("noise")
    nz.add_argument("--out", required=True)
    a = ap.parse_args()
    {"vllm": phase_vllm, "hf": phase_hf, "noise": phase_noise}[a.phase](a)


if __name__ == "__main__":
    main()
