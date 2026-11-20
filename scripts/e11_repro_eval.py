"""E11 positive control, step 1: does OUR evaluation reproduce the blog's Experiment 8 numbers?

    python scripts/e11_repro_eval.py --model Qwen/Qwen3.5-0.8B --tag base
    python scripts/e11_repro_eval.py --model RikiyaT/Qwen3.5-0.8B-weight-space-programming --tag blog-edit
    python scripts/e11_repro_eval.py --model ... --tag smoke --n 25 --sets math500     # quick check

Takehi, Teoh, Zhang & Khattab (2026) report, for Qwen3.5-0.8B with thinking ON: MATH-500 7.9%
unedited (93% of answers hit the 32,768-token cap) and 48.1% after Astra's 50-pass edit (33.1%
cut); GSM8K 13.8% -> 67.1%. An independent re-run of the released edited checkpoint got 51.0% on
MATH-500 (31.6% cut). Before any agent run on this task, our harness must reproduce these, or a
null from our agent would say more about our evaluation than about the method.

The protocol is copied from their published evaluation code (github.com/RikiyaT/lm_understand-logs,
exp8_math/code: evaluate.py protocol "think35", mathqa.py), read 2026-11-19:
- prompt: the problem + "\\n" + "Please reason step by step, and put your final answer within
  \\boxed{}." as a single user message, zero-shot, chat template with enable_thinking=True;
- sampling: temperature 0.6, top_p 0.95, top_k 20, presence_penalty 1.5, max_tokens 32768;
  vLLM LLM(seed=0, max_model_len = max_tokens + 2048), one SamplingParams(n=samples) per problem;
- samples per problem: MATH-500 4, GSM8K 2;
- answer: the last \\boxed{...} (brace-matched; falls back to \\fbox) in the text after the last
  "</think>"; correct if math-verify says verify(parse("\\boxed{gold}"), parse("\\boxed{pred}"));
- cut: vLLM finish_reason == "length".
Data: MATH-500 = HuggingFaceH4/MATH-500 (test); GSM8K = openai/gsm8k main test, gold after "####".

Output: results/E11/repro/<tag>/{<set>.jsonl.gz, summary.json}; each row keeps the first and last
2,000 characters of the completion (the full text of 2,000 32k-token answers is ~250 MB).
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import signal
import sys
import time
from pathlib import Path

# No FlashInfer sampler: it JIT-compiles and needs ninja/nvcc, which the L40S box lacks (the same
# crash as Neysa job 356; e11.backends.VllmBackend sets this too).
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

ROOT = Path(__file__).resolve().parents[1]
INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."
SAMPLING = {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "presence_penalty": 1.5}
SAMPLES = {"math500": 4, "gsm8k": 2}


# --- data ---------------------------------------------------------------------------------------

def load_set(name: str) -> list[dict]:
    from datasets import load_dataset
    if name == "math500":
        ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
        return [{"id": f"math500-{i}", "problem": r["problem"], "gold": str(r["answer"])} for i, r in enumerate(ds)]
    if name == "gsm8k":
        ds = load_dataset("openai/gsm8k", "main", split="test")
        return [{"id": f"gsm8k-{i}", "problem": r["question"],
                 "gold": r["answer"].split("####")[-1].strip().replace(",", "")} for i, r in enumerate(ds)]
    raise ValueError(name)


# --- scoring (mathqa.py) ------------------------------------------------------------------------

def answer_text(text: str) -> str:
    """The part after the last </think> (the whole text if the model never closed its thinking)."""
    i = text.rfind("</think>")
    return text[i + len("</think>"):] if i != -1 else text


def last_boxed(t: str) -> str | None:
    """Content of the last \\boxed{...} (brace-matched), else \\fbox{...}; '\\boxed 5' up to '$' or
    the line end; None if the last box never closes."""
    for cmd in ("\\boxed", "\\fbox"):
        i = t.rfind(cmd)
        if i == -1:
            continue
        j = i + len(cmd)
        if j < len(t) and t[j] == " ":
            m = re.match(r" ([^\$\n]*)", t[j:])
            return m.group(1).strip() if m else None
        if j < len(t) and t[j] == "{":
            depth = 0
            for k in range(j, len(t)):
                if t[k] == "{":
                    depth += 1
                elif t[k] == "}":
                    depth -= 1
                    if depth == 0:
                        return t[j + 1:k]
            return None
        return None
    return None


class _Timeout(Exception):
    pass


def is_correct(pred: str | None, gold: str) -> bool:
    if pred is None:
        return False
    from math_verify import parse, verify

    def _alarm(*_):
        raise _Timeout

    old = signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(5)
    try:
        return bool(verify(parse("\\boxed{" + gold + "}"), parse("\\boxed{" + pred + "}")))
    except Exception:
        return False
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


# --- run ----------------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True, help="HF repo id or local checkpoint dir")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--sets", default="math500,gsm8k")
    ap.add_argument("--n", type=int, default=None, help="first n problems per set (smoke tests)")
    ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    a = ap.parse_args()

    out = ROOT / "results" / "E11" / "repro" / a.tag
    out.mkdir(parents=True, exist_ok=True)
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    tok = AutoTokenizer.from_pretrained(a.model, revision=a.revision)
    llm = LLM(model=a.model, revision=a.revision, dtype="bfloat16", seed=0,
              max_model_len=a.max_tokens + 2048, gpu_memory_utilization=a.gpu_mem,
              limit_mm_per_prompt={"image": 0, "video": 0})
    summary = {"model": a.model, "revision": a.revision, "max_tokens": a.max_tokens, "sampling": SAMPLING,
               "n_cap": a.n, "sets": {}}
    for name in a.sets.split(","):
        items = load_set(name)[: a.n]
        prompts = [tok.apply_chat_template([{"role": "user", "content": it["problem"] + "\n" + INSTRUCTION}],
                                           tokenize=False, add_generation_prompt=True, enable_thinking=True)
                   for it in items]
        sp = SamplingParams(n=SAMPLES[name], max_tokens=a.max_tokens, **SAMPLING)
        t0 = time.time()
        res = llm.generate(prompts, sp, use_tqdm=False)
        secs = time.time() - t0
        rows, n_ok, n_cut, n_tok, n_noans = [], 0, 0, 0, 0
        for it, r in zip(items, res):
            for s_i, o in enumerate(r.outputs):
                if o.finish_reason not in ("stop", "length"):
                    raise RuntimeError(f"{it['id']}: unexpected finish_reason {o.finish_reason}")
                pred = last_boxed(answer_text(o.text))
                ok = is_correct(pred, it["gold"])
                cut = o.finish_reason == "length"
                n_ok += ok
                n_cut += cut
                n_tok += len(o.token_ids)
                n_noans += (pred is None and not cut)
                rows.append({"id": it["id"], "sample": s_i, "gold": it["gold"], "pred": pred, "correct": ok,
                             "cut": cut, "n_tokens": len(o.token_ids), "closed_think": "</think>" in o.text,
                             "head": o.text[:2000], "tail": o.text[-2000:] if len(o.text) > 2000 else ""})
        n = len(rows)
        s = {"problems": len(items), "samples": n, "accuracy": n_ok / n, "cut_share": n_cut / n,
             "no_answer_share": n_noans / n, "mean_tokens": n_tok / n, "minutes": round(secs / 60, 1)}
        summary["sets"][name] = s
        with gzip.open(out / f"{name}.jsonl.gz", "wt", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{a.tag} {name}: acc {s['accuracy']:.3f}  cut {s['cut_share']:.3f}  no-answer {s['no_answer_share']:.3f}  "
              f"mean tokens {s['mean_tokens']:.0f}  ({len(items)} problems x {SAMPLES[name]}, {s['minutes']} min)",
              flush=True)
        (out / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
