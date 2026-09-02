#!/usr/bin/env python
"""GPU smoke for a model on a NEW vLLM env — run before spending a non-resumable c3 on it.

`c3` writes nothing until the very end and does not resume, so a model that loads but decodes
badly costs the whole phase. The cheap failures this catches, in the order they bite:

  1. the engine cannot load the arch at all (the `KeyError: 'qwen3'` class, jobs 301052/301053);
  2. it loads but the KV window does not fit, or the prompt overruns `max_model_len` and vLLM
     returns ZERO tokens with finish_reason="length" instead of erroring (Correction #4 — this
     is exactly how `te` was "floored" for a month);
  3. it decodes but the chat template is wrong for the mode, so `<think>` never closes,
   `strip_reasoning` returns "" and every item scores WRONG rather than truncated;
  4. accuracy is floored by a parse mismatch rather than by the model.

Deliberately runs the SAME seam c3 does — `run_eval` with `model=None` under `E5_ENGINE=vllm`,
the KV window sized from the actual longest prompt — so a pass here means the production path
works, not that some adjacent path does. One mode per process: two vLLM engines in one process
would either fight for VRAM or silently reuse the first one's cached runner and its window.

  E5_ENABLE_THINKING=1 python scripts/qwen3_vllm_smoke.py --model Qwen/Qwen3-8B --n 8
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_root / "src"))

from benchmarks import load_benchmark  # noqa: E402
from config import Config, get_device  # noqa: E402
from corpus import build_chat_inputs  # noqa: E402
from evaluate import run_eval  # noqa: E402
from models import model_spec  # noqa: E402

# `en` is the ceiling check (a floored `en` means the template or the parser is wrong, never the
# model); `sw` is the floor check (it is the weakest language in the ladder, so a plausible-looking
# `sw` number is the tell that the parser is scoring something other than the answer).
LANGS = ["en", "sw"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--n", type=int, default=8, help="MGSM items per language")
    ap.add_argument("--n-shot", type=int, default=8)
    ap.add_argument("--min-en-acc", type=float, default=0.5,
                    help="fail if en accuracy is below this — a floored ceiling is a bug, not a result")
    args = ap.parse_args()

    os.environ["E5_ENGINE"] = "vllm"
    think_env = os.environ.get("E5_ENABLE_THINKING")
    mode = "unset" if think_env is None else (
        "think" if think_env not in ("", "0", "false", "False") else "nothink")

    cfg = Config(model_name=args.model, dtype="bfloat16")
    spec = model_spec(args.model)
    # Mirror e8_prajna.sbatch's c3 rule exactly: a reasoning run falls through to the registry cap,
    # a non-reasoning one is floored at 1024. Reading PC_MAX_NEW keeps the two in one place.
    max_new = int(os.environ["PC_MAX_NEW"]) if os.environ.get("PC_MAX_NEW") \
        else (spec.max_new_tokens or 512)
    print(f"== smoke: {args.model} | thinking={mode} | max_new={max_new} "
          f"| is_reasoning={spec.is_reasoning} | sampling={spec.gen.do_sample}", flush=True)

    items = []
    for lang in LANGS:
        items += load_benchmark("mgsm", lang, "test", cfg=cfg, n=args.n, seed=0, n_shot=args.n_shot)
    print(f"   {len(items)} items over {LANGS}", flush=True)

    # Same window sizing as c3: from the ACTUAL longest templated prompt, never below 8192.
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(cfg.model_name)
    enc = tok(build_chat_inputs(tok, [it.prompt for it in items]))["input_ids"]
    longest = max(len(x) for x in enc)
    want = max(8192, longest + max_new + 128)
    os.environ.setdefault("E5_VLLM_MAX_MODEL_LEN", str(want))
    print(f"   longest prompt {longest} tok + {max_new} new -> max_model_len={want}", flush=True)

    df = run_eval(None, tok, items, hooks=None, device=get_device(),
                  max_new_tokens=max_new, model_name=cfg.model_name)

    fail = []
    empty = int((df.n_new_tokens == 0).sum())
    print(f"\n   engine={df.engine.unique().tolist()}  empty generations={empty}/{len(df)}  "
          f"max n_new_tokens={int(df.n_new_tokens.max())} (cap {max_new})  "
          f"truncated={int(df.truncated.sum())}")
    for lang, g in df.groupby("lang"):
        print(f"   {lang}: acc={g.correct.mean():.3f}  median_new={int(g.n_new_tokens.median())}  "
              f"out_lang={g.output_lang.value_counts().head(2).to_dict()}")

    # (2) the Correction #4 failure: zero-token generations are silent on the accuracy axis.
    if empty:
        fail.append(f"{empty} zero-token generations — the KV window is too small for these prompts")
    # (3) the thinking boundary must actually close, or strip_reasoning eats the answer.
    if spec.is_reasoning and mode != "nothink":
        unclosed = int(df.output.astype(str).str.contains("<think>").sum())
        print(f"   rows still carrying a literal '<think>' after strip_reasoning: {unclosed}")
        if unclosed:
            fail.append(f"{unclosed} rows kept an unclosed <think> — the trace is being cut")
    # (4) a floored ceiling language is a template/parse bug, not a model result.
    en_acc = df[df.lang == "en"].correct.mean()
    if en_acc < args.min_en_acc:
        fail.append(f"en accuracy {en_acc:.3f} < {args.min_en_acc} — template or parser mismatch")

    if fail:
        print("\nSMOKE FAILED:")
        for f in fail:
            print(f"  - {f}")
        return 1
    print(f"\nSMOKE OK ({mode}) — engine loads, window fits, en={en_acc:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
