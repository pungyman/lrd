#!/usr/bin/env python
"""Per-model smoke test — run BEFORE trusting any intervention delta on a new model.

Different models have different inference processes and template nuances; this catches, cheaply and
early: the silent-floor bug (template/parse mismatch flooring the clean baseline), a non-standard
architecture that would make every intervention hook a silent no-op or crash, and a token-cap / EOS
mismatch. It is the operational gate the H100 run-plan (§8) calls for.

For one model it:
  1. loads via the same spec-driven loader the pipeline uses (auto trust_remote_code / dtype / eos);
  2. asserts the `model.model.layers` hook path exists (and matches the registry n_layers) — the
     exact path `intervene.interventions` uses; a ChatGLM-style `transformer.encoder.layers` fails;
  3. dumps the templated MGSM prompt (thinking on/off per the model's reasoning flag) so the
     `<think>` boundary is human-verifiable;
  4. runs a tiny CLEAN MGSM eval on high-resource langs and asserts the mean clears ~0.4 (a floored
     baseline = template/parse mismatch, not a result);
  5. reports the max generated length vs the cap (EOS should terminate well before the cap).

Not a pytest (loads a real model / hits the network). Usage:
    .venv/bin/python scripts/smoke_model.py --model Qwen/Qwen3-8B
    .venv/bin/python scripts/smoke_model.py --model meta-llama/Llama-3.1-8B-Instruct --n 30
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_root / "src"))

import torch  # noqa: E402
from benchmarks import load_benchmark  # noqa: E402
from config import Config, get_device  # noqa: E402
from corpus import build_chat_inputs  # noqa: E402
from evaluate import aggregate, run_eval  # noqa: E402
from extract import load_model_and_tokenizer  # noqa: E402
from models import model_spec  # noqa: E402

HI_RESOURCE = ["en", "de", "es", "fr"]


def main() -> int:
    ap = argparse.ArgumentParser(description="Per-model smoke test (load, arch, template, clean-MGSM floor).")
    ap.add_argument("--model", required=True, help="HF model id.")
    ap.add_argument("--langs", nargs="*", default=HI_RESOURCE, help="Languages for the clean MGSM check.")
    ap.add_argument("--n", type=int, default=20, help="MGSM items per language.")
    ap.add_argument("--n-shot", type=int, default=0, help="MGSM few-shot exemplars (0 = zero-shot).")
    ap.add_argument("--floor", type=float, default=0.4, help="Min hi-resource mean acc to pass.")
    args = ap.parse_args()

    cfg = Config(model_name=args.model)
    device = get_device()
    spec = model_spec(args.model)
    print(f"# smoke: {args.model}")
    print(f"  spec: reasoning={spec.is_reasoning} cap={spec.max_new_tokens} "
          f"trust_remote_code={spec.trust_remote_code} angular={spec.angular} fit={spec.fit}")

    model, tok = load_model_and_tokenizer(cfg, device)

    # (2) architecture / hook-path assertion — the exact attribute intervene.interventions walks.
    assert hasattr(model, "model") and hasattr(model.model, "layers"), (
        f"{args.model}: no `model.model.layers` — intervention hooks would silently no-op or crash "
        f"(loaded {type(model).__name__}; a custom/ChatGLM-style arch needs a different hook path)")
    n_layers = len(model.model.layers)
    tag = "OK" if (spec.n_layers is None or n_layers == spec.n_layers) else f"!= registry {spec.n_layers}"
    print(f"  arch OK: model.model.layers = {n_layers} layers ({tag})")

    # (3) template dump — verify the thinking boundary for this model's chat template.
    probe = load_benchmark("mgsm", args.langs[0], "test", cfg=cfg, n=1, seed=0, n_shot=args.n_shot)
    templated = build_chat_inputs(tok, [probe[0].prompt], enable_thinking=spec.is_reasoning)[0]
    print(f"  template (enable_thinking={spec.is_reasoning}); ends with <think>: "
          f"{templated.rstrip().endswith('<think>')}")
    print("  --- templated prompt (last 300 chars) ---")
    print("  " + templated[-300:].replace("\n", "\n  "))
    print("  ------------------------------------------")

    # (4) clean MGSM floor — the silent-floor catch.
    items = []
    for lang in args.langs:
        items += load_benchmark("mgsm", lang, "test", cfg=cfg, n=args.n, seed=0, n_shot=args.n_shot)
    df = run_eval(model, tok, items, hooks=None, device=device, model_name=args.model)
    agg = aggregate(df, n_boot=200, seed=0)
    per_lang = {r["lang"]: r["acc"] for _, r in agg.iterrows()}
    mean_hi = sum(per_lang.get(l, 0.0) for l in args.langs) / len(args.langs)
    print("  clean MGSM per-lang acc: "
          + ", ".join(f"{l} {per_lang.get(l, float('nan')):.3f}" for l in args.langs))
    if "response_fidelity" in agg.columns:
        print("  response fidelity: "
              + ", ".join(f"{r['lang']} {r.get('response_fidelity', float('nan')):.2f}"
                          for _, r in agg.iterrows()))
    print(f"  hi-resource mean: {mean_hi:.3f} (floor {args.floor})")

    # (5) EOS-before-cap: generate a few items directly and confirm the batch stops before the cap.
    cap = spec.max_new_tokens or 512
    sample = build_chat_inputs(tok, [it.prompt for it in items[:3]], enable_thinking=spec.is_reasoning)
    enc = tok(sample, return_tensors="pt", padding=True).to(device)
    gkw = {"max_new_tokens": cap, "pad_token_id": tok.pad_token_id, "do_sample": spec.gen.do_sample}
    if spec.gen.do_sample:
        gkw.update(temperature=spec.gen.temperature, top_p=spec.gen.top_p)
        if spec.gen.top_k is not None:
            gkw["top_k"] = spec.gen.top_k
    with torch.no_grad():
        out = model.generate(**enc, **gkw)
    new_tokens = int(out.shape[1] - enc["input_ids"].shape[1])
    print(f"  EOS check: longest of 3 gens = {new_tokens} new tokens vs cap {cap} "
          f"({'EOS fired' if new_tokens < cap else 'HIT CAP — check EOS / raise cap'})")

    ok = mean_hi >= args.floor
    print(f"# RESULT: {'PASS' if ok else 'FAIL'} "
          f"(hi-resource {mean_hi:.3f} {'>=' if ok else '<'} {args.floor})")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
