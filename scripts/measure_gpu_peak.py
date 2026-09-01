#!/usr/bin/env python
"""Measure the peak GPU memory of the `extract` model pass, without touching any cache.

Why this exists
---------------
Nothing in the pipeline has ever recorded a GPU memory figure on Prajna. `src/extract.py`'s
memory helpers were written on a Mac and were MPS-only, so on CUDA they returned NaN and the
per-batch profile line printed nothing useful; `sacct`'s MaxRSS is host RAM; and the sbatch
wrappers only ever queried the card's *capacity*, never its usage. That left the question that
actually matters unanswered — does a 7B/8B extraction fit an L40S, and can this whole line of
work therefore route around the `dgx` QOS ceiling permanently?

Re-running the real `extract` phase cannot answer it, because `load_or_extract_acts` returns
early once the cache is on disk, and deleting a 33-46 GB cache to force a re-extraction is both
expensive and dangerous while downstream jobs are reading it.

What it measures
----------------
The peak is set by the largest single forward pass, not by how many prompts you run: batches are
capped at `max_batch_tokens` padded tokens, and the per-batch transient (hidden states for every
layer, since extraction runs `output_hidden_states=True`) is what ratchets the allocator. So we
run the *worst-case* batches only — the longest prompts in the corpus, which is where a batch
either hits the token cap or, for a single over-long prompt, exceeds it alone.

Selecting the longest prompts is the whole point. A random subsample would be dominated by short
prompts, would never hit the token cap, and would understate the peak. Do not "simplify" this to
`prompts[:k]`.

Usage (needs a GPU, so run it under an sbatch, not on the login node):

    python scripts/measure_gpu_peak.py --model Qwen/Qwen3-8B --batch-size 128 --n-longest 256
"""
from __future__ import annotations

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402

from config import Config, get_device  # noqa: E402
from corpus import (  # noqa: E402
    _load_records,
    build_chat_inputs,
    load_parallel,
    select_problem_indices,
)
from extract import (  # noqa: E402
    _dev_peak_mem_gb,
    _dev_reset_peak_mem,
    extract_last_token_per_layer,
    load_model_and_tokenizer,
)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="HF model id, e.g. Qwen/Qwen3-8B")
    ap.add_argument("--n-samples", type=int, default=7500,
                    help="corpus size to select from — must match the real cache (default 7500)")
    ap.add_argument("--batch-size", type=int, default=128,
                    help="the production value the e9 sbatch passes (default 128)")
    ap.add_argument("--n-longest", type=int, default=256,
                    help="how many of the longest prompts to actually run (default 256)")
    args = ap.parse_args()

    cfg = Config(model_name=args.model, n_samples=args.n_samples)
    device = get_device()
    if not (torch.cuda.is_available() and str(device).startswith("cuda")):
        print(f"ERROR: no CUDA device (get_device() -> {device}). Run this under an sbatch with "
              f"--gres=gpu:1; there is nothing to measure on CPU.", file=sys.stderr)
        return 2

    props = torch.cuda.get_device_properties(device)
    total = props.total_memory / 1024 ** 3
    print(f"card: {props.name}  {total:.2f} GiB total", flush=True)

    # --- weights-only baseline, so the transient can be separated from the model itself -------
    _dev_reset_peak_mem(device)
    model, tok = load_model_and_tokenizer(cfg, device)
    w_alloc, w_res = _dev_peak_mem_gb(device)
    print(f"after weight load: allocated {w_alloc:.2f} GiB, reserved {w_res:.2f} GiB", flush=True)

    # --- same problem selection and templating the real extraction uses ------------------------
    canonical = _load_records(cfg.langs[0], cfg)
    indices, _ = select_problem_indices(
        canonical, cfg.n_samples, sample=cfg.sample, seed=cfg.seed, strata_keys=cfg.strata_keys
    )
    prompts = load_parallel(
        cfg.langs, n=cfg.n_samples, prompt_key=cfg.prompt_key, cfg=cfg, indices=indices
    )

    # Rank every prompt in every language by templated token length and keep the longest overall.
    # `build_chat_inputs` is the same path extraction uses, so the lengths are the real ones.
    # Score by TEMPLATED length (that is what the model actually sees) but keep the RAW prompt:
    # extract_last_token_per_layer templates whatever it is handed, so passing a templated string
    # back into it would double-template and measure a batch the real run never builds.
    scored: list[tuple[int, str, str]] = []
    for lang in cfg.langs:
        raw = prompts[lang]
        templated = build_chat_inputs(tok, raw)
        for raw_text, ids in zip(raw, tok(templated)["input_ids"]):
            scored.append((len(ids), lang, raw_text))
    scored.sort(key=lambda r: r[0], reverse=True)
    worst = scored[: args.n_longest]
    print(f"corpus: {len(scored)} prompts over {len(cfg.langs)} langs | "
          f"longest {worst[0][0]} tok ({worst[0][1]}), median of selection {worst[len(worst)//2][0]} tok",
          flush=True)

    raw_by_lang: dict[str, list[str]] = {}
    for _length, lang, raw_text in worst:
        raw_by_lang.setdefault(lang, []).append(raw_text)

    # --- the measurement ----------------------------------------------------------------------
    _dev_reset_peak_mem(device)
    n_run = 0
    for lang, texts in raw_by_lang.items():
        extract_last_token_per_layer(
            model, tok, texts, device, args.batch_size, profile=True, pbar=None
        )
        n_run += len(texts)
    p_alloc, p_res = _dev_peak_mem_gb(device)

    print()
    print(f"ran {n_run} worst-case prompts at bs={args.batch_size}")
    print(f"PEAK GPU: allocated {p_alloc:.2f} GiB, reserved {p_res:.2f} GiB "
          f"of {total:.2f} GiB ({100 * p_res / total:.1f}% of card), "
          f"headroom {total - p_res:.2f} GiB")
    print(f"  of which weights ~{w_res:.2f} GiB, transient ~{p_res - w_res:.2f} GiB")
    print("  note: excludes the CUDA context (~0.3-0.6 GiB); nvidia-smi reads slightly higher.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
