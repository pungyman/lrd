#!/usr/bin/env python
"""C3 -- the prompt-level control: what does a one-line prompt change buy, with no intervention?

Task C3 of docs/workshop/proposal_and_plan.md. The paper argues that language-subspace ablation
raises MGSM accuracy by moving the model toward answering in English. The obvious question a
reviewer asks next is: how much of that could you get by simply *asking*? If a prompt change
matches the intervention's accuracy gain, the intervention's accuracy story is fully deflated,
because a prompt costs nothing and does not pretend to be a claim about representations.

Three conditions, NO intervention anywhere -- no hooks, no subspace, no activation cache. This
script therefore needs only the model, and can run before/independently of any extraction.

  clean         the paper's own baseline: native `n_shot` localized exemplars, localized answer
                cue. Re-run here rather than reused so all three arms share one decode path.
  en_cot        native-language QUESTION, but ENGLISH exemplars and the English "Answer:" cue --
                i.e. "reason and answer in English about this Bengali problem". The cheap
                intervention-free way to get English-language reasoning. (Standard MGSM en-CoT.)
  en_question   the ENGLISH TRANSLATION of the same problem, with English exemplars -- the
                translate-everything upper bound. Available for free because MGSM is parallel,
                so problem i in every language is the same problem.

The comparison of interest is `en_cot - clean` in ACCURACY against the intervention's accuracy
gains from A1, and `en_cot`'s response fidelity (which will be ~English, i.e. the same
substitution, but honestly labelled as a prompt choice rather than as disentanglement).

Evaluated on the FROZEN TEST HALF (the same seeded split, hence the same 125 problems per
language, as every other number in the paper), so rows join to results/E8 by `id`.

Output: results/E8/promptctl_items_<tag>.csv   per-item rows, all three conditions
        results/E8/promptctl_agg_<tag>.csv     per (task, lang, cond) acc + fidelity + CI
        results/E8/promptctl_paired_<tag>.csv  en_cot - clean and en_question - clean, paired
                                               (which is which: the `contrast` column)

Knobs: E5_MODEL, PC_LANGS, PC_NSHOT (default 8, matching the rest of the paper), HTH_DTYPE,
       E5_EVAL_BATCH, E5_EVAL_MAX_BATCH_TOKENS, PC_MAX_NEW (default 512),
       E5_ENGINE=hf|vllm (default hf), PC_DRYRUN=1.

ENGINE. `E5_ENGINE=vllm` routes the three conditions through the production seam in
`evaluate.run_eval` -- legal here because all three arms are UNHOOKED (`hooks=None`), so the
fail-loud hooks-without-spec guard never trips and no intervention can vanish silently. No HF model
is loaded on that path (its VRAM goes to the engine), matching `scripts/e9_tradeoff_grid.py`. The KV
window is sized from the ACTUAL longest prompt across all three conditions and floored at 8192: the
long pole is the native 8-shot `te` prompt (~4.9k tokens on Qwen2.5's byte-fallback BPE), and at
4096 vLLM admits an over-long prompt and returns zero tokens with finish_reason="length" -- silent
empties, not an error. NOTE `HTH_DTYPE` is a no-op on the vLLM path: `evaluate._get_vllm_runner`
passes no dtype, so `VllmRunner` uses its own bfloat16 default (identical to this script's default).
"""
from __future__ import annotations

import os
import pathlib
import sys

_root = next(p for p in [pathlib.Path.cwd(), *pathlib.Path.cwd().parents]
             if (p / "src" / "config.py").exists())
sys.path.insert(0, str(_root / "src"))

import pandas as pd
import torch

from benchmarks import BenchItem, _load_hf_split, eval_languages, split_dev_test
from config import Config, get_device, set_seeds
from evaluate import aggregate, paired_delta, run_eval
from extract import load_model_and_tokenizer
from prompts import build_mgsm_prompt

set_seeds(0)

_DT = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[
    os.environ.get("HTH_DTYPE", "bf16")]
cfg = Config(model_name=os.environ.get("E5_MODEL", "Qwen/Qwen2.5-7B-Instruct"), dtype=_DT)
TAG = cfg.model_name.split("/")[-1]
N_SHOT = int(os.environ.get("PC_NSHOT", "8"))
MAX_NEW = int(os.environ.get("PC_MAX_NEW", "512"))
ENGINE = os.environ.get("E5_ENGINE", "hf").strip().lower()
DRYRUN = os.environ.get("PC_DRYRUN", "") not in ("", "0")
OUT = _root / "results" / "E8"
OUT.mkdir(parents=True, exist_ok=True)

LANGS = [l for l in (os.environ.get("PC_LANGS") or ",".join(eval_languages("mgsm", cfg))).split(",")
         if l and l != "en"]          # en is the reference, not a condition to translate into


def exemplars(lang: str) -> list[dict]:
    """The same first-`n_shot` train records `benchmarks._load_mgsm` uses, so `clean` here is
    byte-identical to the prompts behind the A1 numbers."""
    if N_SHOT <= 0:
        return []
    train = _load_hf_split("mgsm", lang, "train")
    return [{"question": r["question"], "answer": r.get("answer") or ""}
            for r in list(train)[:N_SHOT]]


def build_items() -> dict[str, list[BenchItem]]:
    """Three parallel item lists per condition, all on the frozen test half, aligned by id."""
    en_ex = exemplars("en")
    en_rows = list(_load_hf_split("mgsm", "en", "test"))
    conds: dict[str, list[BenchItem]] = {"clean": [], "en_cot": [], "en_question": []}

    for lang in LANGS:
        native_ex = exemplars(lang)
        rows = list(_load_hf_split("mgsm", lang, "test"))
        if len(rows) != len(en_rows):
            raise ValueError(f"{lang}: {len(rows)} test rows vs en {len(en_rows)} -- MGSM should "
                             f"be parallel; en_question alignment would be wrong")
        built = {k: [] for k in conds}
        for i, r in enumerate(rows):
            gold, meta = str(r["answer_number"]), {"id": f"mgsm-{lang}-{i}", "n_shot": N_SHOT}
            # clean: exactly what benchmarks._load_mgsm produces
            built["clean"].append(BenchItem(
                task="mgsm", lang=lang, gold=gold, meta={**meta, "instr_lang": lang},
                prompt=build_mgsm_prompt({"question": r["question"], "lang": lang},
                                         native_ex, n_shot=N_SHOT, instr_lang=lang)))
            # en_cot: native question, English exemplars + English answer cue (lang="en" selects it)
            built["en_cot"].append(BenchItem(
                task="mgsm", lang=lang, gold=gold, meta={**meta, "instr_lang": "en"},
                prompt=build_mgsm_prompt({"question": r["question"], "lang": "en"},
                                         en_ex, n_shot=N_SHOT, instr_lang="en")))
            # en_question: the English twin of the SAME problem index.
            # NB this prompt does not depend on `lang`, and split_dev_test picks the same 125
            # indices in every language (it keys on meta["id"], whose prefix is constant within a
            # language), so en_question is the same 125 English prompts repeated once per language
            # -- 1125 of 3750 generations are redundant, and its per-language accuracies are one
            # number. KEEP the duplication anyway: the per-language copies are what let
            # evaluate.paired_delta pair within (model, task, lang). Report it as a single ceiling.
            en_r = en_rows[i]
            if str(en_r["answer_number"]) != gold:
                raise ValueError(f"{lang}[{i}]: gold {gold} != en twin {en_r['answer_number']} -- "
                                 f"the parallel-index assumption is violated, refusing to proceed")
            built["en_question"].append(BenchItem(
                task="mgsm", lang=lang, gold=gold, meta={**meta, "instr_lang": "en"},
                prompt=build_mgsm_prompt({"question": en_r["question"], "lang": "en"},
                                         en_ex, n_shot=N_SHOT, instr_lang="en")))
        # the frozen test half, same seeded split as everything else in the paper
        for k in conds:
            _, test = split_dev_test(built[k], dev_frac=0.5, seed=0)
            conds[k].extend(test)
    return conds


def main() -> None:
    conds = build_items()
    n = len(conds["clean"])
    print(f"model={cfg.model_name} engine={ENGINE} langs={LANGS} n_shot={N_SHOT} "
          f"max_new={MAX_NEW}")
    print(f"items per condition: {n} ({n // len(LANGS)} per language x {len(LANGS)} languages)")
    for k in conds:
        assert len(conds[k]) == n, f"{k}: {len(conds[k])} != {n} -- conditions must stay aligned"
    ids = {k: [it.meta["id"] for it in v] for k, v in conds.items()}
    assert ids["clean"] == ids["en_cot"] == ids["en_question"], "id order diverged across conditions"
    # Everything above is model-free, and the two asserts ARE the correctness gate on the three-way
    # construction, so PC_DRYRUN exercises them offline -- no weights, no GPU, no engine.
    if DRYRUN:
        print(f"PC_DRYRUN: {len(conds)} conds x {n} items = {len(conds) * n} generations "
              f"-- exiting before any model/engine load")
        return

    device = get_device()
    if ENGINE == "vllm":
        # No HF model: run_eval ignores it on this path, so that VRAM goes to the engine. Size the
        # KV window from the ACTUAL longest prompt over ALL THREE conditions and never below 8192
        # -- see the module docstring. `setdefault` so an explicit env still wins.
        from transformers import AutoTokenizer

        from corpus import build_chat_inputs
        model, tok = None, AutoTokenizer.from_pretrained(cfg.model_name)
        longest = 0
        for _items in conds.values():
            enc = tok(build_chat_inputs(tok, [it.prompt for it in _items]))["input_ids"]
            longest = max(longest, max(len(x) for x in enc))
        want_len = max(8192, longest + MAX_NEW + 128)
        os.environ.setdefault("E5_VLLM_MAX_MODEL_LEN", str(want_len))
        print(f"vLLM: longest prompt {longest} tok + {MAX_NEW} new -> "
              f"E5_VLLM_MAX_MODEL_LEN={os.environ['E5_VLLM_MAX_MODEL_LEN']} (floor 8192)",
              flush=True)
    else:
        model, tok = load_model_and_tokenizer(cfg, device)
    frames = []
    for cond, items in conds.items():
        print(f"--- {cond}: {len(items)} items", flush=True)
        df = run_eval(model, tok, items, hooks=None, cond=cond, device=device,
                      max_new_tokens=MAX_NEW, model_name=cfg.model_name,
                      batch_size=int(os.environ["E5_EVAL_BATCH"]) if os.environ.get("E5_EVAL_BATCH") else None,
                      max_batch_tokens=int(os.environ["E5_EVAL_MAX_BATCH_TOKENS"])
                      if os.environ.get("E5_EVAL_MAX_BATCH_TOKENS") else None)
        frames.append(df)

    items_df = pd.concat(frames, ignore_index=True)
    items_df.to_csv(OUT / f"promptctl_items_{TAG}.csv", index=False)
    # aggregate() groups by (model, task, lang) ONLY and copies `cond` from the first row, so it
    # must be called per condition -- passing a multi-condition frame silently mislabels rows.
    # Same pattern as e7_fixed_headtohead.py / e6_phase2_behavioral.py.
    agg = pd.concat([aggregate(g).assign(cond=c) for c, g in items_df.groupby("cond")],
                    ignore_index=True)
    agg.to_csv(OUT / f"promptctl_agg_{TAG}.csv", index=False)
    # `paired_delta` emits no column naming the comparison, so stamp `contrast` ourselves before
    # concatenating: without it the two blocks of rows are indistinguishable in the CSV and the
    # reader has to know the concat order to tell an en_cot delta from an en_question one.
    paired = pd.concat([paired_delta(items_df, c, "clean").assign(contrast=f"{c}-clean")
                        for c in ("en_cot", "en_question")], ignore_index=True)
    paired.to_csv(OUT / f"promptctl_paired_{TAG}.csv", index=False)

    print(f"\nwrote promptctl_{{items,agg,paired}}_{TAG}.csv to {OUT}")
    print("\n--- accuracy / response fidelity by condition (mean over languages) ---")
    # `aggregate` names the accuracy column `acc`, not `accuracy`.
    print(agg.groupby("cond")[["acc", "response_fidelity"]].mean().to_string())
    print("\n--- the comparison that matters: en_cot - clean, per language ---")
    cols = ["lang", "n", "acc_a", "acc_b", "delta", "delta_lo", "delta_hi"]
    print(paired[paired.contrast == "en_cot-clean"][cols].to_string(index=False))


if __name__ == "__main__":
    main()
