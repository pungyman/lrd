"""E12 LoRA, step 1: the unedited model's own correct solutions, which are the adapters' only targets.

    python scripts/e12_lora_data.py --model Qwen/Qwen2.5-3B-Instruct --lang te
    python scripts/e12_lora_data.py --model ... --lang bn --panel-from results/E11/<tag>/3b-bn-R-b50-opus-s0

Design: docs/experiments/E12_reading_vs_reasoning.md, *Method 3*. The rule is that an adapter may
learn the language but never the maths, so nothing here is a human solution: for each practice
question the frozen model is sampled, and only its own answers that are correct and complete are kept.

Questions. `train` is the agent's fixed practice panel for the language (512, drawn exactly as
`Harness._load_or_draw_panel` draws it, or read from `--panel-from`'s panel.json); `check` is 128
more practice questions outside that panel, used only to pick a checkpoint. Held-out and MGSM are
never touched.

For every question, on the unedited model with the eval's sampling (temperature / top-p / top-k
from the model's generation_config, as the agent runs use):

- `en`      k samples on the English version of the problem under the harness's English prompt;
            kept if correct, finished (not cut off) and not looping. The read adapter's targets.
- `native`  k samples on the question itself under the harness's native prompt; kept if correct
            *and* in the question's language, finished, not looping. The write adapter's targets.
- `native_fallback`  only where no native sample survived but an English one did: the model
            translates its own English solution, greedy, kept only if the result is in the
            language, still reaches the right answer and carries the same numbers.

Writes results/E12/<model_tag>/<lang>/solutions.jsonl (one row per question, with the kept texts
and their token ids) and coverage.json. **Read the coverage before training a write adapter**: a
cell where few questions have an own native solution would train mostly on fallback translations
written by a model that is weak in the language (E12 doc: that goes back to the user first).
"""
from __future__ import annotations

import argparse
import json
import sys
import zlib
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from e11 import practice as P  # noqa: E402
from e11.backends import Timer, chat_wrap, make_backend, resolve_model_dir  # noqa: E402
from e11.scoring import _nums, score_item  # noqa: E402

LANG_NAME = {"bn": "Bengali", "te": "Telugu", "sw": "Swahili"}


def out_dir(model: str, lang: str) -> Path:
    return ROOT / "results" / "E12" / model.split("/")[-1] / lang


def draw_panel(practice: list[dict], n: int, seed: int) -> list[str]:
    """The ids `Harness._load_or_draw_panel` draws for a `{lang: n, en: ...}` panel: the target
    language is the first draw from `default_rng(seed)`."""
    rng = np.random.default_rng(seed)
    return [practice[i]["id"] for i in rng.choice(len(practice), size=n, replace=False)]


def english_questions(lang: str, practice: list[dict]) -> dict[str, str]:
    """id -> the English version of the same problem. bn/sw share ids with practice_en (MathOctopus
    is parallel); Telugu's source parquet carries Sarvam's English original beside each translation."""
    if lang != "te":
        en = {p["id"]: p["question"] for p in P.load("practice", "en")}
        return {p["id"]: en[p["id"]] for p in practice if p["id"] in en}
    import pandas as pd
    df = pd.read_parquet(ROOT / "data" / "e11" / "raw" / "sarvam_gsm8k_indic_te_test.parquet")
    out = {}
    for p in practice:
        row = df.iloc[int(p["id"].rsplit("-", 1)[1])]
        if str(row["question"]).strip()[:40] != p["question"].strip()[:40]:
            raise RuntimeError(f"{p['id']}: the parquet row is not this question; the id mapping is wrong")
        out[p["id"]] = str(row["original_question"]).strip()
    return out


def seed_for(*parts) -> int:
    return zlib.crc32(":".join(str(x) for x in ("e12",) + parts).encode()) & 0x7FFFFFFF


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--lang", required=True, choices=sorted(LANG_NAME))
    ap.add_argument("--panel-from", default=None, help="an agent run dir: read its panel.json instead of drawing")
    ap.add_argument("--seed", type=int, default=0, help="the agent runs' seed (their panel is drawn with it)")
    ap.add_argument("--n-train", type=int, default=512)
    ap.add_argument("--n-check", type=int, default=128)
    ap.add_argument("--k-en", type=int, default=4)
    ap.add_argument("--k-native", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--gpu-mem", type=float, default=0.5)
    ap.add_argument("--no-fallback", action="store_true")
    ap.add_argument("--n", type=int, default=None, help="cap questions per split: smoke tests only")
    a = ap.parse_args()

    lang = a.lang
    practice = P.load("practice", lang)
    by_id = {p["id"]: p for p in practice}
    drawn = draw_panel(practice, a.n_train, a.seed)
    if a.panel_from:
        train_ids = json.loads((Path(a.panel_from) / "panel.json").read_text())["ids"][lang]
        print(f"panel from {a.panel_from}: {len(train_ids)} ids; the harness draw reproduces it: {train_ids == drawn}")
    else:
        train_ids = drawn
    rest = [p["id"] for p in practice if p["id"] not in set(train_ids)]
    rng = np.random.default_rng([a.seed, 1])
    check_ids = [rest[i] for i in rng.choice(len(rest), size=min(a.n_check, len(rest)), replace=False)]
    en_q = english_questions(lang, practice)
    items = [(i, "train") for i in train_ids[: a.n]] + [(i, "check") for i in check_ids[: a.n]]
    missing_en = [i for i, _ in items if i not in en_q]
    if missing_en:
        raise SystemExit(f"{len(missing_en)} questions have no English version, e.g. {missing_en[:3]}")

    model_dir = resolve_model_dir(a.model)
    gc = json.loads((Path(model_dir) / "generation_config.json").read_text())
    dec = {"temperature": gc.get("temperature", 0.7), "top_p": gc.get("top_p", 0.8), "top_k": gc.get("top_k", 20)}
    ex_lang, ex_en = P.mgsm_exemplars(lang), P.mgsm_exemplars("en")
    en_prompt = {i: P.build_prompt(en_q[i], "en", ex_en) for i, _ in items}
    nat_prompt = {i: P.build_prompt(by_id[i]["question"], lang, ex_lang) for i, _ in items}

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir)
    longest = max(len(tok(p).input_ids) for p in chat_wrap(tok, list(nat_prompt.values()) + list(en_prompt.values())))
    need = longest + a.max_tokens + 64
    be = make_backend("vllm", model_dir, max_model_len=max(8192, -(-need // 1024) * 1024),
                      gpu_memory_utilization=a.gpu_mem, hf_activations=False)
    eos = {t for t in (tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")) if t is not None}

    def sample(prompts: dict[str, str], k: int, kind: str, score_lang: str, native: bool) -> dict[str, list[dict]]:
        jobs = [(i, j) for i, _ in items for j in range(k)]
        with Timer() as t:
            gens = be.generate([prompts[i] for i, _ in jobs], max_tokens=a.max_tokens, seeds=[seed_for(kind, i, j) for i, j in jobs], **dec)
        kept: dict[str, list[dict]] = {i: [] for i, _ in items}
        why = Counter()
        for (i, j), g in zip(jobs, gens):
            q = en_q[i] if score_lang == "en" else by_id[i]["question"]
            r = score_item(g["text"], g["token_ids"], lang=score_lang, gold=by_id[i]["answer"],
                           max_tokens=a.max_tokens, question=q)
            ok = r["native_correct"] if native else r["correct"]
            if not ok:
                why["wrong" if not r["correct"] else "not in the language"] += 1
            elif g["finish_reason"] != "stop" or r["truncated"]:
                why["cut off"] += 1
            elif r["loop"]:
                why["looping"] += 1
            else:
                why["kept"] += 1
                kept[i].append({"text": g["text"], "ids": [x for x in g["token_ids"] if x not in eos]})
        print(f"{kind}: {len(jobs)} samples in {t.s / 60:.1f} min: {dict(why)}", flush=True)
        return kept

    en = sample(en_prompt, a.k_en, "en", "en", native=False)
    nat = sample(nat_prompt, a.k_native, "native", lang, native=True)

    fallback: dict[str, dict] = {}
    need_fb = [i for i, _ in items if not nat[i] and en[i]]
    if need_fb and not a.no_fallback:
        src = {i: en[i][0]["text"] for i in need_fb}
        prompts = [f"Translate the following solution into {LANG_NAME[lang]}. Keep every number exactly as written "
                   f"and keep the final answer line.\n\n{src[i].strip()}" for i in need_fb]
        gens = be.generate(prompts, max_tokens=a.max_tokens, temperature=0.0, seeds=[0] * len(prompts))
        for i, g in zip(need_fb, gens):
            r = score_item(g["text"], g["token_ids"], lang=lang, gold=by_id[i]["answer"], max_tokens=a.max_tokens,
                           question=by_id[i]["question"])
            if (r["native_correct"] and g["finish_reason"] == "stop" and not r["loop"]
                    and sorted(_nums(g["text"])) == sorted(_nums(src[i]))):
                fallback[i] = {"text": g["text"], "ids": [x for x in g["token_ids"] if x not in eos]}
        print(f"fallback: {len(fallback)} of {len(need_fb)} translations passed the checks", flush=True)

    out = out_dir(a.model, lang)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "solutions.jsonl", "w", encoding="utf-8") as f:
        for i, split in items:
            f.write(json.dumps({"id": i, "split": split, "question": by_id[i]["question"], "question_en": en_q[i],
                                "answer": by_id[i]["answer"], "en": en[i], "native": nat[i],
                                "native_fallback": fallback.get(i)}, ensure_ascii=False) + "\n")
    cov = {}
    for split in ("train", "check"):
        ids = [i for i, s in items if s == split]
        cov[split] = {"questions": len(ids),
                      "with own English solution": sum(bool(en[i]) for i in ids),
                      "with own native solution": sum(bool(nat[i]) for i in ids),
                      "native by fallback translation only": sum(i in fallback for i in ids),
                      "no native target at all": sum(not nat[i] and i not in fallback for i in ids)}
    meta = {"model": a.model, "lang": lang, "seed": a.seed, "decoding": dec, "max_tokens": a.max_tokens,
            "k_en": a.k_en, "k_native": a.k_native, "panel_from": a.panel_from, "coverage": cov}
    (out / "coverage.json").write_text(json.dumps(meta, indent=1))
    print(f"\n{a.model.split('/')[-1]} {lang}: wrote {out / 'solutions.jsonl'}")
    for split, c in cov.items():
        print(f"  {split}: " + "; ".join(f"{k} {v}" for k, v in c.items()))


if __name__ == "__main__":
    main()
