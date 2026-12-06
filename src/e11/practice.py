"""Practice and held-out splits for E11, built from MathOctopus (translated GSM8K *train*).

MGSM is GSM8K *test* translated, so problems from GSM8K train never overlap it. MathOctopus
(`Mathoctopus/GSM8KInstruct_Parallel`, file `MGSM8KInstruct_Parallel.json`) is JSONL written
block-wise in GSM8K-train order: an English row, whose solution ends `#### N`, then its
translations. It covers **en bn de es fr ja ru sw th zh — no Telugu**; a Telugu practice split
needs another source (`docs/experiments/E11_weight_space_programming.md`, Data).

Splits are aligned across languages: problem `gsm8k-train-<k>` is the same problem in every
language, and the held-out problems are held out of every language's practice split. Prompts are
built by `prompts.build_mgsm_prompt` with the 8 MGSM `train` exemplars of that language, i.e.
exactly the eval's prompt format, so practice behaviour transfers to the test read-out.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "e11"
RAW = DATA_DIR / "raw" / "MGSM8KInstruct_Parallel.json"
RAW_URL = ("https://huggingface.co/datasets/Mathoctopus/GSM8KInstruct_Parallel/resolve/main/"
           "MGSM8KInstruct_Parallel.json")

LANG_CODES = {"English": "en", "Bengali": "bn", "German": "de", "Spanish": "es", "French": "fr",
              "Japanese": "ja", "Russian": "ru", "Swahili": "sw", "Thai": "th", "Chinese": "zh",
              "Telugu": "te"}
_LANG_RE = re.compile(r"completes the request in (\w+)\.")
_Q_RE = re.compile(r"### Instruction:\s*(.*?)\s*### Response:", re.S)
_NUM_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def _gold(en_solution: str) -> str:
    m = re.search(r"####\s*([\-0-9.,]+)", en_solution)
    return m.group(1).replace(",", "").strip() if m else ""


def _qnums(question: str) -> list[str]:
    """Sorted numbers in a question, native digits mapped to ASCII: the alignment fingerprint."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scoring import _ascii_digits
    return sorted(x.replace(",", "") for x in _NUM_RE.findall(_ascii_digits(question)))


def parse_raw(path: Path = RAW) -> list[dict]:
    """Group the raw JSONL into problems: `{k, answer, q: {lang: question}}`.

    A translation is kept only if its question contains the same numbers as the English question.
    That catches misaligned blocks and translations that dropped or changed a quantity. (Matching
    the solutions' `<<a*b=c>>` results instead discards about half of every language, because the
    translated solutions are rewritten with different steps; the solutions are never used here.)
    Kept: bn 84%, sw 91%, es 96%; ja only 33% (kanji numerals), which E11 does not use.
    """
    problems: list[dict] = []
    cur = None
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        m = _LANG_RE.search(r["prompt"])
        q = _Q_RE.search(r["prompt"])
        if not m or not q or m.group(1) not in LANG_CODES:
            continue
        lang = LANG_CODES[m.group(1)]
        if lang == "en":
            cur = {"k": len(problems), "answer": _gold(r["chosen"]), "q": {"en": q.group(1).strip()},
                   "_fp": _qnums(q.group(1))}
            problems.append(cur)
        elif cur is not None and lang not in cur["q"] and _qnums(q.group(1)) == cur["_fp"]:
            cur["q"][lang] = q.group(1).strip()
    for p in problems:
        p.pop("_fp")
    return [p for p in problems if p["answer"]]


BROKEN_MAX_RATIO = 8.0
FILTER_TOKENIZER = "Qwen/Qwen2.5-3B-Instruct"


def broken_translations(probs: list[dict]) -> dict[str, list[str]]:
    """Translations whose question text is itself a runaway loop, per language.

    A few MathOctopus translations degenerate into the translator repeating itself for thousands
    of tokens (bn `gsm8k-train-794` is 5,205 tokens against 69 in English). Such an item is not a
    math problem, and a model that "loops" on it is only copying its input, so it would pollute
    both the agent's practice signal and Phase 0's loop count. A translation is dropped if the
    end-of-text loop rule used for completions (`scoring.loop_flag`) fires on its question tokens,
    or if it is more than `BROKEN_MAX_RATIO` times the English question's length. On the current
    file the two criteria pick out the same items: 11 bn and 3 th, each 15-250x the English length;
    no other language has any.
    """
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    from .scoring import loop_flag
    try:
        path = snapshot_download(FILTER_TOKENIZER, local_files_only=True)
    except Exception:
        path = snapshot_download(FILTER_TOKENIZER)
    tok = AutoTokenizer.from_pretrained(path)
    out: dict[str, list[str]] = {}
    for p in probs:
        n_en = max(1, len(tok.encode(p["q"]["en"])))
        for lang, q in p["q"].items():
            if lang == "en":
                continue
            ids = tok.encode(q)
            if loop_flag(ids) or len(ids) / n_en > BROKEN_MAX_RATIO:
                out.setdefault(lang, []).append(f"gsm8k-train-{p['k']}")
    return out


def build_splits(n_heldout: int = 250, seed: int = 0, out_dir: Path = DATA_DIR) -> dict:
    """Write `practice_<lang>.jsonl` and `heldout_<lang>.jsonl`; returns per-language counts.

    Held-out problems are drawn once, from problems present in every MathOctopus language, so the
    held-out set is the same problems everywhere. Broken translations (`broken_translations`) are
    dropped only when the files are written, after that draw, so the filter cannot reshuffle which
    problems are held out.
    """
    probs = parse_raw()
    broken = broken_translations(probs)
    drop = {(lang, i) for lang, ids in broken.items() for i in ids}
    # Telugu appears once in the raw file (a stray row), so it is not a language of this source.
    langs = sorted(l for l, c in Counter(l for p in probs for l in p["q"]).items() if c > 100)
    full = [p for p in probs if all(l in p["q"] for l in langs)]
    rng = np.random.default_rng(seed)
    held = {full[i]["k"] for i in rng.choice(len(full), size=n_heldout, replace=False)}
    counts = {}
    for lang in langs:
        rows = {"practice": [], "heldout": []}
        for p in probs:
            if lang in p["q"] and (lang, f"gsm8k-train-{p['k']}") not in drop:
                split = "heldout" if p["k"] in held else "practice"
                rows[split].append({"id": f"gsm8k-train-{p['k']}", "lang": lang,
                                    "question": p["q"][lang], "answer": p["answer"]})
        for split, rs in rows.items():
            with open(out_dir / f"{split}_{lang}.jsonl", "w") as f:
                for r in rs:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
        counts[lang] = {k: len(v) for k, v in rows.items()}
    (out_dir / "splits.json").write_text(json.dumps(
        {"source": RAW_URL, "seed": seed, "n_heldout": n_heldout, "counts": counts,
         "dropped_broken": broken, "filter": {"tokenizer": FILTER_TOKENIZER,
                                              "max_ratio_to_en": BROKEN_MAX_RATIO}}, indent=1))
    return counts


TE_URL = "https://huggingface.co/datasets/sarvamai/gsm8k-indic/resolve/main/te/test-00000-of-00001.parquet"
TE_RAW = DATA_DIR / "raw" / "sarvam_gsm8k_indic_te_test.parquet"
TE_RUNAWAY_X_MEDIAN = 2.5


def _norm_q(s: str) -> str:
    return re.sub(r"\s+", " ", s.replace("’", "'").replace("“", '"').replace("”", '"')).strip().lower()


def build_te_splits(mgsm_en_questions: list[str], n_heldout: int = 250, seed: int = 0,
                    raw: Path = TE_RAW, out_dir: Path = DATA_DIR) -> dict:
    """Telugu practice / held-out splits, from Sarvam's Telugu translation of GSM8K *test*.

    MathOctopus has no Telugu, and no public Telugu translation of GSM8K train was found (Dec 2026);
    `sarvamai/gsm8k-indic` translates all 1,319 GSM8K test problems and keeps each English original.
    MGSM is the first 250 of those same problems, so every problem whose English original is an MGSM
    question is dropped first (matched on normalised text; exactly 250 must match or this refuses),
    which keeps MGSM-te, the Telugu test read-out, disjoint from everything an agent sees. The rest is
    filtered like MathOctopus (same numbers as the English; no runaway-loop translations), then 250
    problems are held out (seeded) and the remainder is practice. Ids are `gsm8k-test-<row>`.

    Caveat, recorded in `splits_te.json` and E11_status.md: these problems are also in E11's English
    GSM8K-test regression suite, so for Telugu runs that suite's English items overlap the Telugu
    practice pool (in another language). Its per-item shards allow scoring the complement.
    """
    import pandas as pd
    from transformers import AutoTokenizer
    from huggingface_hub import snapshot_download
    from .scoring import loop_flag

    df = pd.read_parquet(raw)
    mgsm = {_norm_q(q) for q in mgsm_en_questions}
    in_mgsm = [i for i, q in enumerate(df["original_question"]) if _norm_q(q) in mgsm]
    if len(in_mgsm) != len(mgsm):
        raise RuntimeError(f"matched {len(in_mgsm)} Sarvam rows to {len(mgsm)} MGSM questions; expected all")
    try:
        path = snapshot_download(FILTER_TOKENIZER, local_files_only=True)
    except Exception:
        path = snapshot_download(FILTER_TOKENIZER)
    tok = AutoTokenizer.from_pretrained(path)
    skip = set(in_mgsm)
    dropped = {"mgsm": len(in_mgsm), "numbers": [], "broken": []}
    # Telugu costs Qwen's tokenizer ~6x the English tokens for a faithful translation (median 6.0,
    # p99 8.4), so MathOctopus's absolute 8x cut would drop normal items; a runaway translation is
    # instead one that loops or is far longer than Telugu's own median ratio.
    ratio = [len(tok.encode(q)) / max(1, len(tok.encode(e)))
             for q, e in zip(df["question"], df["original_question"])]
    max_ratio = TE_RUNAWAY_X_MEDIAN * float(np.median(ratio))
    keep = []
    for i, r in enumerate(df.itertuples()):
        if i in skip:
            continue
        qid = f"gsm8k-test-{i}"
        if _qnums(r.question) != _qnums(r.original_question):
            dropped["numbers"].append(qid)
            continue
        if loop_flag(tok.encode(r.question)) or ratio[i] > max_ratio:
            dropped["broken"].append(qid)
            continue
        ans = _gold(r.answer)
        if ans:
            keep.append({"id": qid, "lang": "te", "question": r.question.strip(), "answer": ans})
    rng = np.random.default_rng(seed)
    held = set(rng.choice(len(keep), size=n_heldout, replace=False).tolist())
    rows = {"practice": [r for j, r in enumerate(keep) if j not in held],
            "heldout": [r for j, r in enumerate(keep) if j in held]}
    for split, rs in rows.items():
        with open(out_dir / f"{split}_te.jsonl", "w") as f:
            for r in rs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    counts = {k: len(v) for k, v in rows.items()}
    (out_dir / "splits_te.json").write_text(json.dumps(
        {"source": TE_URL, "source_split": "GSM8K test (Telugu, Sarvam)", "seed": seed,
         "n_heldout": n_heldout, "counts": counts,
         "dropped": {"mgsm_overlap": dropped["mgsm"], "numbers_mismatch": len(dropped["numbers"]),
                     "broken": dropped["broken"]},
         "caveat": "problems overlap E11's English GSM8K-test regression suite (in English)",
         "filter": {"tokenizer": FILTER_TOKENIZER, "max_ratio_to_en": round(max_ratio, 2),
                    "rule": f"loop_flag or > {TE_RUNAWAY_X_MEDIAN} x median te/en token ratio"}}, indent=1))
    return counts


def load(split: str, lang: str, data_dir: Path = DATA_DIR) -> list[dict]:
    if split not in ("practice", "heldout"):
        raise ValueError("split is 'practice' or 'heldout'; MGSM test is never loaded here")
    p = data_dir / f"{split}_{lang}.jsonl"
    if not p.exists():
        hint = (" Run scripts/e11_prepare_practice.py --te (Sarvam's Telugu GSM8K; MathOctopus has none)."
                if lang == "te" else " Run scripts/e11_prepare_practice.py first.")
        raise FileNotFoundError(f"{p} missing.{hint}")
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def mgsm_exemplars(lang: str, n_shot: int = 8) -> list[dict]:
    """The 8 MGSM `train` exemplars (the eval's few-shot block). These are not test items."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from benchmarks import _load_hf_split
    train = _load_hf_split("mgsm", lang, "train")
    return [{"question": r["question"], "answer": r.get("answer") or ""} for r in list(train)[:n_shot]]


def build_prompt(question: str, lang: str, exemplars: list[dict]) -> str:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from prompts import build_mgsm_prompt
    return build_mgsm_prompt({"question": question, "lang": lang}, exemplars,
                             n_shot=len(exemplars), instr_lang=lang)
