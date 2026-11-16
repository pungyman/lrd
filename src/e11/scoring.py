"""Per-item read-out for one completion: correctness, truncation, loop, output language.

Correctness reuses the MGSM native-route extractor (`scoring.extract_mgsm_answer`), so practice
numbers are scored the same way as the test read-out.

The loop flag asks whether the model is *stuck at the end*: the last quarter of the generated
tokens is mostly one 16-token block repeated (16-grams that occur 3+ times cover more than half of
the tail). Counting repeated n-grams anywhere in the output does not work. The first rule tried
(some 8-gram occurring 4+ times) flagged 53 of 64 Bengali completions in the first pilot pass,
19 of them correct and none truncated: a Bengali word spans several tokens, and a step-by-step
answer repeats phrases like "... = 1050 tickets" on every line. The tail rule flagged none of those
64, which is right, and still fires on a runaway repetition, which fills the tail by construction.
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scoring import detlang, extract_mgsm_answer, is_correct  # noqa: E402

LOOP_N, LOOP_REPEATS, TAIL_FRAC, TAIL_COVER = 16, 3, 0.25, 0.5


def loop_flag(token_ids: list[int], n: int = LOOP_N, repeats: int = LOOP_REPEATS,
              tail_frac: float = TAIL_FRAC, cover: float = TAIL_COVER) -> bool:
    tail = token_ids[int(len(token_ids) * (1 - tail_frac)):]
    if len(tail) < n * (repeats + 1):
        return False
    grams = [tuple(tail[i:i + n]) for i in range(len(tail) - n + 1)]
    c = Counter(grams)
    return sum(v for v in c.values() if v >= repeats) / len(grams) > cover


def score_item(text: str, token_ids: list[int], *, lang: str, gold: str, max_tokens: int) -> dict:
    pred = extract_mgsm_answer(text, lang)
    truncated = len(token_ids) >= max_tokens
    correct = bool(is_correct(pred, gold))
    out_lang = detlang(text)
    return {
        "pred": pred,
        "gold": gold,
        "correct": correct,
        # Target N: correct AND written in the question's language. An undetectable language ('?')
        # does not count as native: the point of N is that the answer is verifiably in `lang`.
        "native_correct": correct and out_lang == lang,
        "n_tokens": len(token_ids),
        "truncated": truncated,
        "loop": loop_flag(token_ids),
        "out_lang": out_lang,
    }


def summarise(rows: list[dict]) -> dict:
    n = len(rows)
    if not n:
        return {"n": 0}
    wrong = [r for r in rows if not r["correct"]]
    known = [r for r in rows if r["out_lang"] != "?"]
    lang = rows[0].get("lang")
    return {
        "n": n,
        "accuracy": sum(r["correct"] for r in rows) / n,
        "native_accuracy": sum(r.get("native_correct", False) for r in rows) / n,
        "truncated": sum(r["truncated"] for r in rows) / n,
        "loop": sum(r["loop"] for r in rows) / n,
        "loop_share_of_failures": (sum(r["loop"] for r in wrong) / len(wrong)) if wrong else 0.0,
        "fidelity": (sum(r["out_lang"] == lang for r in known) / len(known)) if known else None,
        "mean_tokens": sum(r["n_tokens"] for r in rows) / n,
    }
