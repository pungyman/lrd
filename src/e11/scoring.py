"""Per-item read-out for one completion: correctness, truncation, loop, output language.

Correctness reuses the MGSM native-route extractor (`scoring.extract_mgsm_answer`), so practice
numbers are scored the same way as the test read-out. The loop flag is an n-gram repetition test
on generated token ids: some 8-gram occurring at least 4 times. On the Mac pilot (3B, Telugu MGSM,
4096 cap) every truncated answer met it, so it separates loops from long-but-progressing answers
well enough to count them; a sample is still checked by hand in Phase 0.
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scoring import detlang, extract_mgsm_answer, is_correct  # noqa: E402

LOOP_N, LOOP_REPEATS = 8, 4


def loop_flag(token_ids: list[int], n: int = LOOP_N, repeats: int = LOOP_REPEATS) -> bool:
    if len(token_ids) < n * repeats:
        return False
    c = Counter(tuple(token_ids[i:i + n]) for i in range(len(token_ids) - n + 1))
    return c.most_common(1)[0][1] >= repeats


def score_item(text: str, token_ids: list[int], *, lang: str, gold: str, max_tokens: int) -> dict:
    pred = extract_mgsm_answer(text, lang)
    truncated = len(token_ids) >= max_tokens
    return {
        "pred": pred,
        "gold": gold,
        "correct": bool(is_correct(pred, gold)),
        "n_tokens": len(token_ids),
        "truncated": truncated,
        "loop": loop_flag(token_ids),
        "out_lang": detlang(text),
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
        "truncated": sum(r["truncated"] for r in rows) / n,
        "loop": sum(r["loop"] for r in rows) / n,
        "loop_share_of_failures": (sum(r["loop"] for r in wrong) / len(wrong)) if wrong else 0.0,
        "fidelity": (sum(r["out_lang"] == lang for r in known) / len(known)) if known else None,
        "mean_tokens": sum(r["n_tokens"] for r in rows) / n,
    }
