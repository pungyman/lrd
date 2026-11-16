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

import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prompts import MGSM_ANSWER_PREFIX  # noqa: E402
from scoring import _ascii_digits, detlang, is_correct  # noqa: E402

# --- answer extraction (E11 only) -----------------------------------------------------------------
# The repo-wide `scoring.extract_mgsm_answer` takes the number after the question language's answer
# keyword, else the LAST number in the text. English completions (an English-switching edit, or an
# English prompt) seldom carry the Bengali keyword and often end by restating the question: "So, 10
# hours have passed once 30 cars have come down the road" scored 30. On seed 0 of the first arm that
# understated English-answer passes by 4-7 problems in 128 and native Bengali passes by 0-1, i.e. it
# biased the measurement against exactly the edits E11 is about. This extractor is used by E11
# only; the shared one is left alone so E5-E9 numbers do not move.
SCORER = "e11-v2"
_NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
_FMT = re.compile(r"\\\(|\\\)|\\\[|\\\]|\\text\{[^}]*\}|\\,|\*\*|\\(?=\$)")
_EN_CUE = re.compile(r"(?i)(?:\banswer\s*(?:is|:|=)|####)\s*[:\-]?\s*(?:approximately\s*)?\$?\s*(-?\d[\d,]*(?:\.\d+)?)")
_BOXED = re.compile(r"\\boxed\{\s*\$?\s*(-?\d[\d,]*(?:\.\d+)?)")
_SENT = re.compile(r"(?<=[.!?।])\s+|(?<=[。！？])")


_DEC_COMMA = re.compile(r"(?<=\d),(?=\d{1,2}(?!\d))")    # "30,00" / "2,5" are decimals; "1,050" is not


def _nums(s: str) -> list[str]:
    return [n.replace(",", "") for n in _NUM.findall(_DEC_COMMA.sub(".", s))]


# The keyword counts only as an answer marker: followed by ':' or the language's "is" (as in the MGSM
# exemplars' "The answer is N"). Bare "উত্তর" is also Bengali for "north" ("উত্তরের দিকে 150 মাইল").
_COPULA = {"bn": "হল|হলো|হচ্ছে", "zh": "是|为|為", "ja": "は", "th": "คือ", "sw": "ni", "de": "lautet|ist",
           "fr": "est", "es": "es", "ru": "—|–|-", "te": "", "en": "is"}


_RESULT = re.compile(r"=\s*\$?\s*(-?\d[\d,]*(?:\.\d+)?)(?![\d,.]*\s*[-+×x*/÷^])")


def _results(t: str) -> list[tuple[int, str]]:
    """(position, number) of every computed result in the text: right after an '=' and not itself
    the start of a further expression or a fraction ("= 10 x 0.5 = 5" yields 5; "= 1/4" nothing)."""
    t = _DEC_COMMA.sub(".", t)
    return [(m.start(), m.group(1).replace(",", "")) for m in _RESULT.finditer(t)]


def _result(s: str) -> str | None:
    """The last computed result in `s`, if any."""
    r = _results(s)
    return r[-1][1] if r else None


def _same(a: str, b: str) -> bool:
    try:
        return abs(float(a) - float(b)) < 1e-9
    except ValueError:
        return a == b


def extract_answer(text: str, lang: str, question: str | None = None) -> tuple[str, str]:
    """The model's final answer and how it was found. In order:

    1. `keyword`     the question language's MGSM answer keyword followed by ':' or that language's
                     "is" (not English, see 2): on the rest of that line, the result after its last
                     '=' if any, else its last number.
    2. `answer-cue`  an explicit English answer: "The answer is N", "Answer: N", "#### N",
                     "\\boxed{N}" (the number must follow the cue, so a "Step-by-Step Answer:"
                     header does not count). Covers English answers to any question.
    3. the final sentence that holds a number: `final-result`, its last computed result (after an
       "=", not a fraction or the start of a further expression); else its numbers not given in
       the question (the others are restated givens): `final-new` if there is one, `final-latest`
       (the one the text computed last, else the last) if there are several.
    4. `last`        the last number in the text (the old rule), when nothing above applies.
    Native digits are mapped to ASCII and LaTeX/markdown wrappers removed first."""
    t = _FMT.sub(" ", _ascii_digits(text))
    kw = MGSM_ANSWER_PREFIX.get(lang)
    if kw and lang != "en":
        cop = _COPULA.get(lang, "")
        marks = list(re.finditer(re.escape(kw) + r"\s*(?:[:：]" + (f"|{cop}" if cop else "") + ")", t))
        if marks:
            line = t[marks[-1].end():].split("\n", 1)[0]
            r = _result(line)
            ns = _nums(line)
            if r is not None or ns:
                return (r or ns[-1]), "keyword"
    cues = list(_EN_CUE.finditer(t)) + list(_BOXED.finditer(t))
    if cues:
        m = max(cues, key=lambda m: m.start())
        rest = t[m.start():].split("\n", 1)[0]          # "answer is 35 + 10 = 45" -> 45
        return (_result(rest) or m.group(1)).replace(",", ""), "answer-cue"
    lines = [l for l in t.split("\n") if _NUM.search(l)]
    if lines:
        sent = [x for x in _SENT.split(lines[-1]) if _NUM.search(x)][-1]
        r = _result(sent)
        if r is not None:                               # "... = 45" -> the computed result
            return r, "final-result"
        given = _nums(_ascii_digits(question)) if question else []
        new = [n for n in _nums(sent) if not any(_same(n, g) for g in given)]
        if len(new) == 1:                               # the one number the question did not give
            return new[0], "final-new"
        if new:                                         # several: the one the text computed last
            when = {}
            for pos, n in _results(t):
                for c in new:
                    if _same(n, c):
                        when[c] = pos
            return (max(when, key=when.get) if when else new[-1]), "final-latest"
    allnums = _nums(t)
    return (allnums[-1], "last") if allnums else ("", "none")

LOOP_N, LOOP_REPEATS, TAIL_FRAC, TAIL_COVER = 16, 3, 0.25, 0.5


def loop_flag(token_ids: list[int], n: int = LOOP_N, repeats: int = LOOP_REPEATS,
              tail_frac: float = TAIL_FRAC, cover: float = TAIL_COVER) -> bool:
    tail = token_ids[int(len(token_ids) * (1 - tail_frac)):]
    if len(tail) < n * (repeats + 1):
        return False
    grams = [tuple(tail[i:i + n]) for i in range(len(tail) - n + 1)]
    c = Counter(grams)
    return sum(v for v in c.values() if v >= repeats) / len(grams) > cover


def score_item(text: str, token_ids: list[int], *, lang: str, gold: str, max_tokens: int,
               question: str | None = None) -> dict:
    pred, how = extract_answer(text, lang, question)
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
        "how": how,
        "scorer": SCORER,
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
