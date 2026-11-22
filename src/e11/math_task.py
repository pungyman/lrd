"""E11's second task: English competition and grade-school math, as in the blog's Experiment 8.

Takehi, Teoh, Zhang & Khattab (2026) had Astra edit Qwen3.5-0.8B (thinking on) and scored it on
MATH-500 and GSM8K test. This module gives the harness the same task on practice problems: the
same zero-shot prompt, the same answer rule (the last \\boxed{} after the thinking, checked with
math-verify), and two practice pools that cannot overlap the test sets:

- `math`   the MATH *train* split (Hendrycks et al., `EleutherAI/hendrycks_math`, all seven
           subjects, 7,500 problems). MATH-500 is drawn from the MATH *test* split, so train is
           disjoint by construction; problems whose text also appears in MATH-500 are dropped anyway.
- `gsm8k`  GSM8K *train* (`openai/gsm8k` main), checked the same way against GSM8K test.

Each pool is split once (seed 0) into practice and a 250-problem held-out slice, files
`data/e11/math/{practice,heldout}_<pool>.jsonl` with the same fields as the MGSM task's (`id`,
`lang` = the pool name, `question`, `answer`), so `practice.load` reads them and the harness treats a
pool like a language: `forward("math")` runs the math panel.

The protocol constants are copied from the authors' evaluation code (`scripts/e11_repro_eval.py`
documents the source); the decoding preset is `harness.TASKS["math"]`.
"""
from __future__ import annotations

import json
import re
import subprocess
import threading
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "e11" / "math"
INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."
POOLS = ("math", "gsm8k")
_HF = "https://huggingface.co/datasets/"
MATH_SUBJECTS = ("algebra", "counting_and_probability", "geometry", "intermediate_algebra",
                 "number_theory", "prealgebra", "precalculus")
RAW = {**{f"math_{s}.parquet": f"{_HF}EleutherAI/hendrycks_math/resolve/main/{s}/train-00000-of-00001.parquet"
          for s in MATH_SUBJECTS},
       "gsm8k_train.parquet": f"{_HF}openai/gsm8k/resolve/main/main/train-00000-of-00001.parquet",
       # the test sets, read only to drop practice problems that also appear in them
       "math500.jsonl": f"{_HF}HuggingFaceH4/MATH-500/resolve/main/test.jsonl",
       "gsm8k_test.parquet": f"{_HF}openai/gsm8k/resolve/main/main/test-00000-of-00001.parquet"}


# --- prompt and scoring ---------------------------------------------------------------------------

def build_prompt(question: str) -> str:
    """The user message (before the chat template, which is applied with thinking on)."""
    return question + "\n" + INSTRUCTION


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


_MAX_PRED = 1000   # chars: a longer "answer" is a runaway, and parsing it can hang sympy


def is_correct(pred: str | None, gold: str) -> bool:
    """math-verify's verdict on `\\boxed{gold}` vs `\\boxed{pred}`.

    math-verify bounds its own time with SIGALRM, which only the main thread may set; the MCP
    server may call this from a worker thread, where the alarm would raise and every item would
    score wrong. Off the main thread it runs without the alarm, with over-long predictions refused."""
    if pred is None or len(pred) > _MAX_PRED:
        return False
    from math_verify import parse, verify
    main = threading.current_thread() is threading.main_thread()
    kw_p = {} if main else {"parsing_timeout": None}
    kw_v = {} if main else {"timeout_seconds": None}
    try:
        return bool(verify(parse("\\boxed{" + gold + "}", **kw_p), parse("\\boxed{" + pred + "}", **kw_p), **kw_v))
    except Exception:
        return False


def score_item(text: str, token_ids: list[int], *, max_tokens: int, gold: str, finish_reason: str | None = None) -> dict:
    """Same keys as `scoring.score_item`, so `summarise` and the tools work unchanged. `truncated`
    is the blog's "cut": generation stopped at the cap. There is no language target here:
    `native_correct` equals `correct`, and `out_lang` is '?' so no fidelity is reported."""
    from .scoring import loop_flag
    pred = last_boxed(answer_text(text))
    truncated = finish_reason == "length" if finish_reason else len(token_ids) >= max_tokens
    correct = is_correct(pred, gold)
    return {"pred": pred, "gold": gold, "correct": correct, "native_correct": correct,
            "n_tokens": len(token_ids), "truncated": truncated, "loop": loop_flag(token_ids),
            "out_lang": "?", "closed_think": "</think>" in text,
            "how": "boxed" if pred is not None else "none", "scorer": "math-verify"}


# --- practice pools -------------------------------------------------------------------------------

def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def download(raw_dir: Path = DATA_DIR / "raw") -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    for name, url in RAW.items():
        if not (raw_dir / name).exists():
            # curl, not Python: corporate TLS interception breaks Python's cert validation on the Mac.
            subprocess.run(["curl", "-sSfL", "-o", str(raw_dir / name), url], check=True)
    return raw_dir


def build_splits(n_heldout: int = 250, seed: int = 0, out_dir: Path = DATA_DIR) -> dict:
    """Write `{practice,heldout}_{math,gsm8k}.jsonl` and `splits.json`; returns the counts."""
    import pandas as pd
    raw = download(out_dir / "raw")
    test_math = {_norm(json.loads(l)["problem"]) for l in (raw / "math500.jsonl").read_text().splitlines() if l.strip()}
    test_gsm = {_norm(q) for q in pd.read_parquet(raw / "gsm8k_test.parquet")["question"]}
    pools: dict[str, list[dict]] = {"math": [], "gsm8k": []}
    dropped = {"math": {"no_boxed_answer": 0, "in_test": 0}, "gsm8k": {"in_test": 0}}
    for s in MATH_SUBJECTS:
        df = pd.read_parquet(raw / f"math_{s}.parquet")
        for i, r in enumerate(df.itertuples()):
            ans = last_boxed(r.solution)
            if not ans:
                dropped["math"]["no_boxed_answer"] += 1
                continue
            if _norm(r.problem) in test_math:
                dropped["math"]["in_test"] += 1
                continue
            pools["math"].append({"id": f"math-train-{s}-{i}", "lang": "math", "question": r.problem,
                                  "answer": ans, "level": r.level, "type": r.type})
    df = pd.read_parquet(raw / "gsm8k_train.parquet")
    for i, r in enumerate(df.itertuples()):
        if _norm(r.question) in test_gsm:
            dropped["gsm8k"]["in_test"] += 1
            continue
        pools["gsm8k"].append({"id": f"gsm8k-train-{i}", "lang": "gsm8k", "question": r.question,
                               "answer": r.answer.split("####")[-1].strip().replace(",", "")})
    counts = {}
    for pool, rows in pools.items():
        rng = np.random.default_rng(seed)
        held = set(rng.choice(len(rows), size=n_heldout, replace=False).tolist())
        split = {"practice": [r for i, r in enumerate(rows) if i not in held],
                 "heldout": [r for i, r in enumerate(rows) if i in held]}
        for name, rs in split.items():
            with open(out_dir / f"{name}_{pool}.jsonl", "w") as f:
                for r in rs:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
        counts[pool] = {k: len(v) for k, v in split.items()}
    (out_dir / "splits.json").write_text(json.dumps(
        {"sources": RAW, "seed": seed, "n_heldout": n_heldout, "counts": counts, "dropped": dropped}, indent=1))
    return counts


def load(split: str, pool: str, data_dir: Path = DATA_DIR) -> list[dict]:
    if split not in ("practice", "heldout"):
        raise ValueError("split is 'practice' or 'heldout'; the test sets are never loaded here")
    if pool not in POOLS:
        raise ValueError(f"math pools are {POOLS}, got {pool!r}")
    path = data_dir / f"{split}_{pool}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing. Run scripts/e11_prepare_math.py first.")
    # split on "\n" only: MATH problems contain characters (U+2028 and the like) that
    # str.splitlines also treats as line breaks, which would cut a JSON record in two
    return [json.loads(l) for l in path.read_text().split("\n") if l.strip()]


# --- the blog's own practice files (protocol "blog") --------------------------------------------
# Copied verbatim from the authors' release (github.com/RikiyaT/lm_understand-logs, exp8_math/practice,
# commit 4d09ba6): GSM8K train 7,469, MATH train 7,275 (both decontaminated by them against MATH-500,
# GSM8K test and four other evaluation sets with 13-word windows), AIME 1983-2023 714 (answers only).
# The blog protocol uses these instead of the pools above, so the agent sees exactly Astra's problems.
BLOG_DIR = DATA_DIR.parent / "math_blog"
BLOG_COMMIT = "4d09ba6d6a7e891dd8063974dfe81b3d78e3494f"
BLOG_FILES = {"gsm8k": "gsm8k_train.jsonl", "math": "math_train.jsonl", "aime": "aime.jsonl"}
BLOG_URL = "https://raw.githubusercontent.com/RikiyaT/lm_understand-logs/{commit}/exp8_math/practice/{name}"


def download_blog(out_dir: Path = BLOG_DIR) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in list(BLOG_FILES.values()) + ["stats.json"]:
        if not (out_dir / name).exists():
            subprocess.run(["curl", "-sSfL", "-o", str(out_dir / name),
                            BLOG_URL.format(commit=BLOG_COMMIT, name=name)], check=True)
    return out_dir


def load_blog(data_dir: Path = BLOG_DIR) -> dict[str, list[dict]]:
    """{source: [problem]} with the blog's fields plus `question` (= problem) and `lang` (= source),
    the field names the rest of the harness uses."""
    out = {}
    for src, name in BLOG_FILES.items():
        path = data_dir / name
        if not path.exists():
            raise FileNotFoundError(f"{path} missing. Run scripts/e11_prepare_math.py first.")
        rows = [json.loads(l) for l in path.read_text().split("\n") if l.strip()]
        out[src] = [dict(r, question=r["problem"], lang=src) for r in rows]
    return out
