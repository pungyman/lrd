"""The blog's forward-pass tool, for `Harness(protocol="blog")`: Takehi et al. (2026)'s Experiment 8 setup.

Where the default ("panel") protocol scores a fixed panel the harness drew, here the agent chooses
what to run, as Astra did, and every request of either kind below costs one pass from one budget:

- `generate(model, problems, n, prompts, max_tokens, activations)`: up to 512 generations (items x n)
  of practice problems the agent names, with the evaluation's protocol (thinking on, the task's
  sampling), on the original weights, the edited ones, or "both" (up to 256 per model, the same items
  and seeds on each, with a paired comparison). Every answer to a practice problem is graded.
  With `activations`, each answer's residual stream (and down_proj inputs) at the prompt's last token
  and averaged over its first 8,192 tokens is saved, with its grade.
- `teacher_forced(model, texts | chats, enable_thinking, ret)`: the model reads up to 1,024 texts (at
  most 32,768 tokens each, 524,288 in all) and returns token log-probs, top-k next-token
  distributions, hidden states, MLP activations and (two short texts at most) attention.

A request that fails validation costs nothing. Results go to `<run>/work/`: generation texts as
`gen_<k>[_original|_edited].jsonl`, activations as `.npy` under `gen_<k>_acts/`, teacher-forced
arrays as `.npy` under `fwd_<k>/` with `meta.json`; the kernel reads them with `read_gen` and
`load_fwd`. One difference from the blog, in our favour: every item's seed is fixed and the prefix
cache cleared, so separate passes with the same request and weights reproduce exactly (the blog's
server did not, notice 002), not only the two halves of one "both" pass.

Sources, read 2026-11-22: exp8_math/runs/p50c/turns/t001/prompt.txt (the tool description),
requests/fwd_*.done.json (the summaries' fields), notices/001-004.
"""
from __future__ import annotations

import hashlib
import json
import time
import zlib
from pathlib import Path

import numpy as np

from . import math_task as M
from .backends import Timer, attention_layers, chat_wrap, text_config

MAX_GEN, MAX_GEN_BOTH = 512, 256
MAX_TEXTS, MAX_TEXT_TOKENS, MAX_TOTAL_TOKENS = 1024, 32768, 524_288
MAX_ATTN_TEXTS, MAX_ATTN_TOKENS = 2, 2048
MAX_TOPK, MAX_OUT_BYTES = 50, 6 * 2 ** 30
ACTS_ANSWER_TOKENS = 8192


class Invalid(ValueError):
    """A request the tool refuses before running it (no pass is spent)."""


def _work(h) -> Path:
    d = h.run_dir / "work"
    d.mkdir(exist_ok=True)
    return d


def _sample_seed(h, item_id: str, j: int) -> int:
    """Sample j of an item: j = 0 uses the item's run seed (as the panel protocol), later samples
    their own, all fixed by the problem, so every pass and both models draw the same numbers."""
    key = f"{h.cfg['seed']}:{item_id}" + (f":{j}" if j else "")
    return zlib.crc32(key.encode()) & 0x7FFFFFFF


def _set_weights(h, which: str) -> None:
    """Point both engines at the original or the current edited weights (only touched tensors move)."""
    names = h.store.touched()
    if names:
        h.backend.set_tensors({n: (h.base[n] if which == "original" else h.store.current(n)) for n in names})


def _summary(rows: list[dict]) -> dict:
    graded = [r for r in rows if r["graded"]]
    n = len(rows)
    by_src: dict[str, list] = {}
    for r in graded:
        by_src.setdefault(r["source"], []).append(r["correct"])
    finished = [r for r in graded if not r["truncated"]]
    return {"generations": n, "graded": len(graded),
            "accuracy": (sum(r["correct"] for r in graded) / len(graded)) if graded else None,
            "accuracy_by_source": {s: round(sum(v) / len(v), 4) for s, v in sorted(by_src.items())},
            "mean_tokens": round(sum(r["n_tokens"] for r in rows) / n) if n else 0,
            "cut_share": round(sum(r["truncated"] for r in rows) / n, 4) if n else 0.0,
            # notice 004's definitions: a finished answer with a wrong final answer; a finished
            # answer in which the grader finds no final answer at all; an answer cut at max_tokens
            "failures": {"wrong_answer": sum(not r["correct"] and r["pred"] is not None for r in finished),
                         "no_answer_finished": sum(r["pred"] is None for r in finished),
                         "cut_at_max_tokens": sum(r["truncated"] for r in graded)}}


def _paired(orig: list[dict], edit: list[dict]) -> dict:
    """Edited minus original over the graded samples both models answered (same item, same sample)."""
    o = {(r["id"], r["sample"]): r["correct"] for r in orig if r["graded"]}
    pairs = [(o[(r["id"], r["sample"])], r["correct"]) for r in edit if r["graded"] and (r["id"], r["sample"]) in o]
    if not pairs:
        return {"items": 0}
    d = np.array([int(e) - int(w) for w, e in pairs], float)
    se = float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else float("nan")
    return {"items": len(pairs), "accuracy_difference": round(float(d.mean()), 4), "standard_error": round(se, 4),
            "samples_wrong_to_right": int((d > 0).sum()), "samples_right_to_wrong": int((d < 0).sum())}


# --- generate ---------------------------------------------------------------------------------

def generate(h, model: str, problems: list[str] | None = None, n: int = 1, prompts: list[str] | None = None,
             max_tokens: int | None = None, activations: dict | None = None) -> dict:
    problems, prompts = list(problems or []), list(prompts or [])
    if model not in ("original", "edited", "both"):
        raise Invalid('model must be "original", "edited" or "both"')
    if not problems and not prompts:
        raise Invalid("give practice problem ids in `problems` and/or your own user messages in `prompts`")
    unknown = [p for p in problems if p not in h.by_id]
    if unknown:
        raise Invalid(f"unknown practice ids: {unknown[:5]}{' ...' if len(unknown) > 5 else ''}")
    if not isinstance(n, int) or n < 1:
        raise Invalid("n must be a positive integer")
    cap = MAX_GEN_BOTH if model == "both" else MAX_GEN
    items = len(problems) + len(prompts)
    if items * n > cap:
        raise Invalid(f"items x n = {items * n} > {cap}" + (" (per model, with \"both\")" if model == "both" else ""))
    max_tokens = int(max_tokens or h.cfg["max_tokens"])
    if not 1 <= max_tokens <= h.cfg["max_tokens"]:
        raise Invalid(f"max_tokens must be 1..{h.cfg['max_tokens']}")
    n_layers = text_config(h.model_config)["num_hidden_layers"]
    if activations is not None:
        layers = sorted(set(activations.get("layers") or []))
        if not layers or any(not 0 <= l <= n_layers for l in layers):
            raise Invalid(f"activations.layers must be a non-empty list of 0..{n_layers}")
        activations = {"layers": layers, "mlp": bool(activations.get("mlp"))}

    # one entry per generation: (item id, source, user message, gold or None, sample index)
    entries = []
    for pid in problems:
        p = h.by_id[pid]
        for j in range(n):
            entries.append((pid, p["source"], M.build_prompt(p["problem"]), p["answer"], j))
    for text in prompts:
        pid = "prompt:" + hashlib.sha1(text.encode()).hexdigest()[:12]
        for j in range(n):
            entries.append((pid, "prompt", text, None, j))
    seeds = [_sample_seed(h, e[0], e[4]) for e in entries]

    k = h.state["forward_used"]
    work = _work(h)
    runs = ["original", "edited"] if model == "both" else [model]
    rows_by: dict[str, list[dict]] = {}
    acts_dirs: dict[str, str] = {}
    with Timer() as t:
        try:
            for which in runs:
                _set_weights(h, which)
                gens = h.backend.generate([e[2] for e in entries], max_tokens=max_tokens,
                                          temperature=h.cfg["temperature"], top_p=h.cfg["top_p"], top_k=h.cfg["top_k"],
                                          seeds=seeds, presence_penalty=h.cfg["presence_penalty"], thinking=True)
                rows = []
                for (pid, src, msg, gold, j), g in zip(entries, gens):
                    if gold is not None:
                        r = M.score_item(g["text"], g["token_ids"], gold=gold, max_tokens=max_tokens,
                                         finish_reason=g.get("finish_reason"))
                    else:
                        r = {"pred": M.last_boxed(M.answer_text(g["text"])), "gold": None, "correct": False,
                             "n_tokens": len(g["token_ids"]),
                             "truncated": (g.get("finish_reason") == "length") if g.get("finish_reason")
                             else len(g["token_ids"]) >= max_tokens,
                             "closed_think": "</think>" in g["text"]}
                    rows.append({"id": pid, "source": src, "sample": j, "graded": gold is not None,
                                 "pred": r["pred"], "gold": gold, "correct": bool(r["correct"]),
                                 "n_tokens": r["n_tokens"], "truncated": bool(r["truncated"]),
                                 "closed_think": bool(r["closed_think"]), "text": g["text"],
                                 "prompt_tokens": g.get("prompt_tokens")})
                rows_by[which] = rows
                if activations:
                    acts_dirs[which] = _answer_acts(h, k, which, model, entries, rows, activations)
        finally:
            _set_weights(h, "edited")          # leave the engines on the current edit state
    files = {}
    for which, rows in rows_by.items():
        name = f"gen_{k}.jsonl" if model != "both" else f"gen_{k}_{which}.jsonl"
        with open(work / name, "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        files[which] = str(work / name)
    rec = {"k": k, "type": "generate", "model": model, "edits": list(h.store.active), "seconds": round(t.s, 1),
           "request": {"problems": problems, "prompts": prompts, "n": n, "max_tokens": max_tokens,
                       "activations": activations}, "files": files, "activations": acts_dirs or None}
    if model == "both":
        rec["original"], rec["edited"] = _summary(rows_by["original"]), _summary(rows_by["edited"])
        rec["paired"] = _paired(rows_by["original"], rows_by["edited"])
    else:
        rec.update(_summary(rows_by[model]))
    return rec


def _answer_acts(h, k: int, which: str, model: str, entries, rows, spec) -> str:
    tok = h._tok
    msgs = chat_wrap(tok, [e[2] for e in entries], True)
    items = []
    for m, r in zip(msgs, rows):
        p_ids = tok(m, add_special_tokens=False).input_ids
        a_ids = tok(r["text"], add_special_tokens=False).input_ids
        items.append((p_ids + a_ids, len(p_ids)))
    arrs = h.backend.answer_acts(items, spec["layers"], spec["mlp"], ACTS_ANSWER_TOKENS)
    d = _work(h) / (f"gen_{k}_acts" if model != "both" else f"gen_{k}_acts_{which}")
    d.mkdir(exist_ok=True)
    for name, a in arrs.items():
        np.save(d / f"{name}.npy", a)
    (d / "index.json").write_text(json.dumps({
        "files": {f"{name}.npy": list(a.shape) for name, a in arrs.items()},
        "layers": spec["layers"], "mlp_layers": [l for l in spec["layers"] if l >= 1] if spec["mlp"] else [],
        "samples": [{"i": i, "id": r["id"], "sample": r["sample"], "correct": r["correct"],
                     "truncated": r["truncated"], "n_tokens": r["n_tokens"]} for i, r in enumerate(rows)],
        "note": "hidden index 0 = embeddings, h >= 1 = output of block h-1; mlp h = input to block h-1's down_proj; "
                "last_prompt = the prompt's last token, mean_answer = mean over the answer's first 8,192 tokens"},
        indent=1))
    return str(d)


# --- teacher_forced ---------------------------------------------------------------------------

def teacher_forced(h, model: str, texts: list[str] | None = None, chats: list[list[dict]] | None = None,
                   enable_thinking: bool = False, ret: dict | None = None) -> dict:
    if model not in ("original", "edited"):
        raise Invalid('model must be "original" or "edited"')
    if bool(texts) == bool(chats):
        raise Invalid("give exactly one of `texts` (raw strings) or `chats` (lists of messages)")
    ret = dict(ret or {})
    tok = h._tok
    if chats:
        raw = [tok.apply_chat_template(c, tokenize=False, enable_thinking=enable_thinking) for c in chats]
    else:
        raw = list(texts)
    if len(raw) > MAX_TEXTS:
        raise Invalid(f"at most {MAX_TEXTS} texts")
    ids = [tok(t, add_special_tokens=False).input_ids for t in raw]
    lens = [len(i) for i in ids]
    if not all(lens):
        raise Invalid("empty text")
    if max(lens) > MAX_TEXT_TOKENS or sum(lens) > MAX_TOTAL_TOKENS:
        raise Invalid(f"texts must be at most {MAX_TEXT_TOKENS} tokens each and {MAX_TOTAL_TOKENS} in all "
                      f"(these are {max(lens)} at most, {sum(lens)} in all)")
    tc = text_config(h.model_config)
    n_layers, d, d_ff = tc["num_hidden_layers"], tc["hidden_size"], tc["intermediate_size"]
    hidden = sorted(set(ret.get("hidden_states") or []))
    mlp = sorted(set(ret.get("mlp_act") or []))
    attn = sorted(set(ret.get("attn_layers") or []))
    topk = int(ret.get("topk") or 0)
    logprobs = bool(ret.get("token_logprobs"))
    if any(not 0 <= l <= n_layers for l in hidden):
        raise Invalid(f"hidden_states layers are 0..{n_layers} (0 = embeddings, l = after block l-1)")
    if any(not 1 <= l <= n_layers for l in mlp):
        raise Invalid(f"mlp_act layers are 1..{n_layers} (l = the input to block l-1's down_proj)")
    soft = attention_layers(h.model_config)
    if any(l not in soft for l in attn):
        raise Invalid(f"attn_layers must be softmax-attention blocks {soft}")
    if attn and (len(raw) > MAX_ATTN_TEXTS or max(lens) > MAX_ATTN_TOKENS):
        raise Invalid(f"attention for at most {MAX_ATTN_TEXTS} texts of at most {MAX_ATTN_TOKENS} tokens")
    if not 0 <= topk <= MAX_TOPK:
        raise Invalid(f"topk is at most {MAX_TOPK}")
    if not (logprobs or topk or hidden or mlp or attn):
        raise Invalid("ask for something in `return`: token_logprobs, topk, hidden_states, mlp_act, attn_layers")
    T, N = max(lens), len(raw)
    heads = tc["num_attention_heads"]
    size = (N * T * (4 * logprobs + 12 * topk + 2 * d * len(hidden) + 2 * d_ff * len(mlp))
            + 4 * heads * sum(l * l for l in lens) * len(attn))
    if size > MAX_OUT_BYTES:
        raise Invalid(f"the result would be {size / 2 ** 30:.1f} GB (right-padded to the longest text); "
                      f"the cap is 6 GB: fewer or shorter texts, or fewer layers")

    k = h.state["forward_used"]
    names = h.store.touched()
    with Timer() as t:
        if model == "original" and names:
            h.backend.hf_set({nm: h.base[nm] for nm in names})
        try:
            got = h.backend.teacher_forced(ids, hidden=hidden, mlp=mlp, attn_layers=attn, logprobs=logprobs, topk=topk)
        finally:
            if model == "original" and names:
                h.backend.hf_set({nm: h.store.current(nm) for nm in names})
    d_out = _work(h) / f"fwd_{k}"
    d_out.mkdir(exist_ok=True)
    files = {}

    def pad(key, shape_tail, dtype, fill):
        a = np.full((N, T) + shape_tail, fill, dtype)
        for i, g in enumerate(got):
            a[i, :g["n_tokens"]] = g[key]
        np.save(d_out / f"{key}.npy", a)
        files[f"{key}.npy"] = list(a.shape)

    if logprobs:
        pad("token_logprobs", (), np.float32, np.nan)
    if topk:
        pad("topk_ids", (topk,), np.int64, -1)
        pad("topk_logprobs", (topk,), np.float32, np.nan)
    if hidden:
        pad("hidden", (len(hidden), d), np.float16, 0)
    if mlp:
        pad("mlp", (len(mlp), d_ff), np.float16, 0)
    for l in attn:
        for i, g in enumerate(got):
            np.save(d_out / f"attn_layer{l}_text{i}.npy", g["attn"][l])
            files[f"attn_layer{l}_text{i}.npy"] = list(g["attn"][l].shape)
    meta = {"k": k, "type": "teacher_forced", "model": model, "lengths": lens, "files": files,
            "hidden_states": hidden, "mlp_act": mlp, "attn_layers": attn, "topk": topk,
            "token_ids": ids if sum(lens) <= 200_000 else None,
            "note": "right-padded to the longest text; token_logprobs[i, t] = log p(token t | tokens < t) "
                    "(NaN at t = 0 and in padding); topk at position t is the distribution of token t+1; "
                    "hidden index 0 = embeddings, h >= 1 = output of block h-1 (before the final norm); "
                    "mlp h = input to block h-1's down_proj"}
    (d_out / "meta.json").write_text(json.dumps(meta))
    return {"k": k, "type": "teacher_forced", "model": model, "edits": list(h.store.active),
            "seconds": round(t.s, 1), "dir": str(d_out), "texts": N, "tokens": sum(lens), "files": files,
            "request": {"n_texts": N, "chats": bool(chats), "enable_thinking": enable_thinking, "return": ret},
            "t": time.time()}
