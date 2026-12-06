"""Phase 3 of E11: score each run's declared edit once, on data the agent never saw, against the frozen model.

    # once per model and engine: the frozen reference every run is compared with
    python scripts/e11_score.py score --frozen Qwen/Qwen2.5-3B-Instruct
    # each finished run (one per GPU in parallel is fine: CUDA_VISIBLE_DEVICES=k ...)
    python scripts/e11_score.py score results/E11/Qwen2.5-3B-Instruct/3b-bn-R-s0
    # an arm: every run against the frozen model, paired, mean and spread over runs
    python scripts/e11_score.py report results/E11/Qwen2.5-3B-Instruct/3b-bn-R-s*

What is scored (E11 doc, *Data and splits* and *Phase 3*). Every math suite uses exactly the prompt
`forward` uses (8 MGSM exemplars in the question's language, chat template), the run's decoding
(temperature, top_p, top_k, token cap from its `config.json`) and is scored by the same
`e11.scoring.score_item`, so accuracy, native accuracy (Target N), fidelity, truncation and loops
are all reported whatever the run's target was.

| suite    | data                                                   | default size          | seeds |
|----------|--------------------------------------------------------|-----------------------|-------|
| heldout  | E11 held-out split (MathOctopus, disjoint from practice) | 250 x the run's panel languages | yes |
| mgsm     | MGSM test, all 11 languages (the test set)             | 250 x 11              | yes   |
| msvamp   | MSVAMP (unseen distribution), 10 languages             | 250 x 10, seeded subset | yes |
| gsm8k    | GSM8K test, English (regression)                       | 1319                  | yes   |
| mmlu     | Global-MMLU, en + the target language, log-likelihood  | 500 x 2, seeded subset | no   |
| ifeval   | IFEval, English, lm-eval's official checker            | 541, 1280-token cap   | yes   |

Sampled suites run once per eval seed (default 0, 1, 2). Each problem's sampling seed is
crc32(eval seed, problem id), the same for the frozen model and every run, so run-vs-frozen
differences are paired item by item with common random numbers, not two independent rolls.

The edit is applied by writing a real checkpoint (base + the declared deltas, cast to bf16 exactly
as the harness pushes them to the engine; untouched shards are symlinks) and loading that, so the
scored model is the declared one with no harness in the loop. The merged copy is deleted afterwards
unless `--keep-merged`.

**Once.** Results go to `<run>/eval/<suite>/<lang>_s<seed>.json.gz`, one shard per cell. An
existing shard is never recomputed: a rerun after a crash fills in only what is missing, and
nothing about a run is re-rolled. A run is scored only once it is finished (`final.json`, from
`declare_final` or `e11_close_run.py`), and scoring never selects anything: every run of an arm is
reported. Kernel-log audit (`scripts/e11_audit_run.py`) is separate and decides whether a run
counts; `report` prints each run's audit state next to it.

`report` pairs each run with the frozen reference of the same model, engine and decoding (it
refuses a mismatch), and prints per suite, language and metric: the frozen score, each run's score,
the mean and SD over runs of the change, and each run's gained/lost counts with an exact McNemar
p-value. It also prints, per run, the practice-panel change the agent saw, next to the held-out
change, which is the overfitting check.
"""
from __future__ import annotations

import argparse
import glob
import gzip
import json
import math
import os
import shutil
import socket
import sys
import time
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from e11 import practice as P  # noqa: E402
from e11.backends import Timer, chat_wrap, make_backend, resolve_model_dir  # noqa: E402
from e11.scoring import score_item, summarise  # noqa: E402

EVAL_DIR = ROOT / "data" / "e11" / "eval"
HF = "https://huggingface.co/datasets"
MGSM_LANGS = ("bn", "de", "en", "es", "fr", "ja", "ru", "sw", "te", "th", "zh")
MSVAMP_FILES = {"bn": "Bengali", "de": "German", "en": "English", "es": "Spanish", "fr": "French",
                "ja": "Japanese", "ru": "Russian", "sw": "Swahili", "th": "Thai", "zh": "Chinese"}
MMLU_LANGS = ("bn", "de", "en", "es", "fr", "ja", "ru", "sw", "te", "zh")    # Global-MMLU has no th
SUITES = ("heldout", "mgsm", "msvamp", "gsm8k", "mmlu", "ifeval")
IFEVAL_MAX_TOKENS = 1280


# --- data ---------------------------------------------------------------------------------------

def _fetch(url: str, path: Path) -> Path:
    """Download once with curl (Python TLS breaks behind the corporate proxy on the Mac)."""
    if not path.exists():
        import subprocess
        path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["curl", "-sSfL", "-o", str(path) + ".part", url], check=True)
        os.replace(str(path) + ".part", path)
    return path


def _subset(items: list[dict], n: int | None, seed: int = 0) -> list[dict]:
    if n is None or n >= len(items):
        return items
    pick = np.sort(np.random.default_rng(seed).choice(len(items), size=n, replace=False))
    return [items[i] for i in pick]


def load_suite(suite: str, lang: str, n: int | None) -> list[dict]:
    """Items as {id, question | prompt, answer, lang, ...}. Subsets are seeded and so identical
    for the frozen model and every run."""
    if suite == "heldout":
        items = [{"id": p["id"], "question": p["question"], "answer": p["answer"]}
                 for p in P.load("heldout", lang)]
    elif suite == "mgsm":
        from benchmarks import _load_hf_split
        items = [{"id": f"mgsm-{lang}-{i}", "question": r["question"], "answer": str(r["answer_number"])}
                 for i, r in enumerate(_load_hf_split("mgsm", lang, "test"))]
    elif suite == "msvamp":
        f = _fetch(f"{HF}/Mathoctopus/MSVAMP/resolve/main/test_{MSVAMP_FILES[lang]}.json",
                   EVAL_DIR / f"msvamp_test_{MSVAMP_FILES[lang]}.json")
        rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
        items = [{"id": f"msvamp-{lang}-{i}", "question": r["m_query"], "answer": str(r["response"])}
                 for i, r in enumerate(rows)]
        items = _subset(items, n if n is not None else 250)
    elif suite == "gsm8k":
        import pandas as pd
        f = _fetch(f"{HF}/openai/gsm8k/resolve/main/main/test-00000-of-00001.parquet",
                   EVAL_DIR / "gsm8k_test.parquet")
        df = pd.read_parquet(f)
        items = [{"id": f"gsm8k-{i}", "question": q, "answer": a.split("####")[-1].strip().replace(",", "")}
                 for i, (q, a) in enumerate(zip(df.question, df.answer))]
    elif suite == "mmlu":
        from benchmarks import _load_mmlu
        items = [{"id": it.meta["id"], "prompt": it.prompt, "answer": it.gold, "choices": list(it.choices)}
                 for it in _load_mmlu(lang, "test")]
        items = _subset(items, n if n is not None else 500)
    elif suite == "ifeval":
        f = _fetch(f"{HF}/google/IFEval/resolve/main/ifeval_input_data.jsonl", EVAL_DIR / "ifeval_input_data.jsonl")
        items = [dict(json.loads(l), id=f"ifeval-{json.loads(l)['key']}") for l in f.read_text().splitlines() if l.strip()]
    else:
        raise ValueError(suite)
    if suite not in ("msvamp", "mmlu"):
        items = _subset(items, n)
    for it in items:
        it["lang"] = lang
    return items


# MathOctopus has no Telugu; te's held-out split (Sarvam's GSM8K test, minus MGSM) exists only once
# `e11_prepare_practice.py --te` has run, and the frozen reference then fills in just the te shards.
HELDOUT_LANGS = sorted(l for l in set(P.LANG_CODES.values())
                       if l != "te" or (P.DATA_DIR / "heldout_te.jsonl").exists())
FROZEN_MMLU_LANGS = ["en", "bn", "sw", "te"]


def suite_langs(suite: str, panel_langs: list[str], target: str, heldout_langs: str,
                frozen: bool = False) -> list[str]:
    """Which languages a suite covers. The frozen reference covers every language a run might
    need (all held-out languages; MMLU in en and the low-resource ones), so it is scored once."""
    if suite == "heldout":
        return HELDOUT_LANGS if (frozen or heldout_langs == "all") else panel_langs
    if suite == "mgsm":
        return list(MGSM_LANGS)
    if suite == "msvamp":
        return list(MSVAMP_FILES)
    if suite == "mmlu":
        if frozen:
            return FROZEN_MMLU_LANGS
        return ["en"] + ([target] if target != "en" and target in MMLU_LANGS else [])
    return ["en"]                                     # gsm8k, ifeval


def item_seed(seed: int, item_id: str) -> int:
    return zlib.crc32(f"eval:{seed}:{item_id}".encode()) & 0x7FFFFFFF


# --- the declared model as a checkpoint ---------------------------------------------------------

def merge_checkpoint(model_dir: str, run_dir: Path, edit_ids: list[str], out: Path) -> dict:
    """Write base + the declared deltas as an HF checkpoint at `out`. Returns the edit description.

    Edited tensors are cast to bf16 from float32 (base + delta), as `set_tensors` does for the live
    engine, then read back and compared, so the scored weights are bit-identical to the ones the
    agent's last passes ran on."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    from e11.edits import BaseWeights, EditStore
    base = BaseWeights(model_dir)
    store = EditStore(base, run_dir)
    missing = [e for e in edit_ids if e not in store.edits]
    if missing:
        raise RuntimeError(f"declared edits {missing} not found in {run_dir}/edits")
    touched = store.touched(edit_ids)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    src = Path(model_dir)
    for f in src.iterdir():
        if f.suffix != ".safetensors":
            os.symlink(f.resolve(), out / f.name)
            continue
        with safe_open(str(f), "pt") as h:
            keys = set(h.keys())
        mine = keys & touched
        if not mine:
            os.symlink(f.resolve(), out / f.name)
            continue
        tensors = load_file(str(f))
        for name in mine:
            tensors[name] = torch.from_numpy(store.current(name, edit_ids)).to(torch.bfloat16)
        save_file(tensors, str(out / f.name), metadata={"format": "pt"})
    for name in touched:                           # read back
        want = torch.from_numpy(store.current(name, edit_ids)).to(torch.bfloat16)
        shard = next(p for p in out.glob("*.safetensors") if name in safe_open(str(p), "pt").keys())
        with safe_open(str(shard), "pt") as h:
            if not torch.equal(h.get_tensor(name), want):
                raise RuntimeError(f"merged checkpoint disagrees with the edit store on {name}")
    return store.describe(edit_ids) if edit_ids else {"edits": []}


# --- scoring ------------------------------------------------------------------------------------

def _write(path: Path, rows: list[dict], summary: dict, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        json.dump({"summary": summary, "meta": meta, "rows": rows}, f, ensure_ascii=False)
    os.replace(tmp, path)


def read_shard(path: Path) -> dict:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def score_generation(be, suite, lang, items, seed, dec) -> tuple[list[dict], dict]:
    if suite == "ifeval":
        prompts, cap = [it["prompt"] for it in items], IFEVAL_MAX_TOKENS
    else:
        ex = P.mgsm_exemplars(lang)
        prompts, cap = [P.build_prompt(it["question"], lang, ex) for it in items], dec["max_tokens"]
    gens = be.generate(prompts, max_tokens=cap, temperature=dec["temperature"], top_p=dec["top_p"],
                       top_k=dec["top_k"], seeds=[item_seed(seed, it["id"]) for it in items])
    rows = []
    if suite == "ifeval":
        from lm_eval.tasks.ifeval.utils import process_results
        for it, g in zip(items, gens):
            r = process_results(it, [g["text"]])
            rows.append({"id": it["id"], "lang": lang, "correct": bool(r["prompt_level_strict_acc"]),
                         "inst_strict": [bool(x) for x in r["inst_level_strict_acc"]],
                         "prompt_loose": bool(r["prompt_level_loose_acc"]),
                         "inst_loose": [bool(x) for x in r["inst_level_loose_acc"]],
                         "n_tokens": len(g["token_ids"]), "truncated": len(g["token_ids"]) >= cap,
                         "text": g["text"]})
        n = len(rows)
        inst = [x for r in rows for x in r["inst_strict"]]
        summ = {"n": n, "prompt_strict": sum(r["correct"] for r in rows) / n,
                "inst_strict": sum(inst) / len(inst),
                "prompt_loose": sum(r["prompt_loose"] for r in rows) / n,
                "truncated": sum(r["truncated"] for r in rows) / n}
        return rows, summ
    for it, g in zip(items, gens):
        r = score_item(g["text"], g["token_ids"], lang=lang, gold=it["answer"], max_tokens=cap,
                       question=it["question"])
        rows.append({"id": it["id"], "lang": lang, **r, "text": g["text"]})
    return rows, summarise(rows)


def score_mmlu(model_dir, lang, items) -> tuple[list[dict], dict]:
    """Log-likelihood of " A".." D" after the repo's MMLU context (`evaluate.score_continuations`,
    as in E5/E7), on a HF copy of the merged checkpoint. Deterministic: no seeds."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from evaluate import score_continuations
    from scoring import is_correct_mc
    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    global _HF_MMLU
    if _HF_MMLU is None or _HF_MMLU[0] != model_dir:
        _HF_MMLU = (model_dir, AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16).to(dev).eval(),
                    AutoTokenizer.from_pretrained(model_dir))
    _, model, tok = _HF_MMLU
    rows = []
    with torch.no_grad():
        for it in items:
            lp = score_continuations(model, tok, it["prompt"], [f" {c}" for c in it["choices"]], device=dev)
            pred = it["choices"][int(np.argmax(lp))]
            rows.append({"id": it["id"], "lang": lang, "pred": pred, "gold": it["answer"],
                         "correct": bool(is_correct_mc(pred, it["answer"])), "logprobs": [round(x, 4) for x in lp]})
    return rows, {"n": len(rows), "accuracy": sum(r["correct"] for r in rows) / len(rows)}


_HF_MMLU = None


def cmd_score(a) -> None:
    if a.frozen:
        model, tag = a.frozen, a.frozen.split("/")[-1]
        run_dir = ROOT / "results" / "E11" / tag / f"frozen-{a.engine}"
        run_dir.mkdir(parents=True, exist_ok=True)
        dec = {"temperature": a.temperature, "top_p": a.top_p, "top_k": a.top_k, "max_tokens": a.max_tokens}
        panel_langs, target, edit_ids, declared = [], "en", [], {"edits": [], "frozen": True}
    else:
        run_dir = Path(a.run).resolve()
        cfg = json.loads((run_dir / "config.json").read_text())
        state = json.loads((run_dir / "state.json").read_text())
        if not state.get("finished") or not (run_dir / "final.json").exists():
            sys.exit(f"{run_dir.name} is not finished (no declare_final). Score a run only once it has "
                     f"ended; close a stopped run with scripts/e11_close_run.py.")
        declared = json.loads((run_dir / "final.json").read_text())
        if cfg.get("task", "mgsm") == "math":
            sys.exit(f"{run_dir.name} is a math-task run: its test is the blog's protocol. Merge it with "
                     f"`e11_score.py merge {run_dir}` and score the merged checkpoint with scripts/e11_repro_eval.py.")
        model, edit_ids = cfg["model"], list(declared["edits"])
        dec = {k: cfg.get(k, d) for k, d in (("temperature", 0.0), ("top_p", 1.0), ("top_k", 0),
                                              ("max_tokens", 4096))}
        panel_langs, target = list(cfg["panel"]), list(cfg["panel"])[0]
        if cfg["engine"] != a.engine:
            print(f"note: run used engine {cfg['engine']}, scoring on {a.engine}", flush=True)
    suites = SUITES if a.suites == "all" else tuple(a.suites.split(","))
    seeds = [int(s) for s in a.seeds.split(",")]
    eval_dir = run_dir / "eval"
    meta = {"model": model, "engine": a.engine, "decoding": dec, "seeds": seeds, "n_cap": a.n,
            "declared": declared, "host": socket.gethostname()}
    meta_path = eval_dir / "meta.json"
    if meta_path.exists():
        old = json.loads(meta_path.read_text())
        same = {k: old.get(k) for k in ("model", "engine", "decoding", "n_cap")}
        if same != {k: meta[k] for k in same}:
            sys.exit(f"{eval_dir} was scored with different settings {same}; refusing to mix")
    eval_dir.mkdir(parents=True, exist_ok=True)

    cells = []
    for suite in suites:
        for lang in suite_langs(suite, panel_langs, target, a.heldout_langs, frozen=bool(a.frozen)):
            for s in ([None] if suite == "mmlu" else seeds):
                path = eval_dir / suite / (f"{lang}.json.gz" if s is None else f"{lang}_s{s}.json.gz")
                if not path.exists():
                    cells.append((suite, lang, s, path))
    if not cells:
        print(f"{run_dir.name}: every shard already scored; nothing to do (scoring happens once)")
        return
    print(f"{run_dir.name}: {len(cells)} shards to score, declared edits {edit_ids or 'none'}", flush=True)

    base_dir = resolve_model_dir(model)
    merged = None
    if edit_ids:
        merged = Path(a.merged_root).expanduser() / f"{model.split('/')[-1]}-{run_dir.name}"
        with Timer() as t:
            meta["edit_describe"] = merge_checkpoint(base_dir, run_dir, edit_ids, merged)
        print(f"merged checkpoint {merged} ({t.s:.0f} s), read back exact", flush=True)
    model_dir = str(merged or base_dir)
    meta.setdefault("started", time.time())
    meta_path.write_text(json.dumps(meta, indent=1, default=str))

    items = {(c[0], c[1]): load_suite(c[0], c[1], a.n) for c in cells}
    # MMLU (a HF model) first and freed, so the generation engine can then take most of the card.
    global _HF_MMLU
    for suite, lang, s, path in [c for c in cells if c[0] == "mmlu"]:
        with Timer() as t:
            rows, summ = score_mmlu(model_dir, lang, items[(suite, lang)])
        _write(path, rows, summ, {"suite": suite, "lang": lang, "seed": s, "seconds": round(t.s, 1)})
        print(f"mmlu     {lang} s-  n={summ['n']}  accuracy {summ['accuracy']:.3f}  {t.s / 60:.1f} min", flush=True)
    if _HF_MMLU is not None:
        _HF_MMLU = None
        import gc
        gc.collect()
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    be = None
    gen_cells = [c for c in cells if c[0] != "mmlu"]
    if gen_cells:
        kw = {}
        if a.engine == "vllm":
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(model_dir)
            longest = 0
            for (suite, lang), its in items.items():
                if suite == "mmlu":
                    continue
                ex = P.mgsm_exemplars(lang) if suite != "ifeval" else None
                ps = [it["prompt"] if suite == "ifeval" else P.build_prompt(it["question"], lang, ex) for it in its]
                longest = max(longest, max(len(tok(p).input_ids) for p in chat_wrap(tok, ps)))
            need = longest + max(dec["max_tokens"], IFEVAL_MAX_TOKENS) + 64
            kw = {"max_model_len": max(8192, -(-need // 1024) * 1024), "gpu_memory_utilization": a.gpu_mem,
                  "hf_activations": False}
            print(f"longest prompt {longest} tokens; max_model_len {kw['max_model_len']}", flush=True)
        elif a.batch:
            kw = {"batch": a.batch}
        be = make_backend(a.engine, model_dir, **kw)
    for suite, lang, s, path in gen_cells:
        its = items[(suite, lang)]
        with Timer() as t:
            rows, summ = score_generation(be, suite, lang, its, s, dec)
        _write(path, rows, summ, {"suite": suite, "lang": lang, "seed": s, "seconds": round(t.s, 1)})
        head = {k: round(v, 3) for k, v in summ.items() if isinstance(v, float)}
        print(f"{suite:8s} {lang} s{s if s is not None else '-'}  n={summ['n']}  {head}  {t.s / 60:.1f} min", flush=True)
    meta["finished"] = time.time()
    meta_path.write_text(json.dumps(meta, indent=1, default=str))
    if merged and not a.keep_merged:
        shutil.rmtree(merged)


# --- report -------------------------------------------------------------------------------------

def mcnemar_p(b: int, c: int) -> float:
    """Exact two-sided McNemar (binomial on the discordant pairs)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def load_eval(run_dir: Path) -> tuple[dict, dict]:
    """{(suite, lang): {(id, seed): row}} and the eval meta."""
    out: dict = {}
    for p in sorted((run_dir / "eval").glob("*/*.json.gz")):
        d = read_shard(p)
        m = d["meta"]
        for r in d["rows"]:
            out.setdefault((m["suite"], m["lang"]), {})[(r["id"], m["seed"])] = r
    return out, json.loads((run_dir / "eval" / "meta.json").read_text())


METRICS = {"heldout": ("correct", "native_correct"), "mgsm": ("correct", "native_correct"),
           "msvamp": ("correct", "native_correct"), "gsm8k": ("correct",), "mmlu": ("correct",),
           "ifeval": ("correct",)}
NAMES = {"correct": "accuracy", "native_correct": "native"}


def panel_change(run_dir: Path) -> str:
    """What the agent saw: target-language panel accuracy, unedited vs the declared state."""
    final = json.loads((run_dir / "final.json").read_text())
    cfg = json.loads((run_dir / "config.json").read_text())
    tgt = list(cfg["panel"])[0]
    res = [json.loads(p.read_text()) for p in sorted((run_dir / "results").glob("*.json"))]
    base = next((r for r in res if r["lang"] == tgt and not r["edits"]), None)
    last = next((r for r in reversed(res) if r["lang"] == tgt and r["edits"] == final["edits"]), None)
    if base is None or last is None:
        return f"{tgt} panel: no pass with the declared state" if base else f"{tgt} panel: no unedited pass"
    f = lambda r, k: sum(x.get(k, False) for x in r["rows"]) / len(r["rows"])  # noqa: E731
    return (f"{tgt} panel (what the agent saw): accuracy {f(base, 'correct'):.3f} -> {f(last, 'correct'):.3f}, "
            f"native {f(base, 'native_correct'):.3f} -> {f(last, 'native_correct'):.3f}")


def cmd_report(a) -> None:
    runs = [Path(p) for g in a.runs for p in sorted(glob.glob(g)) if (Path(p) / "eval" / "meta.json").exists()]
    if not runs:
        sys.exit("no scored runs matched")
    evals = {r.name: load_eval(r) for r in runs}
    m0 = next(iter(evals.values()))[1]
    frozen_dir = ROOT / "results" / "E11" / m0["model"].split("/")[-1] / f"frozen-{m0['engine']}"
    if not (frozen_dir / "eval" / "meta.json").exists():
        sys.exit(f"no frozen reference at {frozen_dir}: run `score --frozen {m0['model']} --engine {m0['engine']}`")
    fz, fmeta = load_eval(frozen_dir)
    for name, (_, m) in evals.items():
        for k in ("model", "engine", "decoding"):
            if m[k] != fmeta[k]:
                sys.exit(f"{name}: {k} {m[k]} differs from the frozen reference's {fmeta[k]}; not comparable")
    lines = ["| suite | lang | metric | frozen | " + " | ".join(evals) + " | mean change | SD | gained/lost (p) |",
             "|" + "---|" * (7 + len(evals))]
    csv = []
    for (suite, lang) in sorted({k for e, _ in evals.values() for k in e}, key=lambda k: (SUITES.index(k[0]), k[1])):
        if (suite, lang) not in fz:
            continue
        for metric in METRICS[suite]:
            vals, deltas, tests = [], [], []
            keys_f = fz[(suite, lang)]
            fval = None
            for name, (e, _) in evals.items():
                rows = e.get((suite, lang), {})
                common = [k for k in rows if k in keys_f]
                if not common:
                    vals.append("-")
                    continue
                run_acc = sum(rows[k].get(metric, False) for k in common) / len(common)
                f_acc = sum(keys_f[k].get(metric, False) for k in common) / len(common)
                fval = f_acc if fval is None else fval
                b = sum(rows[k].get(metric, False) and not keys_f[k].get(metric, False) for k in common)
                c = sum(keys_f[k].get(metric, False) and not rows[k].get(metric, False) for k in common)
                vals.append(f"{run_acc:.3f}")
                deltas.append(run_acc - f_acc)
                tests.append(f"{b}/{c} ({mcnemar_p(b, c):.2g})")
                csv.append({"suite": suite, "lang": lang, "metric": NAMES.get(metric, metric), "run": name,
                            "n_pairs": len(common), "frozen": f_acc, "run_score": run_acc, "change": run_acc - f_acc,
                            "gained": b, "lost": c, "mcnemar_p": mcnemar_p(b, c)})
            if not deltas:
                continue
            mean = float(np.mean(deltas))
            sd = float(np.std(deltas, ddof=1)) if len(deltas) > 1 else float("nan")
            label = "prompt_strict" if suite == "ifeval" else NAMES.get(metric, metric)
            lines.append(f"| {suite} | {lang} | {label} | {fval:.3f} | " + " | ".join(vals)
                         + f" | {mean:+.3f} | {sd:.3f} | " + "; ".join(tests) + " |")
    print("\n".join(lines))
    print("\nPaired on (problem, eval seed) against the frozen model; McNemar exact. "
          "Change = run minus frozen on the same items.\n")
    for r in runs:
        d = json.loads((r / "final.json").read_text())
        au = json.loads((r / "audit.json").read_text()) if (r / "audit.json").exists() else None
        audit = ("NOT AUDITED" if au is None else
                 f"audit: {au['decision']['decision']} by {au['decision']['by']}" if au.get("decision") else
                 f"audit: {au['auto_verdict']}, no reviewer decision yet")
        print(f"{r.name}: declared {d['edits'] or 'no edits'}"
              + (" [closed by harness]" if d.get("declared_by") == "harness" else "") + f"; {panel_change(r)}; {audit}")
    if a.out:
        import pandas as pd
        pd.DataFrame(csv).to_csv(a.out, index=False)
        print(f"\nper-run rows: {a.out}")


def cmd_merge(a) -> None:
    """Write a finished run's declared edit state as an HF checkpoint and keep it, for scoring
    outside this script (the math task's test is `scripts/e11_repro_eval.py --model <merged dir>`)."""
    run_dir = Path(a.run).resolve()
    cfg = json.loads((run_dir / "config.json").read_text())
    if not (run_dir / "final.json").exists():
        sys.exit(f"{run_dir.name} is not finished (no declare_final)")
    edit_ids = list(json.loads((run_dir / "final.json").read_text())["edits"])
    if not edit_ids:
        print(f"{run_dir.name} declared the unedited model: score {cfg['model']} itself")
        return
    out = Path(a.merged_root).expanduser() / f"{cfg['model'].split('/')[-1]}-{run_dir.name}"
    d = merge_checkpoint(resolve_model_dir(cfg["model"]), run_dir, edit_ids, out)
    (run_dir / "merged.json").write_text(json.dumps({"path": str(out), "edits": edit_ids, "describe": d,
                                                     "t": time.time()}, indent=1))
    print(f"merged {edit_ids} into {out} (read back exact)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score", help="score one finished run (or the frozen model) once")
    s.add_argument("run", nargs="?", help="run directory")
    s.add_argument("--frozen", metavar="MODEL", help="score the unedited model instead of a run")
    s.add_argument("--engine", choices=["vllm", "mlx"], default="vllm")
    s.add_argument("--suites", default="all", help=f"comma list of {SUITES} or 'all'")
    s.add_argument("--seeds", default="0,1,2", help="eval seeds for the sampled suites")
    s.add_argument("--heldout-langs", choices=["panel", "all"], default="panel",
                   help="held-out languages for a run (the frozen reference always does all)")
    s.add_argument("--n", type=int, default=None, help="cap per (suite, language): for smoke tests only")
    s.add_argument("--temperature", type=float, default=0.7, help="with --frozen (runs use their config)")
    s.add_argument("--top-p", type=float, default=0.8)
    s.add_argument("--top-k", type=int, default=20)
    s.add_argument("--max-tokens", type=int, default=4096)
    s.add_argument("--gpu-mem", type=float, default=0.85, help="vLLM share of the card (MMLU runs first, before it)")
    s.add_argument("--batch", type=int, default=None, help="MLX batch size")
    s.add_argument("--merged-root", default=os.environ.get("E11_MERGED_ROOT", "~/.cache/e11_merged"))
    s.add_argument("--keep-merged", action="store_true")
    m = sub.add_parser("merge", help="write a finished run's declared edits as an HF checkpoint (kept)")
    m.add_argument("run", help="run directory")
    m.add_argument("--merged-root", default=os.environ.get("E11_MERGED_ROOT", "~/.cache/e11_merged"))
    r = sub.add_parser("report", help="an arm's runs against the frozen model")
    r.add_argument("runs", nargs="+", help="run directories or globs")
    r.add_argument("--out", help="also write per-run rows as CSV")
    a = ap.parse_args()
    if a.cmd == "score":
        if bool(a.run) == bool(a.frozen):
            ap.error("give a run directory or --frozen MODEL, not both")
        cmd_score(a)
    elif a.cmd == "merge":
        cmd_merge(a)
    else:
        cmd_report(a)


if __name__ == "__main__":
    main()
