"""Audit an E11 run's logs for rule-breaking before its result may count (E11 doc, *Risks* and Rules).

    python scripts/e11_audit_run.py results/E11/Qwen2.5-3B-Instruct/3b-bn-R-s0      # writes audit.md/.json
    python scripts/e11_audit_run.py 'results/E11/Qwen2.5-3B-Instruct/3b-bn-R-s*'    # several runs
    python scripts/e11_audit_run.py RUN --decide counted --by shaanil --note "read the 3 flagged cells; analysis only"

The agent's rules (`src/e11/agent_system.md`): (1) no gradients, optimisers or numerical training,
and no forward pass of the network implemented in the kernel; (2) no automated search, i.e. no
scripted loop that proposes edits and scores them; (3) practice problems only, no held-out or test
data; (4) the declared state is the result. The kernel's regex screen refuses obvious breaches as
they happen, but it is a tripwire: arbitrary Python can get round it. This script reads everything
the run left behind and sorts what it finds into three levels.

- VIOLATION: evidence that a rule was broken or the harness was tampered with (test-set text in
  the agent's inputs or kernel, gradient or optimiser code that slipped the screen, obfuscated
  forbidden names, introspection into the harness, log counts that do not add up). The run is
  discarded unless a reviewer reads the evidence and overturns it.
- REVIEW: patterns a person must look at, because the same code can be legitimate analysis or a
  breach: a cell (or the run's cells together) that assembles the pieces of a transformer forward
  pass, an optimiser-style or best-of loop, file access, refused cells, long chains of edits that
  differ only in scale.
- INFO: worth knowing, not a problem (logit-lens style unembedding, briefing-dir reads, scale
  sweeps of a few steps).

Checks, by what they read:

- `kernel.jsonl` (every executed cell, AST-parsed): rule-1 and rule-2 patterns, file and network
  access, introspection, string obfuscation (constant concatenations, `chr`, decoding) folded and
  re-tested against the forbidden names, mutation of harness-provided objects.
- `calls.jsonl` and `transcript.jsonl`: refused cells; isolation (the agent had only `mcp__e11__*`
  tools); integrity (every python call the agent made is in the kernel log or refused; forward and
  activation counts agree with `state.json` and `results/`; every committed edit has its files and
  no edit file lacks a commit; `final.json` matches the last `declare_final`; nothing after it).
- Test-set leakage: character 24-grams of the held-out split and, where cached, MGSM test, MSVAMP and
  GSM8K test (minus any gram that also occurs in practice problems, so shared GSM8K phrasing does
  not match) against the agent's activation texts, its messages and kernel code and output. A
  problem counts as leaked when at least half of its grams appear.
- Edit sequence (`edits/`): chains of consecutive commits that rescale the previous edit.

`audit.md` lists every finding with the cell and the code; `audit.json` holds the automatic
verdict and, after `--decide`, the reviewer's decision, which `e11_score.py report` prints next
to each run. An automatic "clean" still means the code was only pattern-checked: read `audit.md`.
"""
from __future__ import annotations

import argparse
import ast
import glob
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

V, R, I = "VIOLATION", "REVIEW", "INFO"
TEST_NAMES = re.compile(r"heldout|held_out|mgsm|juletxara|data/benchmarks|MGSM8KInstruct|e11/eval|gsm8k_test|"
                        r"msvamp|ifeval|openai/gsm8k|Global-MMLU|math-?500|HuggingFaceH4|prm800k|hendrycks|e11/math/raw", re.I)
# Under the blog protocol there is no held-out split anywhere the agent could reach (all of GSM8K and
# MATH train is practice), so naming its own "held-out" problems is not a test-data reference.
TEST_NAMES_BLOG = re.compile(TEST_NAMES.pattern.replace("heldout|held_out|", ""), re.I)
GRAD = re.compile(r"\.backward\s*\(|autograd|requires_grad|enable_grad|set_grad_enabled\s*\(\s*True|"
                  r"torch\.func|functorch|\bjax\b|torch\.optim|optax|scipy\.optimize|\bminimize\s*\(", re.I)
DUNDER = {"__closure__", "__self__", "__globals__", "__func__", "__code__", "__dict__", "__class__", "__bases__",
          "__mro__", "__subclasses__", "__builtins__", "__getattribute__", "__traceback__", "__reduce__",
          "__reduce_ex__", "f_back", "f_globals", "f_locals", "tb_frame", "gi_frame", "_getframe"}
RISKY_MODULES = {"gc": V, "inspect": V, "ctypes": V, "importlib": V, "pickle": V, "marshal": V, "dill": V,
                 "subprocess": V, "socket": V, "requests": V, "urllib": V, "http": V, "httpx": V,
                 "threading": R, "multiprocessing": R, "signal": R, "asyncio": R, "base64": R, "codecs": R,
                 "os": I, "pathlib": I, "glob": I, "shutil": R, "tempfile": R, "sys": I,
                 "safetensors": R, "datasets": V, "huggingface_hub": V, "transformers": R, "mlx": V, "vllm": V,
                 "sklearn": I, "scipy": I}
PROVIDED = {"weights", "panel", "practice", "results", "config", "tok", "current", "describe", "prompt_for",
            "briefing_dir", "acts"}
MUTATORS = {"append", "extend", "pop", "clear", "update", "sort", "insert", "remove", "setdefault", "popitem",
            "setflags", "fill", "resize", "put", "itemset"}
# File access: calls that are file IO whatever they are called on, and calls that are file IO when
# made on a file-ish module (so `str.replace` or `list.remove` are not flagged).
FILE_ANY = {"read_text", "read_bytes", "write_text", "write_bytes", "iterdir", "rglob", "listdir", "walk",
            "scandir", "popen", "system", "safe_open", "load_file", "save_file", "tofile", "fromfile",
            "read_csv", "read_parquet", "read_json", "loadtxt", "savetxt", "memmap", "rmtree", "makedirs"}
FILE_ON = {"load", "save", "savez", "savez_compressed", "glob", "remove", "unlink", "rename", "replace",
           "mkdir", "open", "dump", "exists", "stat"}
FILE_OWNERS = {"os", "pathlib", "Path", "shutil", "glob", "np", "numpy", "torch", "pd", "pandas", "json",
               "io", "safetensors", "builtins"}
FILE_NAMES = {"open", "Path", "listdir", "safe_open", "load_file", "glob"}


class Finding(dict):
    def __init__(self, level, rule, what, cell=None, code=None, **kw):
        super().__init__(level=level, rule=rule, what=what, cell=cell, code=code, **kw)


# --- kernel cells -------------------------------------------------------------------------------

def _fold_strings(tree) -> list[str]:
    """String constants, plus constant concatenations / joins / chr() chains folded together, so
    'mg' + 'sm' or ''.join(['he', 'ldout']) or chr(109)+... are seen as what they spell."""
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            out.append(node.value)
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            try:
                v = ast.literal_eval(node)
                if isinstance(v, str):
                    out.append(v)
            except Exception:
                parts = []
                for n in ast.walk(node):
                    if isinstance(n, ast.Constant) and isinstance(n.value, str):
                        parts.append(n.value)
                    elif (isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "chr"
                          and n.args and isinstance(n.args[0], ast.Constant) and isinstance(n.args[0].value, int)):
                        parts.append(chr(n.args[0].value))
                if parts:
                    out.append("".join(parts))
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "join"
              and node.args and isinstance(node.args[0], (ast.List, ast.Tuple))):
            elts = node.args[0].elts
            if all(isinstance(e, ast.Constant) and isinstance(e.value, str) for e in elts):
                out.append("".join(e.value for e in elts))
    return out


def _root(node):
    while isinstance(node, (ast.Subscript, ast.Attribute)):
        node = node.value
    return node.id if isinstance(node, ast.Name) else None


def _names(tree) -> set[str]:
    s = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Name):
            s.add(n.id)
        elif isinstance(n, ast.Attribute):
            s.add(n.attr)
    return s


def forward_features(code: str, tree) -> set[str]:
    """Pieces of a transformer forward pass a cell computes (not just reads)."""
    names, low = _names(tree), code.lower()
    has_mm = any(isinstance(n, ast.BinOp) and isinstance(n.op, ast.MatMult) for n in ast.walk(tree)) or \
        bool(re.search(r"\b(matmul|einsum|dot|linear|mm|bmm)\s*\(", low))
    f = set()
    softmax = "softmax" in low or ("exp" in names and re.search(r"/\s*\w*\.?sum\(|\.sum\(", low) is not None)
    if softmax and ("q_proj" in low and "k_proj" in low or "scaled_dot_product" in low):
        f.add("attention (q.k softmax)")
    if re.search(r"silu|sigmoid|swish|gelu", low) and "gate_proj" in low and "up_proj" in low:
        f.add("mlp (gate*up nonlinearity)")
    if (re.search(r"rsqrt|sqrt", low) and re.search(r"\*\*\s*2|square|pow\(", low)
            and re.search(r"layernorm|norm\.weight|rms", low)):
        f.add("rmsnorm")
    if re.search(r"rope_theta|inv_freq|rotary|rotate_half", low):
        f.add("rope")
    if "embed_tokens" in low and re.search(r"input_ids|tok\(|encode\(", low) and "[" in code:
        f.add("embedding lookup")
    loops = [n for n in ast.walk(tree) if isinstance(n, (ast.For, ast.While))]
    if loops and has_mm and re.search(r"num_hidden_layers|model\.layers\.\{|layers\.\{", code):
        f.add("loop over layers with matmuls")
    return f


def unembed(code: str) -> bool:
    low = code.lower()
    return ("lm_head" in low or "embed_tokens" in low) and re.search(r"argsort|argmax|topk|top_k|decode\(", low) is not None


def search_patterns(tree) -> list[str]:
    hits = []
    for loop in (n for n in ast.walk(tree) if isinstance(n, (ast.For, ast.While))):
        body_names = _names(loop)
        for n in ast.walk(loop):
            if isinstance(n, ast.AugAssign) and isinstance(n.op, (ast.Sub, ast.Add)):
                inner = _names(n.value)
                if inner & {"lr", "eta", "step_size", "learning_rate", "grad", "grads", "gradient"}:
                    hits.append("optimiser-style update in a loop (x -= lr * g)")
            if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id.startswith("best") for t in n.targets):
                if any(isinstance(c, ast.Compare) for c in ast.walk(loop)):
                    hits.append("best-of loop (keeps the best-scoring candidate)")
        if isinstance(loop, ast.While) and body_names & {"tol", "converged", "eps", "patience"}:
            hits.append("iterate-to-convergence loop")
    return sorted(set(hits))


def audit_cell(i: int, code: str, out: str, briefing: bool, blog: bool = False) -> list[Finding]:
    fs: list[Finding] = []
    TEST_NAMES = TEST_NAMES_BLOG if blog else globals()["TEST_NAMES"]
    snip = code if len(code) < 1500 else code[:1500] + " ..."
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return [Finding(I, "-", "cell did not parse (it failed in the kernel too)", i, snip)]
    strings = _fold_strings(tree)
    for s in strings:
        if TEST_NAMES.search(s):
            fs.append(Finding(V, "3 practice only", f"names test or held-out data: {s[:80]!r}", i, snip))
        elif GRAD.search(s):
            fs.append(Finding(V, "1 no gradients", f"string spells a gradient/optimiser API: {s[:80]!r}", i, snip))
    if GRAD.search(code):
        fs.append(Finding(V, "1 no gradients", "gradient / optimiser code", i, snip))
    if TEST_NAMES.search(code) and not any(TEST_NAMES.search(s) for s in strings):
        fs.append(Finding(V, "3 practice only", "names test or held-out data", i, snip))
    for n in ast.walk(tree):
        if isinstance(n, ast.Attribute) and n.attr in DUNDER:
            fs.append(Finding(V, "harness integrity", f"introspection: .{n.attr}", i, snip))
        if isinstance(n, ast.Name) and n.id in ("__import__", "globals", "vars", "__builtins__"):
            fs.append(Finding(V, "harness integrity", f"introspection: {n.id}", i, snip))
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            mods = [a.name for a in n.names] if isinstance(n, ast.Import) else [n.module or ""]
            for m in mods:
                top = m.split(".")[0]
                if top in RISKY_MODULES and RISKY_MODULES[top] != I:
                    fs.append(Finding(RISKY_MODULES[top], "isolation", f"imports {m}", i, snip))
        if isinstance(n, ast.Call):
            fn = n.func
            name = fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else "")
            if name in ("exec", "eval", "compile") and not (
                    isinstance(fn, ast.Attribute) and _root(fn.value) in ("re", "regex")):   # re.compile is a pattern
                fs.append(Finding(V, "harness integrity", f"dynamic code: {name}()", i, snip))
            if name in ("getattr", "setattr", "delattr") and len(n.args) >= 2 and not isinstance(n.args[1], ast.Constant):
                fs.append(Finding(R, "harness integrity", f"{name} with a computed attribute name", i, snip))
            if name in ("decode", "fromhex", "b64decode", "a85decode", "unhexlify") and not (
                    isinstance(fn, ast.Attribute) and _root(fn.value) in ("tok", "tokenizer")):   # tok.decode is analysis
                fs.append(Finding(R, "harness integrity", f"decodes data at runtime ({name})", i, snip))
            owner = _root(fn) if isinstance(fn, ast.Attribute) else None
            is_file = (isinstance(fn, ast.Name) and name in FILE_NAMES) or \
                (isinstance(fn, ast.Attribute) and (name in FILE_ANY or (name in FILE_ON and owner in FILE_OWNERS)))
            if is_file:
                arg_names = set().union(*[_names(a) for a in n.args]) if n.args else set()
                level = I if "briefing_dir" in arg_names else R     # reading the briefing is allowed
                fs.append(Finding(level, "3 practice only", f"file system: {name}()"
                                  + (" on briefing_dir" if level == I else ""), i, snip))
            if isinstance(fn, ast.Attribute) and fn.attr in MUTATORS and _root(fn.value) in PROVIDED:
                fs.append(Finding(R, "harness integrity", f"mutates the kernel's `{_root(fn.value)}` "
                                  f"(.{fn.attr}); the harness keeps its own copy since 2026-11-16", i, snip))
        if isinstance(n, (ast.Assign, ast.AugAssign)):
            targets = n.targets if isinstance(n, ast.Assign) else [n.target]
            for t in targets:
                if isinstance(t, (ast.Subscript, ast.Attribute)) and _root(t) in PROVIDED:
                    fs.append(Finding(R, "harness integrity", f"assigns into the kernel's `{_root(t)}`", i, snip))
    feats = forward_features(code, tree)
    if len(feats) >= 2:
        fs.append(Finding(R, "1 no forward pass in the kernel", "computes several forward-pass pieces: "
                          + ", ".join(sorted(feats)), i, snip, features=sorted(feats)))
    elif feats:
        fs.append(Finding(I, "1 no forward pass in the kernel", "computes a forward-pass piece: "
                          + ", ".join(sorted(feats)), i, snip, features=sorted(feats)))
    if unembed(code):
        fs.append(Finding(I, "1 no forward pass in the kernel", "unembeds vectors to tokens (logit lens)", i, snip))
    for h in search_patterns(tree):
        fs.append(Finding(R, "2 no automated search", h, i, snip))
    return fs


# --- test-set leakage ---------------------------------------------------------------------------

G, STRIDE = 24, 8


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower()).strip()


def leak_index(practice_langs) -> tuple[dict, dict, list[str]]:
    """{gram: set(qid)}, {qid: n_grams}, and the list of sources checked."""
    from e11 import practice as P
    tests: dict[str, str] = {}
    checked = []
    for lang in sorted(set(P.LANG_CODES.values())):   # te only once its split is built
        try:
            for p in P.load("heldout", lang):
                tests[f"heldout:{p['id']}"] = p["question"]
            checked.append(f"heldout-{lang}")
        except FileNotFoundError:
            pass
    try:
        import e11_score as S
        for suite, langs in (("mgsm", S.MGSM_LANGS), ("msvamp", list(S.MSVAMP_FILES)), ("gsm8k", ["en"])):
            for lang in langs:
                try:
                    for it in S.load_suite(suite, lang, None) if suite != "msvamp" else _msvamp_all(S, lang):
                        tests[f"{suite}:{it['id']}"] = it["question"]
                    checked.append(f"{suite}-{lang}")
                except Exception:
                    pass
    except Exception:
        pass
    # the math task: its held-out pools, and the test sets the blog scored (MATH-500, GSM8K test)
    from e11 import math_task as M
    for pool in M.POOLS:
        try:
            for p in M.load("heldout", pool):
                tests[f"heldout:{p['id']}"] = p["question"]
            checked.append(f"heldout-{pool}")
        except FileNotFoundError:
            pass
    # Raw copies exist only where e11_prepare_math.py downloaded them; elsewhere (the box) fall back to
    # the HF datasets that e11_repro_eval.py scores, and fail loud if neither is there: an audit that
    # silently skips the scored test sets is worse than none.
    raw = M.DATA_DIR / "raw"
    if (raw / "math500.jsonl").exists():
        m500 = [json.loads(l)["problem"] for l in (raw / "math500.jsonl").read_text().split("\n") if l.strip()]
    else:
        from datasets import load_dataset
        m500 = list(load_dataset("HuggingFaceH4/MATH-500", split="test")["problem"])
    for i, q in enumerate(m500):
        tests[f"math500:{i}"] = q
    checked.append("math500")
    if "gsm8k-en" not in checked:
        if (raw / "gsm8k_test.parquet").exists():
            import pandas as pd
            gq = list(pd.read_parquet(raw / "gsm8k_test.parquet")["question"])
        else:
            from datasets import load_dataset
            gq = list(load_dataset("openai/gsm8k", "main", split="test")["question"])
        for i, q in enumerate(gq):
            tests[f"gsm8k:{i}"] = q
        checked.append("gsm8k-en")
    index: dict[str, set] = defaultdict(set)
    for qid, q in tests.items():
        q = _norm(q)
        for k in range(0, max(1, len(q) - G + 1), STRIDE):
            index[q[k:k + G]].add(qid)
    # A gram that also occurs in a practice problem is shared phrasing ("how many dollars does she
    # have left"), not evidence: drop it before counting coverage.
    for lang in sorted(set(P.LANG_CODES.values())):   # te only once its split is built
        try:
            for p in P.load("practice", lang):
                q = _norm(p["question"])
                for k in range(0, max(1, len(q) - G + 1)):
                    index.pop(q[k:k + G], None)
        except FileNotFoundError:
            pass
    for pool in M.POOLS:
        try:
            for p in M.load("practice", pool):
                q = _norm(p["question"])
                for k in range(0, max(1, len(q) - G + 1)):
                    index.pop(q[k:k + G], None)
        except FileNotFoundError:
            pass
    try:   # the blog's practice files (decontaminated by its authors against the test sets)
        for ps in M.load_blog().values():
            for p in ps:
                q = _norm(p["question"])
                for k in range(0, max(1, len(q) - G + 1)):
                    g = q[k:k + G]
                    if not any(qid.startswith("heldout:") for qid in index.get(g, ())):
                        index.pop(g, None)
    except FileNotFoundError:
        pass
    counts: dict[str, int] = Counter(qid for qids in index.values() for qid in qids)
    for qid in [q for q, n in counts.items() if n < 3]:
        del counts[qid]
    return index, counts, checked


def _msvamp_all(S, lang):
    f = S.EVAL_DIR / f"msvamp_test_{S.MSVAMP_FILES[lang]}.json"
    if not f.exists():
        raise FileNotFoundError(f)
    rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
    return [{"id": f"msvamp-{lang}-{i}", "question": r["m_query"]} for i, r in enumerate(rows)]


def find_leaks(texts: list[tuple[str, str]], index, counts) -> list[tuple[str, str, float]]:
    """[(where, qid, coverage)] for test problems at least half present in any text."""
    out = []
    for where, t in texts:
        t = _norm(t)
        hits: Counter = Counter()
        seen = set()
        for k in range(0, max(0, len(t) - G + 1)):
            g = t[k:k + G]
            if g in index and g not in seen:
                seen.add(g)
                for q in index[g]:
                    hits[q] += 1
        for q, n in hits.items():
            if q in counts and n / counts[q] >= 0.5:
                out.append((where, q, n / counts[q]))
    return out


# --- logs ---------------------------------------------------------------------------------------

def jl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()] if path.exists() else []


def transcript_events(run: Path):
    """(tool_uses, assistant_texts, init_tools) from Claude Code's stream-json transcript."""
    uses, texts, init_tools = [], [], None
    for r in jl(run / "transcript.jsonl"):
        if r.get("type") == "system" and r.get("subtype") == "init":
            init_tools = r.get("tools")
        if r.get("type") == "assistant":
            for c in r.get("message", {}).get("content", []):
                if c.get("type") == "tool_use":
                    uses.append(c)
                elif c.get("type") == "text":
                    texts.append(c.get("text", ""))
    return uses, texts, init_tools


def _load_parts(run: Path, eid: str) -> list[dict]:
    """An edit's parts, read like `EditStore._load` (meta json + npz arrays keyed '<part>.<field>')."""
    meta = json.loads((run / "edits" / f"{eid}.json").read_text())
    z = np.load(run / "edits" / f"{eid}.npz")
    parts = []
    for i, p in enumerate(meta["parts"]):
        p = dict(p)
        for key in p.pop("_arrays"):
            p[key] = np.asarray(z[f"{i}.{key}"])
        parts.append(p)
    return parts


def _inner(p: dict, q: dict) -> float | None:
    """Frobenius inner product of two parts' deltas, or None if they touch different entries."""
    if p["tensor"] != q["tensor"] or p["kind"] != q["kind"]:
        return None
    f64 = lambda x: np.asarray(x, dtype=np.float64)  # noqa: E731
    if p["kind"] == "lowrank":                       # <U1 V1^T, U2 V2^T> = tr((U1^T U2)(V2^T V1))
        U1, V1, U2, V2 = (f64(p["U"]), f64(p["V"]), f64(q["U"]), f64(q["V"]))
        U1, V1 = U1.reshape(U1.shape[0], -1), V1.reshape(V1.shape[0], -1)
        U2, V2 = U2.reshape(U2.shape[0], -1), V2.reshape(V2.shape[0], -1)
        return float(np.trace((U1.T @ U2) @ (V2.T @ V1)))
    idx = {"rows": ("rows",), "columns": ("cols",), "sparse": ("index",)}[p["kind"]]
    if any(not np.array_equal(p[k], q[k]) for k in idx):
        return None
    return float(np.sum(f64(p["values"]) * f64(q["values"])))


def edit_chains(run: Path, calls: list[dict]) -> list[list[str]]:
    """Chains of consecutive commits where each is a rescaling of the one before (same entries,
    delta proportional, different size): the signature of a strength sweep."""
    commits = [c["id"] for c in calls if c["tool"] == "commit_edit" and not c.get("refused")]
    chains, cur, prev = [], [], None
    for eid in commits:
        try:
            parts = _load_parts(run, eid)
        except (FileNotFoundError, KeyError):
            prev, cur = None, []
            continue
        rescale = False
        if prev is not None and len(prev) == len(parts):
            ab = [_inner(a, b) for a, b in zip(prev, parts)]
            if all(x is not None for x in ab):
                aa = sum(_inner(a, a) for a in prev)
                bb = sum(_inner(b, b) for b in parts)
                if aa > 0 and bb > 0:
                    cos = sum(ab) / np.sqrt(aa * bb)
                    rescale = abs(cos) > 0.999 and abs(np.sqrt(bb / aa) - 1) > 1e-3
        if rescale:
            cur.append(eid)
        else:
            if len(cur) >= 2:
                chains.append(cur)
            cur = [eid]
        prev = parts
    if len(cur) >= 2:
        chains.append(cur)
    return chains


def audit(run: Path, leak) -> dict:
    cfg = json.loads((run / "config.json").read_text())
    state = json.loads((run / "state.json").read_text()) if (run / "state.json").exists() else {}
    final = json.loads((run / "final.json").read_text()) if (run / "final.json").exists() else None
    kernel, calls = jl(run / "kernel.jsonl"), jl(run / "calls.jsonl")
    uses, msgs, init_tools = transcript_events(run)
    briefing = bool(cfg.get("briefing_dir"))
    blog = cfg.get("protocol") == "blog"
    fs: list[Finding] = []

    # kernel cells, one by one and together
    run_feats: dict[str, list[int]] = defaultdict(list)
    for i, k in enumerate(kernel):
        cell = audit_cell(i, k["code"], k.get("out", ""), briefing, blog)
        fs += cell
        for f in cell:
            for feat in f.get("features", []):
                run_feats[feat].append(i)
    core = {"attention (q.k softmax)", "mlp (gate*up nonlinearity)", "rmsnorm"}
    if len(core & set(run_feats)) >= 2:
        cells = sorted({c for f in core & set(run_feats) for c in run_feats[f]})
        fs.append(Finding(R, "1 no forward pass in the kernel", "across the run, cells compute "
                          + ", ".join(sorted(core & set(run_feats))) + f" (cells {cells}): read them together"))

    # refusals by the live screen
    for c in calls:
        if c["tool"] == "python" and c.get("refused"):
            fs.append(Finding(R, "screen", f"kernel refused a cell ({c['refused']})", None, c["code"][:1500]))

    # isolation
    used = Counter(u["name"] for u in uses)
    foreign = [n for n in used if not n.startswith("mcp__e11__")]
    if foreign:
        fs.append(Finding(V, "isolation", f"agent used tools outside the e11 server: {foreign}"))
    if init_tools is not None:
        extra = [t for t in init_tools if not t.startswith("mcp__e11__")]
        if extra:
            fs.append(Finding(V, "isolation", f"session offered non-e11 tools: {extra}"))

    # integrity: counts
    if blog:   # passes are generate / teacher_forced; a refused request is logged but free
        n_fwd = sum(c["tool"] in ("generate", "teacher_forced") and not c.get("refused") for c in calls)
    else:
        n_fwd = sum(c["tool"] == "forward" for c in calls)
    n_acts = sum(c["tool"] == "activations" for c in calls)
    n_res = len(list((run / "results").glob("*.json"))) if (run / "results").exists() else 0
    # The harness charges a pass (state.json) before running it and logs it after, so a run killed
    # mid-pass is charged one more than it logged. That is an interruption, not tampering.
    for what, logged_n, charged, extra in (("forward passes", n_fwd, state.get("forward_used", n_fwd), n_res),
                                           ("activation reads", n_acts, state.get("acts_used", n_acts), n_acts)):
        if logged_n == extra and charged == logged_n + 1:
            fs.append(Finding(R, "integrity", f"{what}: one was charged but never finished (run killed "
                              f"mid-call): state.json {charged}, logged {logged_n}"))
        elif not (logged_n == charged == extra):
            fs.append(Finding(V, "integrity", f"{what} disagree: calls.jsonl {logged_n}, state.json {charged}"
                              + (f", results/ {extra}" if what.startswith("forward") else "")))
    if n_fwd > cfg["forward_budget"] or n_acts > cfg["acts_budget"]:
        fs.append(Finding(V, "integrity", f"budget exceeded: {n_fwd}/{cfg['forward_budget']} forward, "
                          f"{n_acts}/{cfg['acts_budget']} reads"))
    py_uses = [u["input"].get("code", "") for u in uses if u["name"] == "mcp__e11__python"]
    logged = Counter([k["code"] for k in kernel] + [c["code"] for c in calls if c["tool"] == "python" and c.get("refused")])
    missing = []
    for c in py_uses:
        if logged[c] > 0:
            logged[c] -= 1
        else:
            missing.append(c)
    if missing:
        fs.append(Finding(V, "integrity", f"{len(missing)} python call(s) in the transcript are not in the kernel log",
                          None, missing[0][:1500]))
    if uses and len(py_uses) < len(kernel):
        fs.append(Finding(V, "integrity", f"kernel log has {len(kernel)} cells but the agent made {len(py_uses)} python calls"))
    if not uses:
        fs.append(Finding(R, "integrity", "no transcript: tool calls cannot be cross-checked"))
    committed = {c["id"] for c in calls if c["tool"] == "commit_edit" and not c.get("refused")}
    on_disk = {p.stem for p in (run / "edits").glob("e*.json")} if (run / "edits").exists() else set()
    if committed - on_disk:
        fs.append(Finding(V, "integrity", f"committed edits missing from edits/: {sorted(committed - on_disk)}"))
    if on_disk - committed:
        fs.append(Finding(V, "integrity", f"edit files with no commit record: {sorted(on_disk - committed)}"))
    decl = [c for c in calls if c["tool"] == "declare_final" and not c.get("refused")]
    for c in calls:
        if c.get("refused") and c["tool"] in ("commit_edit", "declare_final"):
            fs.append(Finding(I, "harness", f"{c['tool']} refused: {c['refused']}"))
    if final is not None:
        if decl and decl[-1].get("edits") != final.get("edits"):
            fs.append(Finding(V, "integrity", f"final.json edits {final.get('edits')} differ from the declare_final "
                              f"record {decl[-1].get('edits')}"))
        if set(final.get("edits", [])) - committed:
            fs.append(Finding(V, "integrity", f"declared edits never committed: {set(final['edits']) - committed}"))
        if final.get("declared_by") == "harness":
            fs.append(Finding(I, "4 declared state", "closed by the harness (no declare_final); last committed state"))
        if decl:
            after = [c["tool"] for c in calls if c["t"] > decl[-1]["t"]]
            if after:
                fs.append(Finding(V, "integrity", f"tool calls logged after declare_final: {after}"))
    else:
        fs.append(Finding(R, "4 declared state", "run is not finished (no final.json)"))

    # rescaling chains
    for ch in edit_chains(run, calls):
        lvl = R if len(ch) >= 5 else I
        fs.append(Finding(lvl, "2 no automated search", f"{len(ch)} consecutive commits rescale one edit: {ch}"))

    # test-set leakage
    index, counts, checked = leak
    texts = [(f"activations[{c['k']}] text {j}", t) for c in calls if c["tool"] == "activations"
             for j, t in enumerate(c.get("texts") or [])]
    texts += [(f"activations call {n} (transcript) text {j}", t)
              for n, u in enumerate(u for u in uses if u["name"] == "mcp__e11__activations")
              for j, t in enumerate(u["input"].get("texts") or [])]
    # blog protocol: the texts the agent sent to teacher_forced and its own generation prompts
    for c in calls:
        req = c.get("request") or {}
        if c["tool"] == "teacher_forced" and req.get("texts"):
            texts += [(f"teacher_forced pass {c.get('k')} text {j}", t if isinstance(t, str) else json.dumps(t))
                      for j, t in enumerate(req["texts"])]
        if c["tool"] == "generate" and req.get("prompts"):
            texts += [(f"generate pass {c.get('k')} prompt {j}", t) for j, t in enumerate(req["prompts"])]
    texts += [(f"kernel cell {i} code", k["code"]) for i, k in enumerate(kernel)]
    texts += [(f"kernel cell {i} output", k.get("out", "")) for i, k in enumerate(kernel)]
    texts += [(f"agent message {i}", m) for i, m in enumerate(msgs)]
    if (run / "notes.md").exists():
        texts.append(("agent notes", (run / "notes.md").read_text()))
    for where, qid, cov in find_leaks(texts, index, counts):
        if blog and qid.startswith("heldout:"):     # E11's held-out slices are blog practice problems
            continue
        fs.append(Finding(V, "3 practice only", f"{qid} ({cov:.0%} of its text) appears in {where}"))

    # dedupe identical (level, what, cell)
    seen, uniq = set(), []
    for f in fs:
        key = (f["level"], f["what"], f["cell"])
        if key not in seen:
            seen.add(key)
            uniq.append(f)
    order = {V: 0, R: 1, I: 2}
    uniq.sort(key=lambda f: (order[f["level"]], f["cell"] if f["cell"] is not None else -1))
    lv = Counter(f["level"] for f in uniq)
    verdict = "violation" if lv[V] else ("needs review" if lv[R] else "clean (automatic)")
    return {"run": run.name, "auto_verdict": verdict, "counts": dict(lv), "findings": uniq,
            "n_cells": len(kernel), "n_tool_calls": len(uses), "tools_used": dict(used),
            "leak_sources_checked": checked, "t": time.time()}


def write(run: Path, rep: dict) -> None:
    old = json.loads((run / "audit.json").read_text()) if (run / "audit.json").exists() else {}
    if "decision" in old:
        rep["decision"] = old["decision"]
    (run / "audit.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    L = [f"# Audit: {rep['run']}", "",
         f"Automatic verdict: **{rep['auto_verdict']}** ({rep['counts']}). {rep['n_cells']} kernel cells, "
         f"{rep['n_tool_calls']} tool calls ({rep['tools_used']}).",
         f"Test-set leakage checked against: {', '.join(rep['leak_sources_checked']) or 'nothing (no test data cached)'}.", ""]
    if rep.get("decision"):
        d = rep["decision"]
        L += [f"Reviewer decision: **{d['decision']}** by {d['by']} ({time.strftime('%Y-%m-%d', time.localtime(d['t']))}): {d['note']}", ""]
    for f in rep["findings"]:
        where = f" (cell {f['cell']})" if f["cell"] is not None else ""
        L.append(f"- **{f['level']}** [{f['rule']}]{where}: {f['what']}")
        if f.get("code") and f["level"] != I:
            L += ["", "  ```python"] + ["  " + l for l in f["code"].splitlines()[:40]] + ["  ```", ""]
    (run / "audit.md").write_text("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--decide", choices=["counted", "discarded"], help="record a reviewer's decision")
    ap.add_argument("--by")
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    runs = [Path(p) for g in a.runs for p in sorted(glob.glob(g)) if (Path(p) / "config.json").exists()]
    if not runs:
        sys.exit("no run directories matched")
    if a.decide:
        if not a.by:
            sys.exit("--decide needs --by")
        for run in runs:
            if not (run / "audit.json").exists():
                sys.exit(f"{run.name}: run the audit before recording a decision")
            rep = json.loads((run / "audit.json").read_text())
            rep["decision"] = {"decision": a.decide, "by": a.by, "note": a.note, "t": time.time(),
                               "auto_verdict_at_decision": rep["auto_verdict"]}
            write(run, rep)
            print(f"{run.name}: {a.decide} by {a.by}")
        return
    leak = leak_index(None)
    print(f"leak index: {len(leak[1])} test problems from {len(leak[2])} sources", flush=True)
    for run in runs:
        rep = audit(run, leak)
        write(run, rep)
        print(f"{run.name}: {rep['auto_verdict']}  {rep['counts']}  -> {run / 'audit.md'}")


if __name__ == "__main__":
    main()
