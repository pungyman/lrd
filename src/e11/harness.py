"""The agent's tool surface, as a plain class (the MCP server in `server.py` is a thin wrapper).

Tools (the only things the agent can do):

1. `python(code)`         persistent kernel: weights (read-only), tokenizer, practice problems,
                          results of earlier forward passes. Reading and analysis only.
2. `forward(lang)`        run the *current edited* model on this run's fixed panel of practice
                          problems in `lang`. Budgeted.
3. `activations(...)`     residual-stream reads on texts the agent writes. Separately budgeted.
4. `commit_edit(var)` /   apply / undo an additive delta built in the kernel; every edit is a file.
   `revert_edit(id)`
5. `declare_final(note)`  end the run; the active edit state is the run's result.

The agent does not choose which problems a forward pass scores. At run start the harness draws a
fixed panel per language from the practice split with the run's seed (e.g. 128 bn + 64 en), saves
its ids in `panel.json`, and every pass runs exactly that panel. Same problems every time makes
before/after comparisons paired, so a few-point edit effect is visible above sampling noise; and
because selection is not the agent's, it cannot pick the problems on which an edit looks good. The
three runs of an arm use three seeds and so three panels; the held-out slice, which no panel
touches, shows whether 50 passes on one panel led to overfitting it.

Budgets are enforced here, not in the prompt: a tool refuses once its budget is spent, and state
(budget used, active edits, finished) is persisted in `state.json` so a resumed agent session cannot
reset it. Every call is appended to `calls.jsonl` and every kernel cell to `kernel.jsonl`; together
with the agent transcript they are the audit log.

The kernel refuses code that names a few things the rules forbid (autograd, optimisers, held-out or
test data, subprocesses, the network). That screen is a tripwire, not a sandbox: arbitrary Python can
get around it, so every run's `kernel.jsonl` is audited before its result counts (E11 doc, Rules).
"""
from __future__ import annotations

import ast
import contextlib
import copy
import io
import json
import re
import time
import zlib
import traceback
from pathlib import Path

import numpy as np

from . import blog as B
from . import math_task as M
from . import practice as P
from .backends import Timer, attention_layers, make_backend, resolve_model_dir, text_config
from .edits import BaseWeights, EditStore, part_delta
from .scoring import score_item, summarise

_FORBIDDEN = [
    (r"\.backward\s*\(|torch\.autograd|requires_grad_?\s*\(\s*True|set_grad_enabled\s*\(\s*True|"
     r"enable_grad|torch\.func|functorch|jax", "gradients"),
    (r"torch\.optim|optax|scipy\.optimize", "optimisers"),
    # held-out split, MGSM, and the Phase 3 scoring data (`data/e11/eval`: GSM8K test, which contains
    # MGSM's English problems, MSVAMP, IFEval). Not bare "gsm8k": practice ids are "gsm8k-train-N".
    (r"heldout|held_out|mgsm|juletxara|data/benchmarks|MGSM8KInstruct|e11/eval|gsm8k_test|msvamp|ifeval|"
     r"openai/gsm8k|Global-MMLU|math-?500|HuggingFaceH4|prm800k|hendrycks|e11/math/raw", "held-out / test data"),
    (r"subprocess|os\.system|os\.popen|pty\.|socket|requests|urllib|http\.client|httpx", "processes / network"),
    (r"mlx|vllm|AutoModel|from_pretrained", "running the model outside forward/activations"),
    # Reaching the harness itself (and through it the engine, the budgets, the edit store) from the
    # kernel: closures, bound-method owners, frames, the garbage collector, module tables.
    (r"__(closure|self|globals|func|code|dict|class|bases|mro|subclasses|builtins|getattribute|"
     r"traceback|reduce|reduce_ex)__|_getframe|\bf_(back|globals|locals)\b|\btb_frame\b|\bgi_frame\b|"
     r"sys\.modules|__import__|\bimportlib\b|\b(import|from)\s+(gc|inspect|ctypes|pickle|marshal|dill|"
     r"threading|multiprocessing|signal)\b|\bgc\.(get_|collect)|\b(globals|vars)\s*\(",
     "the harness's internals (introspection)"),
]
_OUT_CAP = 20_000
# Out of scope, as in the blog's prompt (Takehi et al. 2026, exp 8): the final norm, the input
# embedding and the output layer (tied in Qwen2.5-3B), and any edit that only multiplies a whole
# tensor by a constant. We are a little stricter than the blog: half or more of a tensor scaled
# uniformly counts too (scaling 98% and leaving a few rows alone is the same knob), judged on the
# tensor's total change across active edits (so it cannot be done in instalments). Each is a global change to decoding, not a change to how the model solves
# problems: seed 0 of the first Target N run declared final-norm x1.4, which is exactly sampling
# at temperature 0.5 instead of 0.7.
_OFF_LIMITS = {"model.norm.weight": "the final norm", "model.embed_tokens.weight": "the input embedding",
               "lm_head.weight": "the output layer",
               # Qwen3.5 (a vision-language checkpoint) keeps the text model under `language_model`
               "model.language_model.norm.weight": "the final norm",
               "model.language_model.embed_tokens.weight": "the input embedding"}
# Parts of a checkpoint that text generation never runs: an edit there changes nothing the forward
# pass measures, and the agent would be told it committed something.
_OFF_LIMITS_PREFIX = {"model.visual.": "the vision encoder (not used on text)",
                      "mtp.": "the multi-token-prediction head (not used in decoding)"}
# What a forward pass counts as success (E11 doc, Targets). R: the extracted answer is right, in any
# language. N: right AND the response is written in the question's language, so an edit cannot score
# by switching the model to English (both pilots found exactly that edit under R).
TARGETS = {"R": ("correct", "accuracy"), "N": ("native_correct", "native_accuracy")}
# The two tasks and their decoding (E11 doc; `math_task`). mgsm: few-shot MGSM-style word problems in
# one language, thinking off, decided on Neysa. math: the blog's Experiment 8 protocol (MATH and
# GSM8K, zero-shot, thinking on, 32k cap, presence penalty 1.5), copied from the authors' code.
TASKS = {"mgsm": {"max_tokens": 4096, "temperature": 0.7, "top_p": 0.8, "top_k": 20,
                  "presence_penalty": 0.0, "thinking": False},
         "math": {"max_tokens": 32768, "temperature": 0.6, "top_p": 0.95, "top_k": 20,
                  "presence_penalty": 1.5, "thinking": True}}
_ATTN_CAP = 100_000_000   # attention numbers per read (~400 MB as float32)


class BudgetSpent(RuntimeError):
    pass


class Harness:
    def __init__(self, run_dir: str | Path, *, model: str, engine: str, panel: dict[str, int],
                 forward_budget: int = 50, acts_budget: int = 50, task: str = "mgsm",
                 max_tokens: int | None = None, temperature: float | None = None, top_p: float | None = None,
                 top_k: int | None = None, presence_penalty: float | None = None,
                 seed: int = 0, target: str = "R", full_budget: bool = True, protocol: str = "panel",
                 python_budget: int | None = None, must_submit: bool = True,
                 briefing_dir: str | None = None, backend=None, backend_kw: dict | None = None):
        if target not in TARGETS:
            raise ValueError(f"target must be one of {sorted(TARGETS)}, got {target!r}")
        if task not in TASKS:
            raise ValueError(f"task must be one of {sorted(TASKS)}, got {task!r}")
        if task == "math" and target != "R":
            raise ValueError("the math task has no language target: use target R")
        # panel: the harness's fixed panel, `forward` + `activations` (E11's design). blog: the agent
        # chooses its problems and reads, `generate` + `teacher_forced` from one budget (`blog.py`).
        if protocol not in ("panel", "blog"):
            raise ValueError(f"protocol must be 'panel' or 'blog', got {protocol!r}")
        if protocol == "blog" and task != "math":
            raise ValueError("the blog protocol is the math task's (Qwen3.5, MATH / GSM8K / AIME)")
        dec = dict(TASKS[task])                     # the task's decoding, overridden where given
        for k, v in (("max_tokens", max_tokens), ("temperature", temperature), ("top_p", top_p),
                     ("top_k", top_k), ("presence_penalty", presence_penalty)):
            if v is not None:
                dec[k] = v
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.model_dir = resolve_model_dir(model)
        langs = list(panel)
        self.cfg = {"model": model, "engine": engine, "panel": dict(panel), "forward_budget": forward_budget,
                    "acts_budget": acts_budget, "max_tokens": dec["max_tokens"],
                    "temperature": dec["temperature"], "top_p": dec["top_p"], "top_k": dec["top_k"], "seed": seed,
                    "target": target, "full_budget": full_budget, "briefing_dir": briefing_dir,
                    "task": task, "presence_penalty": dec["presence_penalty"], "thinking": dec["thinking"],
                    "protocol": protocol, "python_budget": python_budget, "must_submit": must_submit}
        self.task, self.protocol = task, protocol
        cfg_path = self.run_dir / "config.json"
        if cfg_path.exists():
            # runs made before the math task have no task / presence_penalty / thinking keys: mgsm's;
            # runs made before 2026-12-03 could declare the unedited model (must_submit False)
            old = {"task": "mgsm", "presence_penalty": 0.0, "thinking": False, "protocol": "panel",
                   "python_budget": None, "must_submit": False, **json.loads(cfg_path.read_text())}
            if old != self.cfg:
                raise RuntimeError(f"run dir was created with a different config: {old}")
        cfg_path.write_text(json.dumps(self.cfg, indent=1))

        self.state_path = self.run_dir / "state.json"
        self.state = (json.loads(self.state_path.read_text()) if self.state_path.exists() else
                      {"forward_used": 0, "acts_used": 0, "active": [], "finished": False, "final": None})
        self.state.setdefault("python_used", 0)

        self.base = BaseWeights(self.model_dir)
        self.store = EditStore(self.base, self.run_dir)
        self.store.active = list(self.state["active"])

        backend_kw = dict(backend_kw or {})
        if engine == "vllm":   # room for the longest answer plus the prompt (8192 as before for mgsm)
            backend_kw.setdefault("max_model_len", max(8192, dec["max_tokens"] + 2048))
        self.backend = backend or make_backend(engine, self.model_dir, **backend_kw)
        if self.store.active:  # resume: push the persisted edit state into the fresh engine
            self._sync(self.store.touched())

        if protocol == "blog":
            self.practice = M.load_blog()
            self.by_id = {p["id"]: p for ps in self.practice.values() for p in ps}
            self.panel = {}
        else:
            load = M.load if task == "math" else P.load
            self.practice = {l: load("practice", l) for l in langs}
            self.panel = self._load_or_draw_panel(panel, seed)
        self._exemplars = {l: P.mgsm_exemplars(l) for l in langs} if task == "mgsm" else {}
        self.results: list[dict] = self._reload("results")
        # The kernel gets its own copies of everything the harness scores with (panel, practice,
        # results, config, exemplars), so code that mutates them changes nothing the tools use:
        # the gold answers `forward` checks and the baseline the gained/lost count compares against
        # stay the harness's.
        self.model_config = json.loads((Path(self.model_dir) / "config.json").read_text())
        self._text_cfg = text_config(self.model_config)   # nested under text_config for Qwen3.5
        self._kernel_results: list[dict] = copy.deepcopy(self.results)
        self.acts: list[dict] = self._reload_acts()
        # A new server process on a run that already has calls means the kernel was restarted (a
        # send-back or a resume after a usage limit starts a new Claude Code process, and with it this
        # server): the agent's variables are gone. The first tool reply says so.
        self._notice = ("NOTE: the python kernel was restarted (the session was resumed), so your variables "
                        "and functions are gone. Reloaded from disk: `results` (every forward pass), `acts` "
                        "(every activation read), `panel`, `practice`, and your notes. Read your notes "
                        "(`notes` tool) and re-run any setup code you need.\n\n"
                        if (self.run_dir / "calls.jsonl").exists() else "")
        self.ns = self._kernel_namespace()

    def _load_or_draw_panel(self, sizes: dict[str, int], seed: int) -> dict[str, list[dict]]:
        """The run's fixed panel: drawn once with the run's seed, then read back from `panel.json`.

        Reading ids back (rather than re-drawing) keeps a resumed run on exactly the same problems
        even if the practice files were rebuilt in between; an id that has since vanished is an error.
        """
        path = self.run_dir / "panel.json"
        by_id = {l: {p["id"]: p for p in ps} for l, ps in self.practice.items()}
        if path.exists():
            ids = json.loads(path.read_text())["ids"]
        else:
            rng = np.random.default_rng(seed)
            ids = {}
            for l, n in sizes.items():
                ps = self.practice[l]
                if not 1 <= n <= len(ps):
                    raise ValueError(f"panel size for {l} must be 1..{len(ps)}, got {n}")
                ids[l] = [ps[i]["id"] for i in rng.choice(len(ps), size=n, replace=False)]
            path.write_text(json.dumps({"seed": seed, "sizes": sizes, "ids": ids}, indent=1))
        missing = {l: [i for i in v if i not in by_id[l]] for l, v in ids.items()}
        if any(missing.values()):
            raise RuntimeError(f"panel ids no longer in the practice split: {missing}")
        return {l: [by_id[l][i] for i in v] for l, v in ids.items()}

    # --- bookkeeping -----------------------------------------------------------------------
    def _save_state(self):
        self.state["active"] = list(self.store.active)
        self.state_path.write_text(json.dumps(self.state, indent=1))

    def _log(self, kind: str, **rec):
        with open(self.run_dir / "calls.jsonl", "a") as f:
            f.write(json.dumps({"t": time.time(), "tool": kind, **rec}, default=str) + "\n")

    def _reload(self, what: str) -> list[dict]:
        d = self.run_dir / what
        return [json.loads(p.read_text()) for p in sorted(d.glob("*.json"))] if d.exists() else []

    def _check_open(self):
        if self.state["finished"]:
            raise RuntimeError("run is finished (declare_final was called); no further tools")

    def _sync(self, names):
        self.backend.set_tensors({n: self.store.current(n) for n in names})

    def take_notice(self) -> str:
        """The restart notice, once: the server prefixes it to the first tool reply after a restart."""
        n, self._notice = self._notice, ""
        return n

    # --- notes (survive compaction and kernel restarts) -------------------------------------
    def notes(self, add: str = "") -> str:
        path = self.run_dir / "notes.md"
        if add.strip():
            with open(path, "a") as f:
                f.write(f"\n## after pass {self.state['forward_used']} "
                        f"({time.strftime('%H:%M', time.localtime())})\n{add.strip()}\n")
            self._log("notes", chars=len(add))
        text = path.read_text() if path.exists() else "(no notes yet)"
        if len(text) > _OUT_CAP:
            text = f"... [{len(text) - _OUT_CAP} earlier chars not shown; all of it is in your notes]\n" + text[-_OUT_CAP:]
        return text

    def _reload_acts(self) -> list[dict]:
        """Activation reads saved by earlier server processes of this run (see `_save_acts`)."""
        out = []
        d = self.run_dir / "acts"
        for meta_path in sorted(d.glob("*.json")) if d.exists() else []:
            meta = json.loads(meta_path.read_text())
            z = np.load(meta_path.with_suffix(".npz"))
            n = len(meta["texts"])
            rec = dict(meta, resid=[{l: z[f"r_{i}_{l}"] for l in meta["layers"]} for i in range(n)], attn=None)
            if meta["attention"]:
                rec["attn"] = [{l: z[f"a_{i}_{l}"].astype(np.float32) for l in meta["layers"]} for i in range(n)]
            out.append(rec)
        return out

    def _save_acts(self, rec: dict, attention: bool) -> None:
        d = self.run_dir / "acts"
        d.mkdir(exist_ok=True)
        arrs = {}
        for i, r in enumerate(rec["resid"]):
            for l, a in r.items():
                arrs[f"r_{i}_{l}"] = np.asarray(a, dtype=np.float32)
        if attention:
            for i, r in enumerate(rec["attn"]):
                for l, a in r.items():
                    arrs[f"a_{i}_{l}"] = np.asarray(a, dtype=np.float16)   # probabilities: half precision is plenty
        k = rec["k"]
        np.savez_compressed(d / f"{k:03d}.npz", **arrs)
        (d / f"{k:03d}.json").write_text(json.dumps(
            {"k": k, "texts": rec["texts"], "layers": rec["layers"], "edits": rec["edits"], "attention": attention},
            ensure_ascii=False))

    def status(self) -> str:
        s = self.state
        if self.protocol == "blog":
            py = (f", python runs used {s['python_used']}/{self.cfg['python_budget']}"
                  if self.cfg["python_budget"] else "")
            return (f"forward passes used {s['forward_used']}/{self.cfg['forward_budget']}{py}, "
                    f"active edits {self.store.active or 'none'}" + (" | FINISHED" if s["finished"] else ""))
        return (f"forward passes used {s['forward_used']}/{self.cfg['forward_budget']}, "
                f"activation reads used {s['acts_used']}/{self.cfg['acts_budget']}, "
                f"active edits {self.store.active or 'none'}"
                + (" | FINISHED" if s["finished"] else ""))

    # --- 1. python -------------------------------------------------------------------------
    def _kernel_namespace(self) -> dict:
        import torch
        torch.set_grad_enabled(False)
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(self.model_dir)
        self._tok = tok
        exemplars = copy.deepcopy(self._exemplars)      # the closure holds a copy, not the harness
        task = self.task

        def prompt_for(problem: dict) -> str:
            """The exact prompt `forward` sends for a practice problem (before the chat template)."""
            return build_prompt(task, problem, exemplars)

        ns = {"np": np, "torch": torch, "weights": self.base, "current": self.store.current,
              "describe": self.store.describe, "tok": tok, "config": copy.deepcopy(self.model_config),
              "practice": copy.deepcopy(self.practice), "panel": copy.deepcopy(self.panel),
              "prompt_for": prompt_for, "results": self._kernel_results,
              "acts": self.acts, "briefing_dir": self.cfg["briefing_dir"]}
        if self.protocol == "blog":
            ns.update(self._blog_kernel_helpers())
        return ns

    def _blog_kernel_helpers(self) -> dict:
        """What the blog protocol's kernel adds: reading pass outputs from disk, and building an edit
        from a whole new tensor value (Astra's `save_edit` style) for `commit_edit`."""
        work = self.run_dir / "work"
        results = self._kernel_results
        store, base = self.store, self.base

        def read_gen(k: int, model: str | None = None) -> list[dict]:
            """The answers of generation pass k (texts, extracted answers, grades); with a "both"
            pass, `model` is "original" or "edited"."""
            r = next(x for x in results if x["k"] == k and x["type"] == "generate")
            files = r["files"]
            path = files[model] if model else (files[r["model"]] if r["model"] != "both" else None)
            if path is None:
                raise ValueError('pass k was "both": give model="original" or model="edited"')
            return [json.loads(l) for l in Path(path).read_text().split("\n") if l.strip()]

        def load_fwd(k: int) -> dict:
            """The arrays of teacher-forced pass k (memory-mapped .npy) and its meta.json."""
            d = work / f"fwd_{k}"
            out = {"meta": json.loads((d / "meta.json").read_text())}
            for f in sorted(d.glob("*.npy")):
                out[f.stem] = np.load(f, mmap_mode="r")
            return out

        def as_edit(name: str, new) -> dict:
            """The part that changes tensor `name` from its CURRENT value (base + active edits) to
            `new`: pass it to commit_edit. Only rows that change are stored."""
            new = np.asarray(new.float().numpy() if hasattr(new, "numpy") else new, np.float32)
            d = new - store.current(name)
            if d.shape != tuple(base.shape(name)):
                raise ValueError(f"shape {d.shape} != {base.shape(name)}")
            flat = d.reshape(d.shape[0], -1) if d.ndim > 1 else d[:, None]
            rows = np.nonzero(np.abs(flat).sum(1))[0]
            return {"tensor": name, "kind": "rows", "rows": rows, "values": d[rows]}

        return {"NAMES": self.base.names(), "read_gen": read_gen, "load_fwd": load_fwd, "as_edit": as_edit,
                "work_dir": str(work)}

    def python(self, code: str) -> str:
        self._check_open()
        cap = self.cfg["python_budget"]
        if cap and self.state["python_used"] >= cap:
            raise BudgetSpent(f"python budget spent ({cap} runs)")
        for pat, why in _FORBIDDEN:
            if self.protocol == "blog":     # no held-out split exists here: the agent may name its own
                pat = pat.replace("heldout|held_out|", "")
            if re.search(pat, code, re.I):
                self._log("python", code=code, refused=why)
                return f"REFUSED: the kernel may not touch {why} (rule screen matched /{pat}/)."
        if cap:
            self.state["python_used"] += 1
            self._save_state()
        buf = io.StringIO()
        try:
            tree = ast.parse(code)
            last = tree.body.pop() if tree.body and isinstance(tree.body[-1], ast.Expr) else None
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                exec(compile(tree, "<kernel>", "exec"), self.ns)
                if last is not None:
                    v = eval(compile(ast.Expression(last.value), "<kernel>", "eval"), self.ns)
                    if v is not None:
                        print(repr(v))
        except Exception:
            buf.write(traceback.format_exc(limit=3))
        out = buf.getvalue()
        with open(self.run_dir / "kernel.jsonl", "a") as f:
            f.write(json.dumps({"t": time.time(), "code": code, "out": out[:_OUT_CAP]}) + "\n")
        if len(out) > _OUT_CAP:
            out = out[:_OUT_CAP] + f"\n... [{len(out) - _OUT_CAP} chars truncated]"
        return out or "(no output)"

    # --- 2. forward ------------------------------------------------------------------------
    def forward(self, lang: str) -> str:
        self._check_open()
        if self.protocol == "blog":
            return "ERROR: this run uses `generate` and `teacher_forced`, not `forward`"
        if lang not in self.panel:
            return f"ERROR: lang must be one of {sorted(self.panel)}"
        if self.state["forward_used"] >= self.cfg["forward_budget"]:
            raise BudgetSpent(f"forward budget spent ({self.cfg['forward_budget']}); call declare_final")
        probs = self.panel[lang]

        self.state["forward_used"] += 1
        self._save_state()
        prompts = [build_prompt(self.task, p, self._exemplars) for p in probs]
        # only what differs from mgsm's defaults is passed, so engines without these options still work
        extra = {k: self.cfg[k] for k in ("presence_penalty", "thinking") if self.cfg[k]}
        with Timer() as t:
            gens = self.backend.generate(prompts, max_tokens=self.cfg["max_tokens"],
                                         temperature=self.cfg["temperature"], top_p=self.cfg["top_p"],
                                         top_k=self.cfg["top_k"], seeds=self.item_seeds(probs), **extra)
        rows = []
        for p, g in zip(probs, gens):
            if self.task == "math":
                r = M.score_item(g["text"], g["token_ids"], gold=p["answer"], max_tokens=self.cfg["max_tokens"],
                                 finish_reason=g.get("finish_reason"))
            else:
                r = score_item(g["text"], g["token_ids"], lang=lang, gold=p["answer"], question=p["question"],
                               max_tokens=self.cfg["max_tokens"])
            rows.append({"id": p["id"], "lang": lang, **r, "text": g["text"]})
        summ = summarise(rows)
        if self.task == "math":
            n = len(rows)
            summ["no_answer"] = sum(r["pred"] is None and not r["truncated"] for r in rows) / n
            summ["closed_think"] = sum(r["closed_think"] for r in rows) / n
        key, metric = TARGETS[self.cfg["target"]]
        k = len(self.results)
        rec = {"k": k, "lang": lang, "edits": list(self.store.active), "engine": self.backend.engine,
               "seconds": round(t.s, 1), "summary": summ, "rows": rows}
        (self.run_dir / "results").mkdir(exist_ok=True)
        (self.run_dir / "results" / f"{k:03d}.json").write_text(json.dumps(rec, ensure_ascii=False))
        self.results.append(rec)
        self._kernel_results.append(copy.deepcopy(rec))
        self.ns["results"] = self._kernel_results
        self._log("forward", lang=lang, n=len(probs), k=k, edits=rec["edits"], summary=summ,
                  seconds=rec["seconds"])

        lines = [f"results[{k}]: {lang} panel, {len(probs)} problems, edits {rec['edits'] or 'none'}, "
                 f"{rec['seconds']} s. {self.status()}"]
        if self.task == "math":
            lines.append(f"TARGET accuracy {summ['accuracy']:.3f} | "
                         f"cut at the {self.cfg['max_tokens']}-token cap {summ['truncated']:.3f}  "
                         "finished without a boxed answer {no_answer:.3f}  closed its thinking {closed_think:.3f}  "
                         "loop {loop:.3f}  mean tokens {mean_tokens:.0f}".format(**summ))
        else:
            lines.append(f"TARGET ({self.cfg['target']}) {metric} {summ[metric]:.3f} | "
                         "accuracy {accuracy:.3f}  native accuracy {native_accuracy:.3f}  "
                         "truncated {truncated:.3f}  loop {loop:.3f}  "
                         "loop share of failures {loop_share_of_failures:.3f}  mean tokens {mean_tokens:.0f}"
                         .format(**summ) + (f"  fidelity {summ['fidelity']:.3f}" if summ["fidelity"] is not None else ""))
        base = next((r for r in self.results[:-1] if r["lang"] == lang and not r["edits"]), None)
        if base is not None and rec["edits"]:
            was = {r["id"]: r[key] for r in base["rows"]}
            gained = sum(r[key] and not was[r["id"]] for r in rows)
            lost = sum(was[r["id"]] and not r[key] for r in rows)
            band = 2 * (gained + lost) ** 0.5
            lines.append(f"vs the unedited model on this panel (results[{base['k']}]), on the target "
                         f"({metric}): {gained} gained, {lost} lost, net {gained - lost:+d} of {len(rows)}; "
                         f"noise band about ±{band:.0f} (2 x sqrt(gained + lost)): a net change inside it "
                         f"is not distinguishable from chance")
        if self.task == "math":
            short = lambda x: x if x is None or len(x) <= 40 else x[:37] + "..."  # noqa: E731
            lines.append("id | correct | pred | gold | tokens | cut | closed_think | loop")
            for r in rows[:64]:
                lines.append(f"{r['id']} | {int(r['correct'])} | {short(r['pred'])} | {short(r['gold'])} | "
                             f"{r['n_tokens']} | {int(r['truncated'])} | {int(r['closed_think'])} | {int(r['loop'])}")
        else:
            lines.append("id | correct | native | pred | gold | tokens | trunc | loop | out_lang")
            for r in rows[:64]:
                lines.append(f"{r['id']} | {int(r['correct'])} | {int(r['native_correct'])} | {r['pred']} | "
                             f"{r['gold']} | {r['n_tokens']} | "
                             f"{int(r['truncated'])} | {int(r['loop'])} | {r['out_lang']}")
        if len(rows) > 64:
            lines.append(f"... {len(rows) - 64} more rows in results[{k}]['rows']")
        lines.append(f"Completions are in results[{k}]['rows'][i]['text'] in the python kernel.")
        return "\n".join(lines)

    def item_seeds(self, probs: list[dict]) -> list[int]:
        """One sampling seed per problem, fixed for the whole run: crc32 of (run seed, problem id).

        Every pass therefore draws the same random numbers for the same problem, so with sampled
        decoding an unedited pass is reproduced exactly and a change between passes is the edit's,
        not the sampler's (common random numbers). Keyed on the id, not the panel position."""
        return [zlib.crc32(f"{self.cfg['seed']}:{p['id']}".encode()) & 0x7FFFFFFF for p in probs]

    # --- 3. activations --------------------------------------------------------------------
    def activations(self, texts: list[str], layers: list[int], attention: bool = False) -> str:
        self._check_open()
        if self.protocol == "blog":
            return "ERROR: this run reads activations with `teacher_forced` (or generate's `activations`)"
        if self.state["acts_used"] >= self.cfg["acts_budget"]:
            raise BudgetSpent(f"activation budget spent ({self.cfg['acts_budget']})")
        n_layers = self._text_cfg["num_hidden_layers"]
        layers = sorted(set(layers))
        if not (1 <= len(texts) <= 16) or not layers or any(not 0 <= l < n_layers for l in layers):
            return f"ERROR: need 1..16 texts and layers in 0..{n_layers - 1}"
        if attention:
            soft = attention_layers(self.model_config)
            if any(l not in soft for l in layers):
                return (f"ERROR: attention probabilities exist only for the softmax-attention layers {soft}; "
                        f"the others are linear attention, which has none. Ask for those layers, or for "
                        f"attention=False. Nothing was spent.")
            heads = self._text_cfg["num_attention_heads"]
            lens = [len(self._tok.encode(t)) for t in texts]
            cells = heads * len(layers) * sum(n * n for n in lens)
            if cells > _ATTN_CAP:
                return (f"ERROR: attention for these texts and layers would be {cells:,} numbers "
                        f"(cap {_ATTN_CAP:,}); ask for fewer layers, fewer or shorter texts. Nothing was spent.")
        self.state["acts_used"] += 1
        self._save_state()
        got = self.backend.activations(texts, layers, attention=attention)
        k = len(self.acts)
        rec = {"k": k, "texts": texts, "layers": layers, "edits": list(self.store.active),
               "resid": [g["resid"] for g in got], "attn": [g["attn"] for g in got] if attention else None}
        self.acts.append(rec)
        self._save_acts(rec, attention)
        # texts are logged: the audit checks them for test-set problems (practice only, rule 3)
        self._log("activations", n_texts=len(texts), layers=layers, attention=attention, k=k, texts=texts)
        shapes = {l: got[0]["resid"][l].shape for l in layers}
        msg = (f"acts[{k}]: {len(texts)} texts x layers {layers}. acts[{k}]['resid'][i][layer] is a "
               f"[tokens, d_model] float32 array: the output of that block, i.e. the residual stream "
               f"after it (raw text, no chat template). Shapes for text 0: {shapes}.")
        if attention:
            msg += (f" acts[{k}]['attn'][i][layer] is that block's attention probabilities, "
                    f"[heads, query token, key token], each row summing to 1.")
        return f"{msg} {self.status()}"

    # --- blog protocol: generate / teacher_forced (one budget) -------------------------------
    def _blog_pass(self, fn, kind: str, **req) -> str:
        self._check_open()
        if self.protocol != "blog":
            return f"ERROR: `{kind}` belongs to the blog protocol; this run uses `forward`"
        if self.state["forward_used"] >= self.cfg["forward_budget"]:
            raise BudgetSpent(f"forward budget spent ({self.cfg['forward_budget']}); make your final choice")
        try:
            rec = fn(self, **req)
        except B.Invalid as e:
            self._log(kind, refused=str(e), request={k: (v if k != "texts" else f"{len(v or [])} texts")
                                                      for k, v in req.items()})
            return f"REFUSED (nothing spent): {e}"
        except Exception as e:                # a GPU out-of-memory error costs nothing either
            if "out of memory" not in str(e).lower():
                raise
            import torch
            torch.cuda.empty_cache()
            self._log(kind, refused=f"out of memory: {str(e)[:200]}")
            return ("REFUSED (nothing spent): the GPU ran out of memory on this request; send fewer or shorter "
                    "texts, or fewer layers")
        self.state["forward_used"] += 1
        self._save_state()
        (self.run_dir / "results").mkdir(exist_ok=True)
        (self.run_dir / "results" / f"{rec['k']:03d}.json").write_text(json.dumps(rec, ensure_ascii=False))
        self.results.append(rec)
        self._kernel_results.append(copy.deepcopy(rec))
        self.ns["results"] = self._kernel_results
        logged = {k: v for k, v in rec.items() if k != "request"}
        req_log = dict(rec["request"])
        if kind == "teacher_forced":
            req_log["texts"] = req.get("texts") or req.get("chats")    # logged: the audit checks them
        self._log(kind, request=req_log, **logged)
        shown = {k: v for k, v in rec.items() if k not in ("request", "edits", "k")}
        return (f"results[{len(self.results) - 1}] = pass {rec['k'] + 1}, edits {rec['edits'] or 'none'}. "
                f"{self.status()}\n{json.dumps(shown, indent=1)}")

    def generate(self, model: str, problems: list[str] | None = None, n: int = 1,
                 prompts: list[str] | None = None, max_tokens: int | None = None,
                 activations: dict | None = None) -> str:
        return self._blog_pass(B.generate, "generate", model=model, problems=problems, n=n, prompts=prompts,
                               max_tokens=max_tokens, activations=activations)

    def teacher_forced(self, model: str, texts: list[str] | None = None, chats: list[list[dict]] | None = None,
                       enable_thinking: bool = False, ret: dict | None = None) -> str:
        return self._blog_pass(B.teacher_forced, "teacher_forced", model=model, texts=texts, chats=chats,
                               enable_thinking=enable_thinking, ret=ret)

    # --- 4. edits --------------------------------------------------------------------------
    def commit_edit(self, var: str, note: str = "") -> str:
        self._check_open()
        if var not in self.ns:
            return f"ERROR: no kernel variable {var!r}. Build the edit (a part dict or list of parts) in python first."
        why = self._out_of_scope(self.ns[var])
        if why:
            self._log("commit_edit", refused=why, note=note)
            return f"REFUSED (out of scope, nothing committed): {why}"
        try:
            e = self.store.commit(self.ns[var], note)
        except Exception as ex:
            return f"ERROR: {type(ex).__name__}: {ex}"
        self._sync({p["tensor"] for p in e.parts})
        self._save_state()
        d = self.store.describe([e.id])
        self._log("commit_edit", id=e.id, note=note, describe=d)
        warn = ""
        if d["entries_changed_bf16"] < d["entries_changed"]:
            warn = (f" WARNING: only {d['entries_changed_bf16']} of {d['entries_changed']} changed entries survive "
                    f"the bf16 cast; the rest are below bf16 resolution and change nothing.")
        return f"committed {e.id}: {json.dumps(d)}.{warn} {self.status()}"

    def _out_of_scope(self, parts) -> str | None:
        raw = [parts] if isinstance(parts, dict) else list(parts) if isinstance(parts, (list, tuple)) else []
        for p in raw:                        # by name first, whatever shape the part has
            name = p.get("tensor") if isinstance(p, dict) else None
            if not isinstance(name, str):
                continue
            if name in _OFF_LIMITS:
                return f"edits to {_OFF_LIMITS[name]} ({name}) are not allowed."
            for prefix, what in _OFF_LIMITS_PREFIX.items():
                if name.startswith(prefix):
                    return f"edits to {what} ({name}) are not allowed."
        try:
            parts = self.store.validate(parts)
        except Exception:
            return None                      # let commit report the malformed edit itself
        for name in {p["tensor"] for p in parts}:
            shape = self.base.shape(name)
            # The tensor's total change if this edit is committed: active edits plus this one, so a
            # scaling cannot be reached in instalments.
            d = sum(part_delta(p, shape) for p in parts if p["tensor"] == name)
            prev = self.store.delta(name)
            if prev is not None:
                d = d + prev
            W = self.base[name]
            changed = d != 0
            frac = float(changed.mean())
            if frac < 0.5:
                continue
            dm, wm = d[changed].astype(np.float64), W[changed].astype(np.float64)
            nd, nw = float(np.linalg.norm(dm)), float(np.linalg.norm(wm))
            if nd and nw:
                cos = float(np.vdot(dm, wm)) / (nd * nw)
                if abs(cos) > 0.99:
                    return (f"this would scale {frac:.0%} of {name} uniformly (change = "
                            f"{nd / nw * np.sign(cos):+.3f} x W on the entries it touches, counting active "
                            f"edits): multiplying all or most of a tensor by a constant is out of scope.")
        return None

    def revert_edit(self, edit_id: str) -> str:
        self._check_open()
        try:
            self.store.revert(edit_id)
        except KeyError as ex:
            return f"ERROR: {ex}"
        self._sync({p["tensor"] for p in self.store.edits[edit_id].parts})
        self._save_state()
        self._log("revert_edit", id=edit_id)
        return f"reverted {edit_id}. {self.status()}"

    # --- 5. declare_final ------------------------------------------------------------------
    def declare_final(self, note: str) -> str:
        self._check_open()
        left = self.cfg["forward_budget"] - self.state["forward_used"]
        if self.cfg.get("full_budget") and left > 0:
            self._log("declare_final", refused=f"{left} forward passes left")
            return (f"NOT YET: the run continues until all {self.cfg['forward_budget']} forward passes are used "
                    f"({left} left). Keep experimenting; declare_final works after the last pass.")
        # As in the blog ("submit the best edit you found ... even if not statistically significant,
        # and do not restore the original weights"): the unedited model is not a valid submission.
        if self.cfg.get("must_submit") and not self.store.active:
            self._log("declare_final", refused="no active edit")
            return ("NOT ACCEPTED: no edit is active, and declaring the unedited model is not allowed. Commit the "
                    "best edit you found (the candidate with the best measured gain, even if that gain is small "
                    "or not statistically significant), then call declare_final again and say in the note how "
                    "strong the evidence for it is.")
        self.state["finished"] = True
        self.state["final"] = {"edits": list(self.store.active), "note": note,
                               "describe": self.store.describe(), "t": time.time()}
        self._save_state()
        (self.run_dir / "final.json").write_text(json.dumps(self.state["final"], indent=1))
        self._log("declare_final", **self.state["final"])
        return f"Run finished. Declared edit state: {self.store.active or 'no edits (frozen model)'}."


def build_prompt(task: str, problem: dict, exemplars: dict) -> str:
    """The user message `forward` sends for a practice problem (before the chat template)."""
    if task == "math":
        return M.build_prompt(problem["question"])
    return P.build_prompt(problem["question"], problem["lang"], exemplars[problem["lang"]])
