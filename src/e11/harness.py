"""The agent's tool surface, as a plain class (the MCP server in `server.py` is a thin wrapper).

Tools (the only things the agent can do):

1. `python(code)`         persistent kernel: weights (read-only), tokenizer, practice problems,
                          results of earlier forward passes. Reading and analysis only.
2. `forward(lang, ...)`   run the *current edited* model on practice problems. Budgeted.
3. `activations(...)`     residual-stream reads on texts the agent writes. Separately budgeted.
4. `commit_edit(var)` /   apply / undo an additive delta built in the kernel; every edit is a file.
   `revert_edit(id)`
5. `declare_final(note)`  end the run; the active edit state is the run's result.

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
import io
import json
import re
import time
import traceback
from pathlib import Path

import numpy as np

from . import practice as P
from .backends import Timer, make_backend, resolve_model_dir
from .edits import BaseWeights, EditStore
from .scoring import score_item, summarise

_FORBIDDEN = [
    (r"\.backward\s*\(|torch\.autograd|requires_grad_?\s*\(\s*True|set_grad_enabled\s*\(\s*True|"
     r"enable_grad|torch\.func|functorch|jax", "gradients"),
    (r"torch\.optim|optax|scipy\.optimize", "optimisers"),
    (r"heldout|held_out|mgsm|juletxara|data/benchmarks|MGSM8KInstruct", "held-out / test data"),
    (r"subprocess|os\.system|os\.popen|pty\.|socket|requests|urllib|http\.client|httpx", "processes / network"),
    (r"mlx|vllm|AutoModel|from_pretrained", "running the model outside forward/activations"),
]
_OUT_CAP = 20_000


class BudgetSpent(RuntimeError):
    pass


class Harness:
    def __init__(self, run_dir: str | Path, *, model: str, engine: str, langs: list[str],
                 forward_budget: int = 50, acts_budget: int = 20, max_n: int = 512,
                 max_tokens: int = 4096, temperature: float = 0.0, seed: int = 0,
                 briefing_dir: str | None = None, backend=None, backend_kw: dict | None = None):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.model_dir = resolve_model_dir(model)
        self.cfg = {"model": model, "engine": engine, "langs": langs, "forward_budget": forward_budget,
                    "acts_budget": acts_budget, "max_n": max_n, "max_tokens": max_tokens,
                    "temperature": temperature, "seed": seed, "briefing_dir": briefing_dir}
        cfg_path = self.run_dir / "config.json"
        if cfg_path.exists():
            old = json.loads(cfg_path.read_text())
            if old != self.cfg:
                raise RuntimeError(f"run dir was created with a different config: {old}")
        cfg_path.write_text(json.dumps(self.cfg, indent=1))

        self.state_path = self.run_dir / "state.json"
        self.state = (json.loads(self.state_path.read_text()) if self.state_path.exists() else
                      {"forward_used": 0, "acts_used": 0, "active": [], "finished": False, "final": None})

        self.base = BaseWeights(self.model_dir)
        self.store = EditStore(self.base, self.run_dir)
        self.store.active = list(self.state["active"])

        self.backend = backend or make_backend(engine, self.model_dir, **(backend_kw or {}))
        if self.store.active:  # resume: push the persisted edit state into the fresh engine
            self._sync(self.store.touched())

        self.practice = {l: P.load("practice", l) for l in langs}
        rng = np.random.default_rng(seed)
        self._order = {l: [ps[i] for i in rng.permutation(len(ps))] for l, ps in self.practice.items()}
        self._by_id = {l: {p["id"]: p for p in ps} for l, ps in self.practice.items()}
        self._exemplars = {l: P.mgsm_exemplars(l) for l in langs}
        self.results: list[dict] = self._reload("results")
        self.acts: list[dict] = []
        self.ns = self._kernel_namespace()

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

    def status(self) -> str:
        s = self.state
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
        config = json.loads((Path(self.model_dir) / "config.json").read_text())
        h = self

        def prompt_for(problem: dict) -> str:
            """The exact prompt `forward` sends for a practice problem (before the chat template)."""
            return P.build_prompt(problem["question"], problem["lang"], h._exemplars[problem["lang"]])

        return {"np": np, "torch": torch, "weights": self.base, "current": self.store.current,
                "describe": self.store.describe, "tok": tok, "config": config,
                "practice": self.practice, "prompt_for": prompt_for, "results": self.results,
                "acts": self.acts, "briefing_dir": self.cfg["briefing_dir"]}

    def python(self, code: str) -> str:
        self._check_open()
        for pat, why in _FORBIDDEN:
            if re.search(pat, code, re.I):
                self._log("python", code=code, refused=why)
                return f"REFUSED: the kernel may not touch {why} (rule screen matched /{pat}/)."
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
    def forward(self, lang: str, n: int | None = None, ids: list[str] | None = None,
                offset: int = 0) -> str:
        self._check_open()
        if lang not in self.practice:
            return f"ERROR: lang must be one of {sorted(self.practice)}"
        if self.state["forward_used"] >= self.cfg["forward_budget"]:
            raise BudgetSpent(f"forward budget spent ({self.cfg['forward_budget']}); call declare_final")
        if ids:
            unknown = [i for i in ids if i not in self._by_id[lang]]
            if unknown:
                return f"ERROR: not practice ids for {lang}: {unknown[:5]}"
            probs = [self._by_id[lang][i] for i in ids]
        else:
            n = n or 64
            probs = self._order[lang][offset:offset + n]
        if not probs or len(probs) > self.cfg["max_n"]:
            return f"ERROR: need 1..{self.cfg['max_n']} problems, got {len(probs)}"

        self.state["forward_used"] += 1
        self._save_state()
        prompts = [P.build_prompt(p["question"], lang, self._exemplars[lang]) for p in probs]
        with Timer() as t:
            gens = self.backend.generate(prompts, max_tokens=self.cfg["max_tokens"],
                                         temperature=self.cfg["temperature"], seed=self.cfg["seed"])
        rows = []
        for p, g in zip(probs, gens):
            r = score_item(g["text"], g["token_ids"], lang=lang, gold=p["answer"],
                           max_tokens=self.cfg["max_tokens"])
            rows.append({"id": p["id"], "lang": lang, **r, "text": g["text"]})
        summ = summarise(rows)
        k = len(self.results)
        rec = {"k": k, "lang": lang, "edits": list(self.store.active), "engine": self.backend.engine,
               "seconds": round(t.s, 1), "summary": summ, "rows": rows}
        (self.run_dir / "results").mkdir(exist_ok=True)
        (self.run_dir / "results" / f"{k:03d}.json").write_text(json.dumps(rec, ensure_ascii=False))
        self.results.append(rec)
        self._log("forward", lang=lang, n=len(probs), k=k, edits=rec["edits"], summary=summ,
                  seconds=rec["seconds"])

        lines = [f"results[{k}]: {lang}, {len(probs)} problems, edits {rec['edits'] or 'none'}, "
                 f"{rec['seconds']} s. {self.status()}",
                 "accuracy {accuracy:.3f}  truncated {truncated:.3f}  loop {loop:.3f}  "
                 "loop share of failures {loop_share_of_failures:.3f}  mean tokens {mean_tokens:.0f}"
                 .format(**summ) + (f"  fidelity {summ['fidelity']:.3f}" if summ["fidelity"] is not None else ""),
                 "id | correct | pred | gold | tokens | trunc | loop | out_lang"]
        for r in rows[:64]:
            lines.append(f"{r['id']} | {int(r['correct'])} | {r['pred']} | {r['gold']} | {r['n_tokens']} | "
                         f"{int(r['truncated'])} | {int(r['loop'])} | {r['out_lang']}")
        if len(rows) > 64:
            lines.append(f"... {len(rows) - 64} more rows in results[{k}]['rows']")
        lines.append(f"Completions are in results[{k}]['rows'][i]['text'] in the python kernel.")
        return "\n".join(lines)

    # --- 3. activations --------------------------------------------------------------------
    def activations(self, texts: list[str], layers: list[int]) -> str:
        self._check_open()
        if self.state["acts_used"] >= self.cfg["acts_budget"]:
            raise BudgetSpent(f"activation budget spent ({self.cfg['acts_budget']})")
        n_layers = self.ns["config"]["num_hidden_layers"]
        if not (1 <= len(texts) <= 16) or not layers or any(not 0 <= l < n_layers for l in layers):
            return f"ERROR: need 1..16 texts and layers in 0..{n_layers - 1}"
        self.state["acts_used"] += 1
        self._save_state()
        got = self.backend.activations(texts, sorted(set(layers)))
        k = len(self.acts)
        self.acts.append({"k": k, "texts": texts, "layers": sorted(set(layers)), "edits": list(self.store.active),
                          "resid": got})
        self._log("activations", n_texts=len(texts), layers=layers, k=k)
        shapes = {l: got[0][l].shape for l in sorted(set(layers))}
        return (f"acts[{k}]: {len(texts)} texts x layers {sorted(set(layers))}; acts[{k}]['resid'][i][layer] "
                f"is a [tokens, d_model] float32 array of the residual stream after that block "
                f"(raw text, no chat template). Shapes for text 0: {shapes}. {self.status()}")

    # --- 4. edits --------------------------------------------------------------------------
    def commit_edit(self, var: str, note: str = "") -> str:
        self._check_open()
        if var not in self.ns:
            return f"ERROR: no kernel variable {var!r}. Build the edit (a part dict or list of parts) in python first."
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
        self.state["finished"] = True
        self.state["final"] = {"edits": list(self.store.active), "note": note,
                               "describe": self.store.describe(), "t": time.time()}
        self._save_state()
        (self.run_dir / "final.json").write_text(json.dumps(self.state["final"], indent=1))
        self._log("declare_final", **self.state["final"])
        return f"Run finished. Declared edit state: {self.store.active or 'no edits (frozen model)'}."
