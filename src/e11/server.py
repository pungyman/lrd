"""MCP server exposing the E11 tools to a Claude Code agent (stdio transport).

Launched by Claude Code from the run's `mcp.json` (written by `scripts/e11_run_agent.sh`):

    python -m e11.server --run-dir results/E11/<model_tag>/<run> --model Qwen/Qwen2.5-3B-Instruct \
        --engine mlx --panel bn:128,en:64 --forward-budget 50

All logic lives in `harness.Harness`; this file only maps it onto MCP tools. Budgets and the
finished flag are enforced inside the harness and persisted in the run dir, so restarting the
server (e.g. when a Claude Code session is resumed after a usage limit) never resets them.
"""
from __future__ import annotations

import argparse
import contextlib
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mcp.server.mcpserver import MCPServer  # noqa: E402

from e11.harness import BudgetSpent, Harness  # noqa: E402


def build(h: Harness) -> MCPServer:
    srv = MCPServer("e11", instructions=(
        "Tools for editing a language model's weights directly. Read weights and results in "
        "`python`, test the current edited model with `forward`, change it with `commit_edit` / "
        "`revert_edit`, and end with `declare_final`. Budgets are enforced by the tools."))

    def guarded(fn, *a, **kw) -> str:
        notice = h.take_notice()
        try:
            return notice + fn(*a, **kw)
        except BudgetSpent as e:
            return f"{notice}BUDGET SPENT: {e}"
        except RuntimeError as e:
            return f"{notice}ERROR: {e}"

    @srv.tool()
    def python(code: str) -> str:
        """Run Python in a persistent kernel (state survives between calls). For reading and
        analysis only: no gradients, optimisers, or running the model here.

        Preloaded: `np`, `torch` (gradients disabled); `weights` (read-only base checkpoint:
        `weights.names()`, `weights.shape(name)`, `weights[name]` -> float32 array, HF names and
        [out, in] shapes); `current(name)` (base + your active edits); `describe()` (size of the
        active edit state); `tok` (tokenizer); `config` (model config dict); `practice[lang]`
        (practice problems: id, question, answer); `prompt_for(problem)` (the exact prompt
        `forward` sends); `panel[lang]` (the fixed problems every `forward` pass scores);
        `results` (every forward pass so far, with completions); `acts`
        (activation reads); `briefing_dir` (path to briefing files, or None).
        The last expression's value is printed, as in a REPL."""
        return guarded(h.python, code)

    @srv.tool()
    def forward(lang: str) -> str:
        """Run the CURRENT edited model on this run's fixed panel of practice problems in `lang`
        (a language code, or a problem pool such as "math" / "gsm8k" on the math task) and score it. Costs one forward pass. The panel is the same problems on every pass, and
        each problem is sampled with the same random seed every time, so a change between passes
        comes from your edits; once an unedited pass exists, the result also reports how many
        problems your current edit gained and lost against it on the target metric. Returns the
        target metric, accuracy (correct in any language), native accuracy (correct and written in
        the question's language), truncation, loop rate and output-language fidelity, plus a
        per-item table; full completions
        go to `results[k]` and the panel's problems are `panel[lang]` in the python kernel."""
        return guarded(h.forward, lang)

    @srv.tool()
    def activations(texts: list[str], layers: list[int], attention: bool = False) -> str:
        """Read the CURRENT edited model's internals on up to 16 texts you write (raw text, no chat
        template): the residual stream after each given block, and with `attention=True` also each
        block's attention probabilities [heads, query, key]. Costs one read from a separate budget.
        Arrays land in `acts[k]` in the python kernel."""
        return guarded(h.activations, texts, layers, attention=attention)

    @srv.tool()
    def commit_edit(var: str, note: str = "") -> str:
        """Apply the edit held in python-kernel variable `var` to the model. An edit is a part
        dict or a list of them, each an ADDITIVE delta on one tensor (HF name, HF shape):
          {"tensor": name, "kind": "lowrank", "U": [out, r], "V": [in, r]}      delta = U @ V.T
          {"tensor": name, "kind": "columns", "cols": [k], "values": [out, k]}  added to those columns
          {"tensor": name, "kind": "rows",    "rows": [k], "values": [k, in]}   added to those rows
          {"tensor": name, "kind": "sparse",  "index": [[i..], [j..]], "values": [n]}
        Returns the edit id and its size (entries changed, after bf16 too; rank; relative norm).
        Edits stack; undo one with `revert_edit`. Refused: edits to the final norm, the input
        embedding or the output layer, and edits that multiply a whole tensor by a constant."""
        return guarded(h.commit_edit, var, note)

    @srv.tool()
    def revert_edit(edit_id: str) -> str:
        """Undo one committed edit (by id, e.g. "e003"), leaving the others in place."""
        return guarded(h.revert_edit, edit_id)

    @srv.tool()
    def declare_final(note: str) -> str:
        """End the run. Available only once every forward pass has been used. The edits active
        then ARE the run's result: nothing else is chosen afterwards. `note`: one paragraph on what
        the edit does and why you stand behind it. No tool works after this."""
        return guarded(h.declare_final, note)

    @srv.tool()
    def notes(add: str = "") -> str:
        """Your lab notebook, kept on disk: it survives conversation compaction and kernel restarts
        (your python variables do not). With `add`, appends it under a heading with the current
        pass count; always returns the notebook. Keep it current: hypotheses, what each pass
        showed, decisions and why, and how to rebuild your key python objects. Free."""
        return guarded(h.notes, add)

    @srv.tool()
    def status() -> str:
        """Budget used, active edits, and whether the run is finished. Free."""
        return h.take_notice() + h.status()

    return srv


def parse_panel(spec: str) -> dict[str, int]:
    """'bn:128,en:64' -> {'bn': 128, 'en': 64}, order kept (the first language is the target)."""
    out = {}
    for part in spec.split(","):
        lang, n = part.split(":")
        out[lang.strip()] = int(n)
    return out


@contextlib.contextmanager
def stdout_to_stderr():
    """Point fd 1 at stderr while the model loads. stdout is the MCP channel to Claude Code, and
    vLLM (and some C extensions) log to it during start-up; one stray line there broke the channel
    on Neysa. Once serving starts, `mcp.server.stdio.stdio_server` does the same diversion itself."""
    sys.stdout.flush()
    saved = os.dup(1)
    os.dup2(2, 1)
    try:
        yield
    finally:
        sys.stdout.flush()
        os.dup2(saved, 1)
        os.close(saved)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--engine", choices=["mlx", "vllm"], required=True)
    ap.add_argument("--panel", required=True, help="fixed panel sizes, e.g. bn:128,en:64 (first = target)")
    ap.add_argument("--forward-budget", type=int, default=50)
    ap.add_argument("--acts-budget", type=int, default=50)
    ap.add_argument("--task", choices=["mgsm", "math"], default="mgsm",
                    help="mgsm: few-shot word problems in one language; math: the blog's MATH/GSM8K protocol")
    # decoding: the task's preset (harness.TASKS) unless given
    ap.add_argument("--max-tokens", type=int, default=None)
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--top-p", type=float, default=None)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--presence-penalty", type=float, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--target", choices=["R", "N"], default="R",
                    help="R: correct in any language; N: correct and in the question's language")
    ap.add_argument("--gpu-mem", type=float, default=None, help="vLLM gpu_memory_utilization")
    ap.add_argument("--allow-early-finish", action="store_true",
                    help="let declare_final end the run before the forward budget is spent (default: no)")
    ap.add_argument("--briefing-dir", default=None)
    ap.add_argument("--batch", type=int, default=None, help="MLX completion batch size")
    a = ap.parse_args(argv)
    kw = {"batch": a.batch} if (a.engine == "mlx" and a.batch) else {}
    if a.engine == "vllm" and a.gpu_mem:
        kw["gpu_memory_utilization"] = a.gpu_mem
    with stdout_to_stderr():
        h = Harness(a.run_dir, model=a.model, engine=a.engine, panel=parse_panel(a.panel),
                    forward_budget=a.forward_budget, acts_budget=a.acts_budget, task=a.task,
                    max_tokens=a.max_tokens, temperature=a.temperature, top_p=a.top_p, top_k=a.top_k,
                    presence_penalty=a.presence_penalty,
                    seed=a.seed, target=a.target, full_budget=not a.allow_early_finish,
                    briefing_dir=a.briefing_dir, backend_kw=kw)
    build(h).run("stdio")


if __name__ == "__main__":
    main()
