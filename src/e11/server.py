"""MCP server exposing the E11 tools to a Claude Code agent (stdio transport).

Launched by Claude Code from the run's `mcp.json` (written by `scripts/e11_run_agent.sh`):

    python -m e11.server --run-dir results/E11/<model_tag>/<run> --model Qwen/Qwen2.5-3B-Instruct \
        --engine mlx --langs bn --forward-budget 50

All logic lives in `harness.Harness`; this file only maps it onto MCP tools. Budgets and the
finished flag are enforced inside the harness and persisted in the run dir, so restarting the
server (e.g. when a Claude Code session is resumed after a usage limit) never resets them.
"""
from __future__ import annotations

import argparse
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
        try:
            return fn(*a, **kw)
        except BudgetSpent as e:
            return f"BUDGET SPENT: {e}"
        except RuntimeError as e:
            return f"ERROR: {e}"

    @srv.tool()
    def python(code: str) -> str:
        """Run Python in a persistent kernel (state survives between calls). For reading and
        analysis only: no gradients, optimisers, or running the model here.

        Preloaded: `np`, `torch` (gradients disabled); `weights` (read-only base checkpoint:
        `weights.names()`, `weights.shape(name)`, `weights[name]` -> float32 array, HF names and
        [out, in] shapes); `current(name)` (base + your active edits); `describe()` (size of the
        active edit state); `tok` (tokenizer); `config` (model config dict); `practice[lang]`
        (practice problems: id, question, answer); `prompt_for(problem)` (the exact prompt
        `forward` sends); `results` (every forward pass so far, with completions); `acts`
        (activation reads); `briefing_dir` (path to briefing files, or None).
        The last expression's value is printed, as in a REPL."""
        return guarded(h.python, code)

    @srv.tool()
    def forward(lang: str, n: int = 64, ids: list[str] | None = None, offset: int = 0) -> str:
        """Run the CURRENT edited model on practice problems in `lang` and score them. Costs one
        forward pass from your budget, whatever its size. Pick problems by `ids`, or take `n`
        problems starting at `offset` in a fixed shuffled order (the same n and offset always give
        the same problems, so before/after comparisons are paired). Returns accuracy, truncation,
        loop rate and output-language fidelity, plus a per-item table; full completions go to
        `results[k]` in the python kernel."""
        return guarded(h.forward, lang, n=n, ids=ids, offset=offset)

    @srv.tool()
    def activations(texts: list[str], layers: list[int]) -> str:
        """Read the residual stream of the CURRENT edited model after the given blocks, for up to
        16 texts you write (raw text, no chat template). Costs one read from a separate small
        budget. Arrays land in `acts[k]` in the python kernel."""
        return guarded(h.activations, texts, layers)

    @srv.tool()
    def commit_edit(var: str, note: str = "") -> str:
        """Apply the edit held in python-kernel variable `var` to the model. An edit is a part
        dict or a list of them, each an ADDITIVE delta on one tensor (HF name, HF shape):
          {"tensor": name, "kind": "lowrank", "U": [out, r], "V": [in, r]}      delta = U @ V.T
          {"tensor": name, "kind": "columns", "cols": [k], "values": [out, k]}  added to those columns
          {"tensor": name, "kind": "rows",    "rows": [k], "values": [k, in]}   added to those rows
          {"tensor": name, "kind": "sparse",  "index": [[i..], [j..]], "values": [n]}
        Returns the edit id and its size (entries changed, after bf16 too; rank; relative norm).
        Edits stack; undo one with `revert_edit`."""
        return guarded(h.commit_edit, var, note)

    @srv.tool()
    def revert_edit(edit_id: str) -> str:
        """Undo one committed edit (by id, e.g. "e003"), leaving the others in place."""
        return guarded(h.revert_edit, edit_id)

    @srv.tool()
    def declare_final(note: str) -> str:
        """End the run. The edits active right now ARE the run's result: nothing else is chosen
        afterwards. `note`: one paragraph on what the edit does and why you stand behind it.
        No tool works after this."""
        return guarded(h.declare_final, note)

    @srv.tool()
    def status() -> str:
        """Budget used, active edits, and whether the run is finished. Free."""
        return h.status()

    return srv


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--engine", choices=["mlx", "vllm"], required=True)
    ap.add_argument("--langs", required=True, help="comma-separated practice languages")
    ap.add_argument("--forward-budget", type=int, default=50)
    ap.add_argument("--acts-budget", type=int, default=20)
    ap.add_argument("--max-n", type=int, default=512)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--briefing-dir", default=None)
    ap.add_argument("--batch", type=int, default=None, help="MLX completion batch size")
    a = ap.parse_args(argv)
    kw = {"batch": a.batch} if (a.engine == "mlx" and a.batch) else {}
    h = Harness(a.run_dir, model=a.model, engine=a.engine, langs=a.langs.split(","),
                forward_budget=a.forward_budget, acts_budget=a.acts_budget, max_n=a.max_n,
                max_tokens=a.max_tokens, temperature=a.temperature, seed=a.seed,
                briefing_dir=a.briefing_dir, backend_kw=kw)
    build(h).run("stdio")


if __name__ == "__main__":
    main()
