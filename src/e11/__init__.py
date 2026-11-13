"""E11 — weight-space programming harness (`docs/experiments/E11_weight_space_programming.md`).

An agent (Claude, driven headless through Claude Code) edits a frozen model's weights through a
small tool surface served over MCP. The pieces, each usable on its own:

- `edits`     — base weights (lazy, read-only) plus an append-only log of additive deltas; any edit
                state is rebuilt from the base checkpoint and the log.
- `practice`  — the practice / held-out splits built from MathOctopus (translated GSM8K *train*),
                prompted exactly like the MGSM eval.
- `scoring`   — per-item correctness, truncation, loop flag and output language.
- `backends`  — the forward engine: MLX on Apple silicon, vLLM on a GPU box.
- `server`    — the MCP server: the agent's five tools, budgets enforced inside the tools.

Nothing in this package touches MGSM test. Test scoring is `scripts/e11_eval.py`, run by a person.
"""
