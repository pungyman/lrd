"""Close an E11 run that stopped without `declare_final`: its last committed state becomes its result.

    python scripts/e11_close_run.py results/E11/<model_tag>/<run>

This is the rule fixed before any run (E11 doc, tool 5): no other checkpoint is ever chosen. The
closure is marked `declared_by: harness` so it is visible in every table built from the run.
"""
import json
import sys
import time
from pathlib import Path

run = Path(sys.argv[1])
state = json.loads((run / "state.json").read_text())
if state.get("finished"):
    sys.exit(f"already finished: {state['final']}")
state["finished"] = True
state["final"] = {"edits": state["active"], "declared_by": "harness", "t": time.time(),
                  "note": "[harness] run ended without declare_final; last committed state used"}
(run / "state.json").write_text(json.dumps(state, indent=1))
(run / "final.json").write_text(json.dumps(state["final"], indent=1))
with open(run / "calls.jsonl", "a") as f:
    f.write(json.dumps({"t": time.time(), "tool": "declare_final", **state["final"]}) + "\n")
print(f"closed {run}: edits {state['active'] or 'none'}")
