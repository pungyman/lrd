"""E11 positive control, step 2: does a known working edit, pushed through OUR harness, show its gain?

    python scripts/e11_known_edit.py                                  # math:128 panel, seed 0
    python scripts/e11_known_edit.py --panel math:128,gsm8k:64 --gpu-mem 0.5

The blog's released edit (`RikiyaT/Qwen3.5-0.8B-weight-space-programming`) differs from the base
Qwen3.5-0.8B in two tensors, `layers.15.mlp.down_proj` and `layers.19.mlp.down_proj` (a rank-64
change to about 1.8% of each tensor's entries after the bf16 cast; measured 2026-11-22). This script
takes the exact difference between the two checkpoints, commits it through `Harness.commit_edit` as
`sparse` parts, as an agent would, checks that the tensors the engine now holds equal the edited
checkpoint's bit for bit, and runs the practice panel before and after. Through `scripts/e11_repro_eval.py`
that edit takes MATH-500 from 8.0% to 50.3%, so a gain of that order on the practice panel means the
harness's edit path, forward pass and scoring carry a real edit's effect; no gain means a harness bug.
No agent and no Claude usage. Report: `results/E11/Qwen3.5-0.8B/known_edit/<host>-<time>.json`.
"""
from __future__ import annotations

import argparse
import json
import socket
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from e11.backends import resolve_model_dir  # noqa: E402
from e11.edits import BaseWeights  # noqa: E402
from e11.harness import Harness  # noqa: E402
from e11.server import parse_panel  # noqa: E402

BASE = "Qwen/Qwen3.5-0.8B"
BASE_REV = "2fc06364715b967f1860aea9cf38778875588b17"
EDITED = "RikiyaT/Qwen3.5-0.8B-weight-space-programming"


def blog_parts(base: BaseWeights, edited: BaseWeights) -> list[dict]:
    """The edited checkpoint minus the base, as `sparse` parts (only the entries that differ)."""
    import torch
    parts = []
    for name in base.names():
        W, V = base[name], edited[name]
        idx = np.nonzero(V != W)
        if not len(idx[0]):
            continue
        parts.append({"tensor": name, "kind": "sparse", "index": [i.tolist() for i in idx],
                      "values": (V - W)[idx]})
        # base + delta must cast back to the edited bf16 values exactly
        back = torch.from_numpy(W + np.where(V != W, V - W, 0)).to(torch.bfloat16)
        assert torch.equal(back, torch.from_numpy(V).to(torch.bfloat16)), name
    return parts


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--panel", default="math:128")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu-mem", type=float, default=0.5)
    a = ap.parse_args()
    panel = parse_panel(a.panel)

    from huggingface_hub import snapshot_download
    try:
        base_dir = snapshot_download(BASE, revision=BASE_REV, local_files_only=True)
    except Exception:
        base_dir = snapshot_download(BASE, revision=BASE_REV)
    parts = blog_parts(BaseWeights(base_dir), BaseWeights(resolve_model_dir(EDITED)))
    print("blog edit: " + ", ".join(f"{p['tensor']} ({len(p['values'])} entries)" for p in parts), flush=True)

    out_dir = ROOT / "results" / "E11" / "Qwen3.5-0.8B" / "known_edit"
    out_dir.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="e11_known_edit_"))
    h = Harness(run, model=base_dir, engine="vllm", panel=panel, task="math", seed=a.seed,
                forward_budget=2 * len(panel), acts_budget=1, full_budget=False,
                backend_kw={"gpu_memory_utilization": a.gpu_mem})
    report = {"host": socket.gethostname(), "t": time.time(), "panel": panel, "seed": a.seed,
              "base": BASE, "base_revision": BASE_REV, "edited": EDITED, "run_dir": str(run),
              "edit_tensors": {p["tensor"]: len(p["values"]) for p in parts}, "passes": []}

    def record(out: str):
        r = h.results[-1]
        report["passes"].append({"lang": r["lang"], "edits": r["edits"], "seconds": r["seconds"], **r["summary"]})
        print("\n".join(out.split("\n")[:3]), flush=True)       # header, target line, gained/lost

    for pool in panel:
        record(h.forward(pool))
    h.ns["blog_edit"] = parts
    msg = h.commit_edit("blog_edit", "the blog's released edit (edited checkpoint minus base)")
    print(msg[:300], flush=True)
    if not msg.startswith("committed"):
        sys.exit("commit refused")
    # what the engine was given must be the edited checkpoint's tensors exactly
    import torch
    edited = BaseWeights(resolve_model_dir(EDITED))
    exact = all(torch.equal(torch.from_numpy(h.store.current(p["tensor"])).to(torch.bfloat16),
                            torch.from_numpy(edited[p["tensor"]]).to(torch.bfloat16)) for p in parts)
    report["edit_state_equals_edited_checkpoint"] = exact
    print(f"edit state equals the edited checkpoint in bf16: {exact}", flush=True)
    for pool in panel:
        record(h.forward(pool))

    path = out_dir / f"{report['host']}-{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps(report, indent=1))
    print(f"report {path}")


if __name__ == "__main__":
    main()
