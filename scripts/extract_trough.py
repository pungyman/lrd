"""Extract the E3 ρ trough from a headline CSV into a machine-readable JSON hand-off.

Reads `results/E3/<tag>/E3_headline_by_layer_<tag>[_n<n>].csv` (written by notebooks/04_E3_residuals.ipynb;
the `_n<n>` stamp appears whenever the sweep ran at a non-default corpus size) and takes the
argmin of the per-prompt captured fraction over the `alg1` subspace — the exact rule that seeded
`tuning.TROUGH_LAYER` from the committed n=512 runs. Writes `results/shared/trough_<tag>.json`, the file
`tuning.trough_layer` consumes via the `E5_TROUGH_JSON` env var (set per model by e5_scaleout.py).

The JSON name is un-n-stamped on purpose: it is "the latest measured trough for this model"; the
`n` and `source_csv` fields inside record where it came from.

Usage:
    python scripts/extract_trough.py --model Qwen/Qwen2.5-7B-Instruct --n 7500
"""
import argparse
import json
import pathlib
import sys
from datetime import datetime, timezone

import pandas as pd

_root = next(p for p in [pathlib.Path.cwd(), *pathlib.Path.cwd().parents]
             if (p / "src" / "config.py").exists())
sys.path.insert(0, str(_root / "src"))
from config import results_path  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="E3 headline CSV -> results/shared/trough_<tag>.json")
    ap.add_argument("--model", required=True, help="HF model id or bare model tag.")
    ap.add_argument("--n", type=int, default=512, help="Corpus size the E3 sweep ran at.")
    ap.add_argument("--csv", type=pathlib.Path, default=None,
                    help="Override the headline CSV path (default: derived from --model/--n).")
    ap.add_argument("--out", type=pathlib.Path, default=None,
                    help="Override the output JSON path (default: results/shared/trough_<tag>.json).")
    args = ap.parse_args()

    tag = args.model.split("/")[-1]
    run_tag = tag if args.n == 512 else f"{tag}_n{args.n}"      # nb04 cell-1 RUN_TAG rule
    csv = args.csv or results_path(f"E3_headline_by_layer_{run_tag}.csv", tag, mkdir=False)
    if not csv.exists():
        print(f"[extract_trough] ERROR: {csv} not found — did notebook 04 run for "
              f"(model={tag}, n={args.n})?", file=sys.stderr)
        return 1

    df = pd.read_csv(csv)
    alg1 = df[df["subspace"] == "alg1"]
    if alg1.empty or "rho_perprompt" not in df.columns:
        print(f"[extract_trough] ERROR: {csv} has no alg1/rho_perprompt rows", file=sys.stderr)
        return 1
    row = alg1.loc[alg1["rho_perprompt"].idxmin()]

    out = args.out or results_path(f"trough_{tag}.json", tag)
    payload = {
        "model": args.model,
        "model_tag": tag,
        "n": args.n,
        "trough_layer": int(row["layer"]),
        "rho_min": float(row["rho_perprompt"]),
        "subspace": "alg1",
        "column": "rho_perprompt",
        "source_csv": csv.name,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    out.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"[extract_trough] {tag}: trough layer {payload['trough_layer']} "
          f"(rho={payload['rho_min']:.4f}, n={args.n}) -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
