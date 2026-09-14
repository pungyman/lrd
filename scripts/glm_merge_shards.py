#!/usr/bin/env python3
"""Merge language-split prompt-control runs into one per-item CSV.

The prompt phase can be fanned across several GPUs by giving each job a disjoint
`PC_LANGS` subset and its own label (`exclusive_run` holds a non-blocking flock on the
shard directory, and the resume manifest fingerprints that split's prompt set, so two
concurrent jobs cannot share a label). Per-shard seeds are
`shard_seed(seed, cond, lang, start)` and do not depend on which other languages shared
the job, so a language-split run is seed-identical to one undivided run -- this merge
reassembles it rather than approximating it.

Refuses to merge across seeds or engines, refuses overlapping (cond, lang) coverage, and
checks every cell against the expected item count. Feed the output back through
`e8_prompt_control.py` with `PC_FROM_ITEMS` to recompute agg/paired/joint from the same
statistics tail the single-job path uses.
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import pandas as pd

REQUIRED = ("model", "task", "lang", "id", "pred", "gold", "correct", "output_script",
            "output_lang", "reasoning_lang", "n_new_tokens", "truncated", "max_new_tokens",
            "output", "cond", "engine", "run_seed", "generation_seed")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", nargs="+", required=True,
                    help="per-item CSVs from each language split")
    ap.add_argument("--out", required=True)
    ap.add_argument("--expected-n", type=int, default=250,
                    help="items per (cond, lang) cell")
    ap.add_argument("--expected-total", type=int, default=None)
    args = ap.parse_args()

    frames = []
    for path in args.items:
        p = pathlib.Path(path)
        if not p.exists():
            print(f"FAIL missing split: {p}")
            return 1
        df = pd.read_csv(p, keep_default_na=False)
        missing = [c for c in REQUIRED if c not in df.columns]
        if missing:
            print(f"FAIL {p.name} lacks columns: {missing}")
            return 1
        print(f"  {p.name}: {len(df)} rows, langs={sorted(df.lang.unique())}")
        frames.append(df)

    merged = pd.concat(frames, ignore_index=True)

    for col in ("run_seed", "engine", "model", "max_new_tokens"):
        vals = sorted(merged[col].astype(str).unique())
        if len(vals) != 1:
            print(f"FAIL splits disagree on {col}: {vals} -- never mix seeds or engines")
            return 1
        print(f"  {col} = {vals[0]}")

    dup = merged.duplicated(subset=["cond", "lang", "id"]).sum()
    if dup:
        print(f"FAIL {dup} duplicate (cond, lang, id) rows -- splits were not disjoint")
        return 1

    cells = merged.groupby(["cond", "lang"]).size()
    bad = cells[cells != args.expected_n]
    if len(bad):
        print(f"FAIL {len(bad)} cells are not {args.expected_n} items:\n{bad.to_string()}")
        return 1

    if args.expected_total is not None and len(merged) != args.expected_total:
        print(f"FAIL merged {len(merged)} rows, expected {args.expected_total}")
        return 1

    # Provenance that must survive the merge, not be silently averaged away.
    print(f"\n  conditions: {merged.cond.nunique()}  languages: {merged.lang.nunique()}  "
          f"cells: {len(cells)}  rows: {len(merged)}")
    print(f"  truncated: {int(merged.truncated.sum())}  "
          f"empty outputs: {int((merged.output.astype(str).str.len() == 0).sum())}  "
          f"zero-token rows: {int((merged.n_new_tokens <= 0).sum())}")
    print(f"  generation_seed values: {merged.generation_seed.nunique()} distinct")

    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(out, index=False)
    print(f"\nwrote {out} ({out.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
