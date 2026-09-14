#!/usr/bin/env python3
"""Recombine E10 probe shards produced by a BY-SLICE split (E10_OUT_SUFFIX).

The probe's cost is lopsided: the `layer` slice is two arms at each of ~40 layers, while the
`rank` and `dose` ladders live wholly at the trough and make that single layer the most
expensive block in the run. Running those as two concurrent jobs turns a serial
`T_layer + T_trough` into `max(T_layer, T_trough)`.

Splitting by slice is safe. The layer job touches every layer, so it measures the floor at
{first, trough, last} exactly as an undivided run would and the inherited mean is unchanged;
the rank/dose job lives at the trough, where the floor is measured directly and nothing is
inherited. Splitting by LAYER would move the floor-measurement layers and is not supported.

The two slices legitimately overlap at the trough -- `layer` contributes
(trough, alg1|diffpca, rank 10, lam 1.0) and `rank` contributes the same cells -- so this
de-duplicates on the cell key and verifies the duplicates agree before dropping them.
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import pandas as pd

# probe_kind MUST be part of the key: e10_probe_erasure.py emits a "frozen" and a
# "retrained" row for every (layer, subspace, rank, lam) cell, and the contrast between
# them is the whole point of E10. Keying without it silently discards every retrained row.
KEY = ["layer", "subspace", "rank", "lam", "probe_kind"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rtol", type=float, default=1e-6,
                    help="tolerance when checking that overlapping cells agree")
    ap.add_argument("--expect-floor-layers", default=None,
                    help="comma-separated layers that MUST each be measured exactly once "
                         "across the shards, e.g. the undivided run's {first,trough,last}")
    args = ap.parse_args()

    frames = []
    for path in args.shards:
        p = pathlib.Path(path)
        if not p.exists():
            print(f"FAIL missing probe shard: {p}")
            return 1
        df = pd.read_csv(p)
        missing = [c for c in KEY if c not in df.columns]
        if missing:
            print(f"FAIL {p.name} lacks {missing}")
            return 1
        print(f"  {p.name}: {len(df)} rows, layers {df.layer.min()}-{df.layer.max()}")
        frames.append(df)

    merged = pd.concat(frames, ignore_index=True)
    dup = merged.duplicated(subset=KEY, keep=False)
    if dup.any():
        overlap = merged[dup]
        print(f"  {overlap[KEY].drop_duplicates().shape[0]} overlapping cells "
              f"(expected at the trough, where the slices meet)")
        # Cast to float before differencing: `floor_measured` is boolean, and numpy refuses
        # `-` on bools. Comparing it still matters -- two shards that disagree about whether a
        # layer's floor was measured is exactly the misconfiguration this check exists to catch.
        numeric = [c for c in overlap.columns
                   if c not in KEY and (pd.api.types.is_numeric_dtype(overlap[c])
                                        or pd.api.types.is_bool_dtype(overlap[c]))]
        comparable = overlap[KEY + numeric].copy()
        for col in numeric:
            comparable[col] = comparable[col].astype(float)
        spread = comparable.groupby(KEY)[numeric].agg(lambda s: s.max() - s.min())
        worst = spread.to_numpy(dtype=float)
        worst = worst[~pd.isna(worst)]
        if worst.size and worst.max() > args.rtol:
            bad = spread.stack().sort_values(ascending=False).head(5)
            print("FAIL overlapping cells disagree beyond tolerance -- the shards are not "
                  f"from the same configuration:\n{bad.to_string()}")
            return 1
        print(f"  overlap agrees (max spread {worst.max() if worst.size else 0:.2e})")

    merged = merged.drop_duplicates(subset=KEY).sort_values(KEY).reset_index(drop=True)

    # Reconcile the permutation floor across shards. e10_probe_erasure.py finishes a run by
    # rewriting every not-directly-measured row to the MEAN of the measured floors, then
    # recomputing acc_over_floor. A shard only ever sees its own measured layers, so each one
    # applied that rewrite against a partial mean (or, for a shard that measured none, left the
    # 1/L placeholder). Redo it here against the union, which is exactly the value an undivided
    # run would have used. `acc` itself is per-layer and never depended on this.
    if {"acc_floor", "floor_measured", "acc"} <= set(merged.columns):
        merged["floor_measured"] = merged.floor_measured.astype(bool)
        meas = merged[merged.floor_measured]
        if "subspace" in meas.columns:
            clean = meas[meas.subspace == "clean"]
            if len(clean):
                meas = clean
        floors = {int(r.layer): float(r.acc_floor) for r in meas.itertuples()}
        if not floors:
            print("FAIL no shard measured the permutation floor -- cannot reconcile")
            return 1
        if args.expect_floor_layers:
            want = {int(x) for x in args.expect_floor_layers.split(",") if x.strip()}
            if set(floors) != want:
                print(f"FAIL floors measured at {sorted(floors)} but expected {sorted(want)} -- "
                      "the split does not cover the undivided run's floor layers exactly once")
                return 1
        mean_floor = round(float(sum(floors.values()) / len(floors)), 6)
        print(f"  floors measured at layers {sorted(floors)} -> mean {mean_floor:.6f} "
              f"(applied to {int((~merged.floor_measured).sum())} inherited rows)")
        merged.loc[~merged.floor_measured, "acc_floor"] = mean_floor
        merged["acc_over_floor"] = (merged.acc - merged.acc_floor).round(6)
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(out, index=False)
    print(f"\n  {len(merged)} unique cells over {merged.layer.nunique()} layers")
    print(f"wrote {out} ({out.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
