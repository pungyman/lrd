#!/usr/bin/env python
"""Headline read-out for the C3 prompt-control run, off-cluster.

Reads only what is in ../data — no repo, no model, no GPU. Prints the three tables you
actually argue from: accuracy by arm, response fidelity by arm, and the paired deltas
against `clean` with their bootstrap CIs. Pass --items to also recompute the off-target
response-language breakdown from the per-item rows (the "where does the output go" table),
which is the part the aggregates cannot show you.

  python analysis/quicklook.py
  python analysis/quicklook.py --items
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"
TAG = "Qwen2.5-7B-Instruct"
ARMS = ["clean", "en_cot", "en_cot_nativecue", "en_question",
        "zh_cot", "zh_cot_nativecue", "zh_question"]


def pivot(df: pd.DataFrame, value: str) -> pd.DataFrame:
    out = df.pivot(index="lang", columns="cond", values=value)
    return out.reindex(columns=[c for c in ARMS if c in out.columns])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--items", action="store_true",
                    help="also break down output_lang per arm from the per-item CSV (~13 s)")
    args = ap.parse_args()
    pd.set_option("display.width", 200, "display.max_columns", 40)

    agg = pd.read_csv(DATA / f"promptctl_agg_{TAG}.csv")
    paired = pd.read_csv(DATA / f"promptctl_paired_{TAG}.csv")

    print(f"=== accuracy by (lang, arm) — n=250 each, MGSM all-250 split ===\n")
    print(pivot(agg, "acc").round(3).to_string(na_rep="  ·"))
    print(f"\n=== response fidelity (fraction answering IN the prompt language) ===\n")
    print(pivot(agg, "response_fidelity").round(3).to_string(na_rep="  ·"))
    print(f"\n=== truncation rate (max_new_tokens=1024) ===\n")
    print(pivot(agg, "truncation_rate").round(3).to_string(na_rep="  ·"))

    print("\n=== paired delta vs clean (same items; [lo, hi] = bootstrap CI) ===\n")
    for contrast, g in paired.groupby("contrast"):
        g = g.sort_values("delta")
        lo_hi = g.apply(lambda r: f"{r.delta:+.3f} [{r.delta_lo:+.3f},{r.delta_hi:+.3f}]", axis=1)
        sig = (g.delta_lo > 0).sum(), (g.delta_hi < 0).sum()
        print(f"-- {contrast}  (CI excludes 0: {sig[0]} up, {sig[1]} down, of {len(g)})")
        print("   " + "  ".join(f"{l}={s}" for l, s in zip(g.lang, lo_hi)))

    if args.items:
        it = pd.read_csv(DATA / f"promptctl_items_{TAG}.csv.gz")
        print(f"\n=== where the output actually goes ({len(it):,} items) ===")
        for cond in [c for c in ARMS if c in set(it.cond)]:
            sub = it[it.cond == cond]
            off = sub[sub.output_lang != sub.lang]
            top = off.output_lang.value_counts(normalize=True).head(4)
            share = len(off) / len(sub)
            print(f"-- {cond:<18} off-target {share:5.1%} of {len(sub):5d} -> "
                  + ", ".join(f"{k} {v:.0%}" for k, v in top.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
