#!/usr/bin/env python
"""Headline read-out for the C3 prompt-control run, off-cluster.

Reads only what is in ../data — no repo, no model, no GPU. Prints the four tables you
actually argue from: accuracy by arm, response fidelity by arm, reasoning fidelity (the
language the *chain of thought* is in, which is the thing a reasoning model adds), and
the paired deltas against `clean` with their bootstrap CIs. Pass --items to also
recompute the off-target response-language breakdown from the per-item rows (the "where
does the output go" table), which is the part the aggregates cannot show you.

  python analysis/quicklook.py
  python analysis/quicklook.py --items
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"
TAG = "DeepSeek-R1-Distill-Qwen-7B"
ARMS = ["clean", "en_cot", "en_cot_nativecue", "en_question",
        "zh_cot", "zh_cot_nativecue", "zh_question"]
LATIN = {"de", "en", "es", "fr", "sw"}


def pivot(df: pd.DataFrame, value: str) -> pd.DataFrame:
    out = df.pivot(index="lang", columns="cond", values=value)
    return out.reindex(columns=[c for c in ARMS if c in out.columns])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--items", action="store_true",
                    help="also break down output_lang per arm from the per-item CSV (~15 s)")
    args = ap.parse_args()
    pd.set_option("display.width", 200, "display.max_columns", 40)

    agg = pd.read_csv(DATA / f"promptctl_agg_{TAG}.csv")
    paired = pd.read_csv(DATA / f"promptctl_paired_{TAG}.csv")

    print("=== accuracy by (lang, arm) — n=250 each, MGSM all-250 split ===\n")
    print(pivot(agg, "acc").round(3).to_string(na_rep="  ·"))
    print("\n=== response fidelity (fraction answering IN the prompt language) ===\n")
    print(pivot(agg, "response_fidelity").round(3).to_string(na_rep="  ·"))
    print("\n=== reasoning fidelity (fraction whose CoT is in the prompt language) ===\n")
    print(pivot(agg, "reasoning_fidelity").round(3).to_string(na_rep="  ·"))
    print("\n=== truncation rate (max_new_tokens=16384) ===\n")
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

        # Does the input script gate which pivot wins? On Qwen2.5-7B it did; here the
        # en pivot holds regardless, which is the model difference worth seeing directly.
        print("\n=== off-target destination, split by input script ===")
        for cond in ["en_cot", "en_cot_nativecue", "zh_cot", "zh_cot_nativecue"]:
            sub = it[it.cond == cond]
            for name, sel in [("latin", sub.lang.isin(LATIN)), ("non-latin", ~sub.lang.isin(LATIN))]:
                s = sub[sel]
                off = s[s.output_lang != s.lang]
                vc = off.output_lang.value_counts(normalize=True)
                print(f"-- {cond:<18}{name:<10} off {len(off)/len(s):5.1%}"
                      f"  -> en {vc.get('en', 0):.0%}  zh {vc.get('zh', 0):.0%}")

        # The two question arms are the same pivot prompts run ten times under different
        # `lang` labels, so their spread is a free decode-noise floor for this engine.
        it["pidx"] = it.id.str.rsplit("-", n=1).str[-1].astype(int)
        print("\n=== question arms as replicates (identical prompts, 10 lang labels) ===")
        for cond in ["en_question", "zh_question"]:
            s = it[it.cond == cond]
            acc = s.groupby("lang").correct.mean()
            p = s.pivot_table(index="pidx", columns="lang", values="correct").dropna()
            print(f"-- {cond:<14} acc SD {acc.std():.4f}  range [{acc.min():.3f},{acc.max():.3f}]"
                  f"  problems not unanimous across the 10: {(p.nunique(axis=1) > 1).mean():.1%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
