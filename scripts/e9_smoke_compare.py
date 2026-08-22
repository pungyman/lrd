#!/usr/bin/env python
"""E9 smoke gate: HF vs vLLM per-item agreement on the same arms. CPU only, no model.

Called by `scripts/prajna/e9_prajna.sbatch smoke`. Reads two directories of `e9_tradeoff_grid.py`
shards — one produced with `E5_ENGINE=hf`, one with `E5_ENGINE=vllm` — and decides whether the grid
may run on vLLM. This is the 7B instance of the check `docs/workshop/implementation.md:42` asks for,
done on the arms E9 will actually generate rather than on a synthetic spec.

Thresholds match `scripts/validate_vllm_vs_hf.py` (--min-agree 0.95, --max-acc-delta 0.02). Greedy
decoding genuinely diverges in the last bits across engines — kernel and batching differences are
expected; silent SEMANTIC drift is not, which is what an intervened arm agreeing at chance would
look like.

Three things are checked per (cond, lang), and all three must pass:

  1. `pred` agreement on the shared items >= --min-agree.
  2. |acc(vllm) - acc(hf)| <= --max-acc-delta.
  3. The intervention actually did something on BOTH engines — an intervened arm whose fidelity
     matches `clean` to within --min-effect on both is reported as a NO-OP, the exact failure the
     vLLM `intervention_spec` guard exists to prevent (Zhao's wrapper silently generates clean
     output labelled as intervened). Without this the first two checks would happily PASS two
     engines that were both quietly doing nothing.

Usage:
    python scripts/e9_smoke_compare.py <hf_shard_dir> <vllm_shard_dir>
    python scripts/e9_smoke_compare.py A B --min-agree 0.9 --max-acc-delta 0.03
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import pandas as pd

UNDET = {"?", "nan", "none", ""}


def norm_pred(s: "pd.Series") -> "pd.Series":
    """`pred` as comparable strings, with unparseable answers folded to one sentinel.

    Load-bearing, not cosmetic: a bare `.astype(str)` leaves a missing answer as float `nan`, and
    `nan != nan`, so TWO engines that both failed to produce a parseable answer on an item are
    scored as DISAGREEING. On a floored language (bn, sw, te) that is most of the items, which
    fails an agreement gate for the one reason that is not disagreement at all.
    """
    return s.astype("string").fillna("<none>").astype(str)


def load(d: pathlib.Path) -> pd.DataFrame:
    shards = sorted(d.glob("*.csv"))
    if not shards:
        sys.exit(f"no shards in {d}")
    df = pd.concat([pd.read_csv(p) for p in shards], ignore_index=True)
    print(f"  {d.name}: {len(shards)} shards, {len(df)} rows, "
          f"conds={sorted(df['cond'].unique())}, engines={sorted(df.get('engine', pd.Series(['?'])).unique())}")
    return df


def fid(g: pd.DataFrame) -> float:
    """Response fidelity, '?'-excluded (the repo/paper convention in `evaluate.aggregate`)."""
    d = g[~g.output_lang.astype(str).str.lower().isin(UNDET)]
    return float((d.output_lang == d.lang).mean()) if len(d) else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("hf_dir", type=pathlib.Path)
    ap.add_argument("vllm_dir", type=pathlib.Path)
    ap.add_argument("--min-agree", type=float, default=0.95)
    ap.add_argument("--max-acc-delta", type=float, default=0.02)
    ap.add_argument("--min-effect", type=float, default=0.01,
                    help="an intervened arm must move fidelity from clean by at least this much on "
                         "at least one engine, else it is reported as a silent no-op")
    args = ap.parse_args()

    print("loading shards:")
    hf, vl = load(args.hf_dir), load(args.vllm_dir)
    ok = True
    rows = []

    keys = sorted(set(map(tuple, hf[["cond", "lang"]].values))
                  & set(map(tuple, vl[["cond", "lang"]].values)))
    if not keys:
        print("[FAIL] the two directories share no (cond, lang) cell")
        return 1
    missing = (set(map(tuple, hf[["cond", "lang"]].values))
               ^ set(map(tuple, vl[["cond", "lang"]].values)))
    if missing:
        print(f"[FAIL] cells present on only one engine: {sorted(missing)}")
        ok = False

    for cond, lang in keys:
        a = hf[(hf["cond"] == cond) & (hf.lang == lang)].set_index("id")
        b = vl[(vl["cond"] == cond) & (vl.lang == lang)].set_index("id")
        common = a.index.intersection(b.index)
        if len(common) == 0:
            print(f"[FAIL] {cond}/{lang}: no shared items")
            ok = False
            continue
        pa, pb = norm_pred(a.loc[common, "pred"]), norm_pred(b.loc[common, "pred"])
        agree = float((pa.values == pb.values).mean())
        # Report mutual non-answers separately: agreement that rests on both engines failing the
        # same items is agreement, but it is not evidence the intervention path works.
        undet = float(((pa.values == "<none>") & (pb.values == "<none>")).mean())
        d_acc = float(b.loc[common, "correct"].mean() - a.loc[common, "correct"].mean())
        cell_ok = (agree >= args.min_agree) and (abs(d_acc) <= args.max_acc_delta)
        ok &= cell_ok
        rows.append({"cond": cond, "lang": lang, "n": len(common),
                     "agree_pred": round(agree, 4), "both_unparsed": round(undet, 4),
                     "d_acc": round(d_acc, 4),
                     "acc_hf": round(float(a.loc[common, "correct"].mean()), 4),
                     "acc_vllm": round(float(b.loc[common, "correct"].mean()), 4),
                     "fid_hf": round(fid(a.loc[common]), 4), "fid_vllm": round(fid(b.loc[common]), 4),
                     "verdict": "PASS" if cell_ok else "FAIL"})

    print("\n--- per-cell agreement ---")
    print(pd.DataFrame(rows).to_string(index=False))

    # no-op detection: an intervened arm must actually move fidelity off clean on some engine
    print("\n--- intervention effect (vs clean, same language) ---")
    tab = pd.DataFrame(rows).set_index(["cond", "lang"])
    for lang in sorted({l for _, l in keys}):
        base = [(c, l) for c, l in keys if l == lang and c == "clean"]
        if not base:
            print(f"  {lang}: no clean arm in this smoke — effect check skipped")
            continue
        c_hf, c_vl = tab.loc[base[0], ["fid_hf", "fid_vllm"]]
        for cond, l in keys:
            if l != lang or cond == "clean":
                continue
            f_hf, f_vl = tab.loc[(cond, l), ["fid_hf", "fid_vllm"]]
            moved = max(abs(f_hf - c_hf), abs(f_vl - c_vl))
            noop = moved < args.min_effect
            ok &= not noop
            print(f"  {cond:28s} {lang}: fid clean {c_hf:.3f}/{c_vl:.3f} -> "
                  f"{f_hf:.3f}/{f_vl:.3f}  |moved|={moved:.3f}  "
                  f"{'*** NO-OP: the intervention did nothing on either engine' if noop else 'ok'}")

    print(f"\nVERDICT: {'PASS' if ok else 'FAIL'}  "
          f"(min_agree={args.min_agree}, max_acc_delta={args.max_acc_delta}, "
          f"min_effect={args.min_effect})")
    if ok:
        print("The grid may run on vLLM. Next: sbatch scripts/prajna/e9_prajna.sbatch grid <model>")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
