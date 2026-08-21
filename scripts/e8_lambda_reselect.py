#!/usr/bin/env python
"""B1 -- offline fidelity-aware lambda re-selection from the dev search logs (CPU, no model).

Task B1 of docs/workshop/proposal_and_plan.md. Answers the strongest objection to the paper:

    "You selected lambda to maximise accuracy, so of course response fidelity collapsed.
     Select with fidelity in the objective and your critique evaporates."

The dev sweeps already logged `acc`, `fidelity` and `dose` for EVERY lambda candidate
(`E6_phase2_searchlog_<model>.csv`), so the counterfactual is answerable with no GPU: re-run the
argmax under fidelity-aware rules over the same candidate sets and see what is reachable.

Selection rules, per (model, task, lang, arm):
    acc        argmax acc                     -- what was actually shipped (the accuracy-tuned arm)
    floor90    argmax acc s.t. fid >= 0.90    -- keep the language, then maximise accuracy
    joint      argmax acc * fid               -- proxy for the joint metric itself
    fid        argmax fid                     -- the fidelity-first extreme, for the frontier

Zhao et al.'s own objective `2*(acc - acc_base) + (fid - fid_base)` is NOT computed: it needs the
(0,0) clean cell, and the logs contain no zero-dose candidate (verified -- 0 rows with dose<=0).
floor90 and joint put fidelity in the objective in the same spirit and need no baseline.

The decisive read is the FRONTIER, not the re-selection: if no candidate anywhere in the swept
grid reaches both high accuracy and high fidelity, the objection is answered structurally rather
than by argument. `reachable_*` in the summary is that read.

Input:  results/E8/searchlogs/<model>.csv  (stage with the git-show recipe in the docstring below)
Output: results/E8/lambda_reselect_<model>.csv   -- per lang x arm x rule
        results/E8/lambda_reselect_summary.csv   -- per model x pool x arm x rule
        stdout: the frontier tables

Stage the inputs:
    B=origin/e7-mgsm-results-2026-07-23
    mkdir -p results/E8/searchlogs
    for m in gemma-2-2b-it Qwen2.5-3B-Instruct Llama-3.1-8B-Instruct \
             Mistral-7B-Instruct-v0.3 Phi-3.5-mini-instruct; do
      git show $B:results/shards/$m/all/E6_phase2_searchlog_$m.csv > results/E8/searchlogs/$m.csv
    done
    git show $B:results/E6_phase2_searchlog_Qwen2.5-7B-Instruct.csv \
      > results/E8/searchlogs/Qwen2.5-7B-Instruct.csv

Usage: python scripts/e8_lambda_reselect.py
"""
from __future__ import annotations

import glob
import os
import pathlib

import numpy as np
import pandas as pd

LOG_DIR = os.environ.get("E8_SEARCHLOG_DIR", "results/E8/searchlogs")
OUT_DIR = pathlib.Path(os.environ.get("E8_OUT_DIR", "results/E8"))
FLOOR = float(os.environ.get("E8_FID_FLOOR", "0.90"))
TOL = float(os.environ.get("E8_ACC_TOL", "0.02"))   # "keeps its accuracy" slack for reachability

HIGH = ["de", "en", "es", "fr", "ja", "ru", "zh"]
LOW = ["bn", "sw", "th"]                            # te excluded, as everywhere in E8
POOLS = {"high": HIGH, "low": LOW}


def pick(g: pd.DataFrame, rule: str) -> pd.Series | None:
    """Select one candidate row from a (lang, arm) candidate set under `rule`."""
    if rule == "acc":
        # ties broken toward higher fidelity -- the most charitable reading of the shipped rule
        return g.sort_values(["acc", "fidelity"], ascending=[False, False]).iloc[0]
    f = g.dropna(subset=["fidelity"])
    if f.empty:
        return None
    if rule == "floor90":
        ok = f[f["fidelity"] >= FLOOR]
        # no candidate clears the floor -> fall back to the most faithful one, and say so
        return (ok if not ok.empty else f).sort_values(
            ["acc", "fidelity"], ascending=[False, False]).iloc[0]
    if rule == "joint":
        f = f.assign(_j=f["acc"] * f["fidelity"])
        return f.sort_values(["_j", "fidelity"], ascending=[False, False]).iloc[0]
    if rule == "fid":
        return f.sort_values(["fidelity", "acc"], ascending=[False, False]).iloc[0]
    raise ValueError(rule)


def run_model(model: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    d = pd.read_csv(f"{LOG_DIR}/{model}.csv")
    rows = []
    for (task, lang, arm), g in d.groupby(["task", "lang", "cond"]):
        n_cand = len(g)
        n_fid = int(g["fidelity"].notna().sum())
        clears = g.dropna(subset=["fidelity"]).pipe(lambda x: x[x["fidelity"] >= FLOOR])
        acc_uncon = g["acc"].max()
        for rule in ("acc", "floor90", "joint", "fid"):
            r = pick(g, rule)
            if r is None:
                continue
            rows.append({
                "model": model, "task": task, "lang": lang, "cond": arm, "rule": rule,
                "lam_mid": r["lam_mid"], "lam_high": r["lam_high"], "dose": r["dose"],
                "acc": r["acc"], "fid": r["fidelity"],
                "joint_proxy": r["acc"] * r["fidelity"] if pd.notna(r["fidelity"]) else np.nan,
                "n_cand": n_cand, "n_cand_with_fid": n_fid,
                "n_cand_clearing_floor": len(clears),
                # reachability: is there ANY candidate that keeps the language AND stays within
                # TOL of the unconstrained-accuracy optimum?
                "reachable_acc_at_floor": bool(
                    (not clears.empty) and (clears["acc"].max() >= acc_uncon - TOL)),
                "acc_price_of_floor": float(acc_uncon - clears["acc"].max())
                if not clears.empty else np.nan,
            })
    per_cell = pd.DataFrame(rows)

    # did the fidelity-aware rule actually move lambda?
    key = ["model", "task", "lang", "cond"]
    base = per_cell[per_cell.rule == "acc"].set_index(key)[["lam_mid", "lam_high"]]
    per_cell = per_cell.join(
        base.rename(columns={"lam_mid": "lam_mid_accrule", "lam_high": "lam_high_accrule"}),
        on=key)
    per_cell["lambda_moved"] = (
        (per_cell.lam_mid != per_cell.lam_mid_accrule)
        | (per_cell.lam_high != per_cell.lam_high_accrule))

    out = []
    for pool, langs in POOLS.items():
        sub = per_cell[per_cell.lang.isin(langs)]
        for (arm, rule), g in sub.groupby(["cond", "rule"]):
            out.append({
                "model": model, "pool": pool, "cond": arm, "rule": rule, "n_langs": g.lang.nunique(),
                "acc": g.acc.mean(), "fid": g.fid.mean(), "joint_proxy": g.joint_proxy.mean(),
                "dose": g.dose.mean(),
                "pct_lambda_moved": g.lambda_moved.mean(),
                "pct_langs_reachable": g.reachable_acc_at_floor.mean(),
                "mean_acc_price_of_floor": g.acc_price_of_floor.mean(),
                "mean_cands_clearing_floor": g.n_cand_clearing_floor.mean(),
                "mean_cands": g.n_cand.mean(),
            })
    return per_cell, pd.DataFrame(out)


def report(model: str, summary: pd.DataFrame) -> None:
    print("=" * 116)
    print(f"{model}   dev-side lambda re-selection (fidelity floor {FLOOR:.2f}, acc slack {TOL:.2f})")
    print("=" * 116)
    for pool in ("high", "low"):
        s = summary[summary.pool == pool]
        if s.empty:
            continue
        print(f"\n  pool={pool}")
        print(f"  {'arm':<27}{'rule':>9}{'acc':>7}{'fid':>7}{'acc*fid':>9}"
              f"{'λ moved':>9}{'langs OK':>10}{'acc price':>11}")
        print("  " + "-" * 112)
        for arm in s.cond.unique():
            for rule in ("acc", "floor90", "joint", "fid"):
                r = s[(s.cond == arm) & (s.rule == rule)]
                if r.empty:
                    continue
                r = r.iloc[0]
                label = arm if rule == "acc" else ""
                print(f"  {label:<27}{rule:>9}{r.acc:>7.3f}{r.fid:>7.3f}{r.joint_proxy:>9.3f}"
                      f"{r.pct_lambda_moved:>9.0%}{r.pct_langs_reachable:>10.0%}"
                      f"{r.mean_acc_price_of_floor:>11.3f}")
            print()


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    models = sorted(os.path.basename(f)[:-4] for f in glob.glob(f"{LOG_DIR}/*.csv"))
    if not models:
        raise SystemExit(f"no search logs under {LOG_DIR}/ -- see the docstring")
    alls = []
    for m in models:
        per_cell, summary = run_model(m)
        per_cell.to_csv(OUT_DIR / f"lambda_reselect_{m}.csv", index=False)
        alls.append(summary)
        report(m, summary)
    allsum = pd.concat(alls, ignore_index=True)
    allsum.to_csv(OUT_DIR / "lambda_reselect_summary.csv", index=False)
    print(f"\nwrote {OUT_DIR}/lambda_reselect_<model>.csv and lambda_reselect_summary.csv "
          f"({len(allsum)} rows, {len(models)} models)")


if __name__ == "__main__":
    main()
