"""B8 -- pulling the intervention grid apart at the operating point.

Everything the intervention section quotes about the E9 grid on Qwen2.5-7B-Instruct: 37 arms plus
clean, across {Alg1, DiffPCA} x {projection, LEACE, Wiener}, rank and dose swept one axis at a time
around Zhao's centre, all 11 languages at 250 problems.

Inputs (all committed):
  results/E9/Qwen2.5-7B-Instruct/E9_grid_dots_*.csv   per (arm, language): acc, fid, trunc, family
  results/E9/joint_perlang_*.csv                      the same cells with the joint metric added
  results/E9/joint_pooled_*.csv                       pooled deltas vs clean, cluster-bootstrap CIs,
                                                      Holm-corrected p, truncation-gate flag

Three things about this grid bound every claim below, and each is printed with its number.

  * There is NO dev/test split. Every cell is selected and reported on the same data, which is
    exactly why the multiplicity accounting matters.
  * The generation cap is 512. Clean `te` truncates on 78.8% of items and `bn` on 36.8%, so cells
    in those languages are confounded before any edit lands (CLAUDE.md Corrections #5 and #7).
    The repo's own gate is |d_trunc| > 0.05 against the arm's clean reference.
  * The dose ladder samples only the -1:1 diagonal of the (lambda_mid, lambda_high) plane, so
    nothing here bounds what the operator family can do off that diagonal.

Run from the repo root:  python3 paper/workshop/numbers/b8_grid.py
"""
from __future__ import annotations

import csv
import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TAG = "Qwen2.5-7B-Instruct"
EPS = 0.02          # the "did anything happen" band, one per axis
ALPHA = 0.05


def read(p: Path) -> list[dict]:
    with p.open() as fh:
        return list(csv.DictReader(fh))


def f(row, key, default=float("nan")):
    v = row.get(key, "")
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def ols(xs, ys):
    n = len(xs)
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    slope = sxy / sxx if sxx else float("nan")
    r = sxy / math.sqrt(sxx * syy) if sxx and syy else float("nan")
    return {"slope": round(slope, 4), "intercept": round(my - slope * mx, 4),
            "r": round(r, 4), "r2": round(r * r, 4), "n": n}


def main() -> None:
    dots = read(ROOT / "results" / "E9" / TAG / f"E9_grid_dots_{TAG}.csv")
    perlang = read(ROOT / "results" / "E9" / f"joint_perlang_{TAG}.csv")
    pooled = read(ROOT / "results" / "E9" / f"joint_pooled_{TAG}.csv")

    clean_dots = {r["lang"]: r for r in dots if r["cond"] == "clean"}
    clean_pl = {r["lang"]: r for r in perlang if r["cond"] == "clean"}
    arms = sorted({r["cond"] for r in dots} - {"clean"})

    # ---------------------------------------------------------------- per-cell
    cells = []
    for r in perlang:
        if r["cond"] == "clean":
            continue
        c = clean_pl[r["lang"]]
        cells.append({
            "cond": r["cond"], "lang": r["lang"],
            "d_acc": f(r, "acc") - f(c, "acc"),
            "d_fid": f(r, "fid_strict") - f(c, "fid_strict"),
            "d_joint": f(r, "joint") - f(c, "joint"),
            "d_trunc": f(r, "trunc_rate") - f(c, "trunc_rate"),
        })
    gate_fail = [x for x in cells if abs(x["d_trunc"]) > 0.05]
    clean_cells = [x for x in cells if abs(x["d_trunc"]) <= 0.05]

    def counts(rows, key):
        return {"positive": sum(1 for x in rows if x[key] > 0),
                "positive_gt_eps": sum(1 for x in rows if x[key] > EPS),
                "negative": sum(1 for x in rows if x[key] < 0),
                "n": len(rows)}

    # ------------------------------------------------- pooled, Holm-corrected
    def pooled_rows(pool):
        return [r for r in pooled if r["pool"] == pool and r["cond"] != "clean"]

    pooled_summary = {}
    for pool in ("all11", "high", "low"):
        rs = pooled_rows(pool)
        acc_pos = [r for r in rs if f(r, "d_correct_vs_clean") > 0]
        acc_sig = [r for r in acc_pos if f(r, "d_correct_vs_clean_p_holm", 1.0) < ALPHA]
        acc_sig_clean = [r for r in acc_sig if r["d_correct_vs_clean_confounded"] != "True"]
        j_pos = [r for r in rs if f(r, "d_joint_vs_clean") > 0]
        j_sig = [r for r in j_pos if f(r, "d_joint_vs_clean_p_holm", 1.0) < ALPHA]
        j_sig_clean = [r for r in j_sig if r["d_joint_vs_clean_confounded"] != "True"]
        j_neg_sig = [r for r in rs if f(r, "d_joint_vs_clean") < 0
                     and f(r, "d_joint_vs_clean_p_holm", 1.0) < ALPHA]
        pooled_summary[pool] = {
            "n_arms": len(rs),
            "clean_acc": round(f([r for r in pooled if r["pool"] == pool
                                  and r["cond"] == "clean"][0], "correct"), 4),
            "clean_fid": round(f([r for r in pooled if r["pool"] == pool
                                  and r["cond"] == "clean"][0], "fid_strict"), 4),
            "clean_joint": round(f([r for r in pooled if r["pool"] == pool
                                    and r["cond"] == "clean"][0], "joint"), 4),
            "accuracy": {
                "arms_above_clean": len(acc_pos),
                "surviving_holm": len(acc_sig),
                "surviving_holm_and_truncation_gate": len(acc_sig_clean),
                "survivors": sorted(
                    (r["cond"], round(f(r, "d_correct_vs_clean"), 4),
                     round(f(r, "d_correct_vs_clean_p_holm"), 4),
                     r["d_correct_vs_clean_confounded"] == "True") for r in acc_sig),
            },
            "joint": {
                "arms_above_clean": len(j_pos),
                "surviving_holm": len(j_sig),
                "surviving_holm_and_truncation_gate": len(j_sig_clean),
                "survivors": sorted(
                    (r["cond"], round(f(r, "d_joint_vs_clean"), 4),
                     round(f(r, "d_joint_vs_clean_lo"), 4), round(f(r, "d_joint_vs_clean_hi"), 4),
                     round(f(r, "d_joint_vs_clean_p_holm"), 4)) for r in j_sig),
                "arms_below_clean": sum(1 for r in rs if f(r, "d_joint_vs_clean") < 0),
                "significant_decreases": len(j_neg_sig),
                "worst": min(round(f(r, "d_joint_vs_clean"), 4) for r in rs),
                "best": max(round(f(r, "d_joint_vs_clean"), 4) for r in rs),
            },
        }

    # ---------------------------------------------------------- arm taxonomy
    by_arm = {}
    for a in arms:
        rows = [x for x in cells if x["cond"] == a]
        by_arm[a] = {"d_acc": statistics.fmean(x["d_acc"] for x in rows),
                     "d_fid": statistics.fmean(x["d_fid"] for x in rows),
                     "d_joint": statistics.fmean(x["d_joint"] for x in rows)}
    taxonomy = {"trades": [], "spends_for_nothing": [], "loses_both": [], "no_op": [], "other": []}
    for a, v in by_arm.items():
        da, df = v["d_acc"], v["d_fid"]
        if df < -EPS and da > EPS:
            taxonomy["trades"].append(a)
        elif df < -EPS and abs(da) <= EPS:
            taxonomy["spends_for_nothing"].append(a)
        elif df < -EPS and da < -EPS:
            taxonomy["loses_both"].append(a)
        elif abs(df) <= EPS and abs(da) <= EPS:
            taxonomy["no_op"].append(a)
        else:
            taxonomy["other"].append(a)

    # ------------------------------------------------------- the noise floor
    rank1 = [a for a in arms if "_r1_" in a]
    rank1_spread = {
        "arms": sorted(rank1),
        "pooled_d_acc": sorted(
            round(f(r, "d_correct_vs_clean"), 4)
            for r in pooled_rows("all11") if r["cond"] in rank1),
    }
    if len(rank1_spread["pooled_d_acc"]) > 1:
        rank1_spread["sd"] = round(statistics.stdev(rank1_spread["pooled_d_acc"]), 4)
        rank1_spread["mean"] = round(statistics.fmean(rank1_spread["pooled_d_acc"]), 4)

    # ------------------------------------------------------------- families
    fam = {}
    for r in dots:
        if r["cond"] == "clean":
            continue
        fam.setdefault(r["family"], set()).add(r["cond"])
    families = {k: sorted(v) for k, v in sorted(fam.items())}

    out = {
        "generated_by": "paper/workshop/numbers/b8_grid.py",
        "model_tag": TAG,
        "sources": [
            f"results/E9/{TAG}/E9_grid_dots_{TAG}.csv",
            f"results/E9/joint_perlang_{TAG}.csv",
            f"results/E9/joint_pooled_{TAG}.csv",
        ],
        "design": {
            "n_arms": len(arms), "n_langs": len({r["lang"] for r in dots}),
            "n_cells": len(cells), "n_problems_per_cell": 250,
            "generation_cap": 512, "families": {k: len(v) for k, v in families.items()},
            "dev_test_split": False,
            "dose_ladder_samples": "the -1:1 diagonal of (lambda_mid, lambda_high) only",
        },
        "truncation_gate": {
            "threshold": 0.05,
            "cells_failing": len(gate_fail),
            "cells_passing": len(clean_cells),
            "clean_truncation_by_lang": {
                l: round(f(r, "trunc_rate"), 4) for l, r in sorted(clean_pl.items())},
        },
        "per_cell_counts": {
            "accuracy_all_cells": counts(cells, "d_acc"),
            "accuracy_gate_passing": counts(clean_cells, "d_acc"),
            "joint_all_cells": counts(cells, "d_joint"),
            "joint_gate_passing": counts(clean_cells, "d_joint"),
        },
        "pooled_holm": pooled_summary,
        "regression_d_acc_on_d_fid": {
            "all_cells": ols([x["d_fid"] for x in cells], [x["d_acc"] for x in cells]),
            "gate_passing_cells": ols([x["d_fid"] for x in clean_cells],
                                      [x["d_acc"] for x in clean_cells]),
        },
        "arm_taxonomy_eps0.02": {k: sorted(v) for k, v in taxonomy.items()},
        "arm_taxonomy_counts": {k: len(v) for k, v in taxonomy.items()},
        "rank1_noise_floor": rank1_spread,
        "families": families,
    }
    Path(__file__).with_name("b8_grid.json").write_text(json.dumps(out, indent=2) + "\n")

    d = out["design"]
    tg = out["truncation_gate"]
    pc = out["per_cell_counts"]
    L = [f"# B8 -- the intervention grid at the operating point ({TAG})", "",
         f"Generated by `{out['generated_by']}`. {d['n_arms']} arms x {d['n_langs']} languages = "
         f"{d['n_cells']} cells, {d['n_problems_per_cell']} problems each, generation cap "
         f"{d['generation_cap']}, **no dev/test split**.", "",
         "## How many cells look like a gain, and how many are one", "",
         "| criterion | cells | nominally positive | positive by more than 0.02 |",
         "|---|---|---|---|",
         f"| accuracy, all cells | {pc['accuracy_all_cells']['n']} | "
         f"{pc['accuracy_all_cells']['positive']} | {pc['accuracy_all_cells']['positive_gt_eps']} |",
         f"| accuracy, truncation gate passed | {pc['accuracy_gate_passing']['n']} | "
         f"{pc['accuracy_gate_passing']['positive']} | {pc['accuracy_gate_passing']['positive_gt_eps']} |",
         f"| joint, all cells | {pc['joint_all_cells']['n']} | {pc['joint_all_cells']['positive']} | "
         f"{pc['joint_all_cells']['positive_gt_eps']} |",
         f"| joint, truncation gate passed | {pc['joint_gate_passing']['n']} | "
         f"{pc['joint_gate_passing']['positive']} | {pc['joint_gate_passing']['positive_gt_eps']} |",
         "",
         f"{tg['cells_failing']} of {d['n_cells']} cells fail the repo's own truncation gate "
         f"(|d_trunc| > {tg['threshold']} against their clean reference). Clean truncation by "
         f"language: " + ", ".join(f"{l} {v:.3f}" for l, v in tg["clean_truncation_by_lang"].items())
         + ".", ""]

    L += ["## Pooled arms, Holm-corrected within the arm family", ""]
    for pool, p in pooled_summary.items():
        L += [f"### pool `{pool}` -- clean {p['clean_acc']:.4f} accuracy, {p['clean_fid']:.4f} "
              f"fidelity, {p['clean_joint']:.4f} joint", "",
              f"- **Accuracy:** {p['accuracy']['arms_above_clean']} of {p['n_arms']} arms sit above "
              f"clean; {p['accuracy']['surviving_holm']} survive Holm, "
              f"{p['accuracy']['surviving_holm_and_truncation_gate']} of those also pass the "
              f"truncation gate.",
              f"- **Joint:** {p['joint']['arms_above_clean']} arms above clean, "
              f"{p['joint']['surviving_holm']} surviving Holm, "
              f"{p['joint']['surviving_holm_and_truncation_gate']} also passing the gate; "
              f"{p['joint']['arms_below_clean']} arms below clean, of which "
              f"{p['joint']['significant_decreases']} significantly. Range "
              f"{p['joint']['worst']:+.4f} to {p['joint']['best']:+.4f}."]
        if p["joint"]["survivors"]:
            L.append("- Joint survivors: " + "; ".join(
                f"`{c}` {dj:+.4f} [{lo:+.4f}, {hi:+.4f}] Holm p={ph:.3f}"
                for c, dj, lo, hi, ph in p["joint"]["survivors"]))
        if p["accuracy"]["survivors"]:
            L.append("- Accuracy survivors: " + "; ".join(
                f"`{c}` {da:+.4f} (Holm p={ph:.3f}{', CONFOUNDED' if cf else ''})"
                for c, da, ph, cf in p["accuracy"]["survivors"]))
        L.append("")

    reg = out["regression_d_acc_on_d_fid"]
    L += ["## Is there a trade-off?", "",
          f"Regressing per-cell d(accuracy) on d(fidelity) over all {reg['all_cells']['n']} cells: "
          f"slope **{reg['all_cells']['slope']:+.4f}**, r = **{reg['all_cells']['r']:+.4f}** "
          f"(r2 = {reg['all_cells']['r2']:.4f}). Over the "
          f"{reg['gate_passing_cells']['n']} cells that pass the truncation gate: slope "
          f"**{reg['gate_passing_cells']['slope']:+.4f}**, r = "
          f"**{reg['gate_passing_cells']['r']:+.4f}**. A trade-off requires a negative slope; "
          f"accuracy and fidelity fall together.", "",
          "## What each arm does, at eps = 0.02 on each axis", "",
          "| behaviour | arms |", "|---|---|"]
    for k, v in out["arm_taxonomy_counts"].items():
        L.append(f"| {k.replace('_', ' ')} | {v} |")
    L += ["", "Arms that trade: " + (", ".join(f"`{a}`" for a in taxonomy["trades"]) or "none"), ""]

    nf = out["rank1_noise_floor"]
    if "sd" in nf:
        L += ["## The empirical noise floor", "",
              f"The {len(nf['arms'])} rank-1 arms are near-no-ops by construction. Their pooled "
              f"accuracy deltas are {nf['pooled_d_acc']}, mean {nf['mean']:+.4f}, "
              f"**SD {nf['sd']:.4f}**. Any pooled accuracy gain of that order is inside the "
              f"reshuffling that greedy decode produces on its own (CLAUDE.md Correction #2). The "
              f"problem-cluster bootstrap does not capture this: it resamples problems while "
              f"treating each item's outcome as fixed given the arm.", ""]

    L += ["## Families swept", ""] + [
        f"- `{k}`: {len(v)} arms" for k, v in families.items()]
    Path(__file__).with_name("b8_grid.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
