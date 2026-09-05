#!/usr/bin/env python
"""LaTeX tables for the geometry and probe sections, from the committed numbers JSONs.

  tab_trough.tex  -- where each model's capture curve bottoms out, both recipes, both corpora
  tab_probe.tex   -- frozen and retrained probe accuracy at the trough, rank 10, lambda 1

No hand-typed values: both read paper/workshop/numbers/*.json, which are themselves generated from
results/. Regenerate after any of those change.

    python paper/workshop/figures/make_tables_b5b6.py
"""
from __future__ import annotations

import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
NUM = HERE.parent / "numbers"
SHORT = {"Qwen2.5-7B-Instruct": "Qwen2.5-7B", "Qwen3-8B": "Qwen3-8B",
         "DeepSeek-R1-Distill-Qwen-7B": "R1-Distill-7B"}


def trough_table() -> str:
    d = json.load((NUM / "b5_geometry.json").open())
    rows = []
    for tag, modes in d["models"].items():
        for mode in ("math", "mgsm"):
            r = modes[mode]
            ta, td = r["alg1_trough"], r["diffpca_trough"]
            corpus = r"\MATHD{}" if mode == "math" else r"\MGSM{}"
            rows.append(
                f"{SHORT[tag]} & {corpus} & {r['n_layers']} & "
                f"{ta['rho']:.3f} & {td['rho']:.3f} & {ta['layer']} & "
                f"{ta['depth']*100:.0f}\\% & {r['pearson_alg1_diffpca']:.4f} \\\\")
    return "\n".join([
        r"\begin{tabular}{llcccccc}",
        r"\toprule",
        r" & & & \multicolumn{2}{c}{$\captured{\cdot}$ at min.} & & & \\",
        r"\cmidrule(lr){4-5}",
        r"model & corpus & layers & \AlgOne{} & \DiffPCA{} & layer & depth & $r$ \\",
        r"\midrule", *rows, r"\bottomrule", r"\end{tabular}",
    ])


def probe_table() -> str:
    d = json.load((NUM / "b6_probes.json").open())
    name = {"alg1": r"\AlgOne{}", "diffpca": r"\DiffPCA{}",
            "pooled": r"\Pooled{}", "random": r"\Rand{}"}
    rows = []
    for tag, m in d["models"].items():
        if not m["present"]:
            continue
        if rows:
            rows.append(r"\addlinespace")
        rows.append(f"\\multicolumn{{4}}{{l}}{{\\emph{{{SHORT[tag]}}}, layer {m['trough_layer']}, "
                    f"chance {m['floor_at_trough']:.3f}}} \\\\")
        for sub in ("alg1", "diffpca", "pooled", "random"):
            v = m["headline_rank10_lam1_at_trough"].get(sub)
            if not v:
                continue
            rows.append(f"\\quad {name[sub]} & {v['frozen']:.3f} & {v['retrained']:.3f} & "
                        f"{v['frozen'] - v['floor']:+.3f} \\\\")
    return "\n".join([
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"ablated subspace & frozen & retrained & frozen $-$ chance \\",
        r"\midrule", *rows, r"\bottomrule", r"\end{tabular}",
    ])


def main() -> None:
    (HERE / "tab_trough.tex").write_text(trough_table() + "\n")
    (HERE / "tab_probe.tex").write_text(probe_table() + "\n")
    print("wrote tab_trough.tex, tab_probe.tex")


if __name__ == "__main__":
    main()
