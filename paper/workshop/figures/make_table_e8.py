#!/usr/bin/env python
"""Table 1 for the workshop paper, generated from results/E8 -- no hand-entered numbers.

Per-language accuracy / response fidelity / joint for two representative models:
  Qwen2.5-7B  -- the in-language baseline, where the trade runs accuracy <- language
  gemma-2-2b  -- the mirror case, whose untouched baseline already answers in English

Writes tab_perlang.tex (a booktabs tabular, no float wrapper -- the section supplies that).

Usage: python paper/workshop/figures/make_table_e8.py
"""
from __future__ import annotations

import pathlib

import pandas as pd

E8 = pathlib.Path("results/E8")
OUT = pathlib.Path(__file__).parent / "tab_perlang.tex"

MODELS = [("Qwen2.5-7B-Instruct", "Qwen2.5-7B"), ("gemma-2-2b-it", "gemma-2-2b")]
ARMS = [("clean", "no intervention"), ("alg1_tuned", r"\AlgOne{} projection"),
        ("diffpca_tuned", r"\DiffPCA{} projection"), ("leace_tuned", r"\LEACE{}"),
        ("wiener_tuned", r"\Wiener{}")]
LANGS = ["en", "de", "es", "fr", "ja", "ru", "zh", "bn", "sw", "th"]
LOW = {"bn", "sw", "th"}


def fmt(acc: float, joint: float) -> str:
    """joint, with the accuracy it would have scored in parentheses. Both always shown: the gap
    between them IS the finding, so it should not need conditional formatting to be visible."""
    return f"{joint:.2f}\\,\\small{{({acc:.2f})}}"


def block(tag: str, short: str) -> list[str]:
    d = pd.read_csv(E8 / f"joint_perlang_{tag}.csv")
    arms = [(a, lab) for a, lab in ARMS if not d[d.cond == a].empty]
    out = [rf"\multicolumn{{{len(arms)+1}}}{{l}}{{\emph{{{short}}}}} \\"]
    for l in LANGS + ["AVG"]:
        cells = []
        for arm, _ in arms:
            g = d[d.cond == arm].set_index("lang")
            rows = g.loc[[x for x in LANGS if x in g.index]] if l == "AVG" else (
                g.loc[[l]] if l in g.index else None)
            cells.append("--" if rows is None else fmt(rows.acc.mean(), rows.joint.mean()))
        name = r"\textbf{AVG}" if l == "AVG" else (rf"{l}$^\dagger$" if l in LOW else l)
        out.append(f"{name} & " + " & ".join(cells) + r" \\")
        if l == LANGS[-1]:
            out.append(r"\cmidrule(lr){1-%d}" % (len(arms) + 1))
    return out, arms


def main() -> None:
    blocks, arms = [], None
    for tag, short in MODELS:
        if (E8 / f"joint_perlang_{tag}.csv").exists():
            b, arms = block(tag, short)
            blocks.append(b)
    labels = [lab for _, lab in arms]
    lines = [r"\begin{tabular}{l" + "r" * len(arms) + "}", r"\toprule",
             "lang & " + " & ".join(labels) + r" \\", r"\midrule"]
    for i, b in enumerate(blocks):
        lines += b
        if i < len(blocks) - 1:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    OUT.write_text("\n".join(lines) + "\n")
    print(f"  wrote {OUT}")


if __name__ == "__main__":
    main()
