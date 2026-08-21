#!/usr/bin/env python
"""Figures for the workshop paper, generated from the E8 CSVs. No hand-edited numbers.

  fig_joint.pdf     Figure 1 -- paired Delta(joint) vs the untouched model, per model x arm,
                    high- and low-resource pools, problem-cluster bootstrap CIs.
                    Source: results/E8/joint_summary.csv  (scripts/e8_joint_metric.py)

  fig_frontier.pdf  Figure 2 -- the dev accuracy-fidelity frontier. Every lambda candidate in
                    the sweep is one point; the top-right box is "this arm keeps its own accuracy
                    AND stays in the target language".
                    Source: results/E8/searchlogs/<model>.csv (the full candidate sets)

Design notes (kept deliberately, do not "tidy" these away):
  * Three categorical hues only, validated all-pairs for CVD and normal-vision separation
    (blue / orange / aqua). Identity is never colour-alone -- every family also has its own
    marker shape, so the figures survive greyscale printing.
  * Hollow marker = CI includes zero, matching the convention already used in the E7 figures.
  * Print figures: one light surface, no dark variant.

Usage: python paper/workshop/figures/make_figs_e8.py
"""
from __future__ import annotations

import os
import pathlib

import matplotlib as mpl
import numpy as np
import pandas as pd

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

E8 = pathlib.Path(os.environ.get("E8_DIR", "results/E8"))
OUT = pathlib.Path(__file__).parent

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#d8d7d2"

# arm -> (display name, family). Family drives colour AND marker.
ARMS = {
    "alg1_tuned":    ("Alg1 projection",    "projection"),
    "diffpca_tuned": ("DiffPCA projection", "projection"),
    "leace_tuned":   ("LEACE",              "operator"),
    "wiener_tuned":  ("Wiener",             "operator"),
    "shrink_tuned":  ("shrink (control)",   "control"),
}
FAM = {"projection": (BLUE, "o"), "operator": (ORANGE, "s"), "control": (AQUA, "^")}
MODELS = ["gemma-2-2b-it", "Qwen2.5-3B-Instruct", "Qwen2.5-7B-Instruct",
          "Llama-3.1-8B-Instruct", "Mistral-7B-Instruct-v0.3", "Phi-3.5-mini-instruct"]
SHORT = {"gemma-2-2b-it": "gemma-2-2b", "Qwen2.5-3B-Instruct": "Qwen2.5-3B",
         "Qwen2.5-7B-Instruct": "Qwen2.5-7B", "Llama-3.1-8B-Instruct": "Llama-3.1-8B",
         "Mistral-7B-Instruct-v0.3": "Mistral-7B", "Phi-3.5-mini-instruct": "Phi-3.5-mini"}

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8, "axes.labelsize": 8.5, "axes.titlesize": 9,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.edgecolor": INK2, "axes.linewidth": 0.6,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "figure.dpi": 200, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def save(fig, stem: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{stem}.{ext}")
    plt.close(fig)
    print(f"  wrote {OUT/stem}.pdf / .png")


# ------------------------------------------------------------------ Figure 1

def fig_joint() -> None:
    s = pd.read_csv(E8 / "joint_summary.csv")
    # shrink is the energy-matched control: discussed in the text, dropped from the float to keep
    # the figure inside a 4-page budget. Set E8_FIG_ARMS to override.
    fig_arms = [a for a in ARMS if a != "shrink_tuned"]
    if os.environ.get("E8_FIG_ARMS"):
        fig_arms = os.environ["E8_FIG_ARMS"].split(",")
    s = s[s.cond.isin(fig_arms)]
    # a header row per model gives clean vertical grouping with no label collisions
    rows: list[tuple[str, str | None]] = []
    for m in MODELS:
        arms = [a for a in fig_arms if not s[(s.model == m) & (s.cond == a)].empty]
        if arms:
            rows.append((m, None))
            rows += [(m, a) for a in arms]
    y = {ra: i for i, ra in enumerate(reversed(rows))}

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 0.130 * len(rows) + 1.05), sharey=True,
                             sharex=True)
    for ax, pool, title in zip(axes, ("high", "low"),
                               ("High-resource (de en es fr ja ru zh)",
                                "Low-resource (bn sw th)")):
        ax.axvline(0, color=INK2, lw=0.8, zorder=1)
        for (m, a), yi in y.items():
            if a is None:
                continue
            r = s[(s.model == m) & (s.cond == a) & (s.pool == pool)]
            if r.empty or pd.isna(r.d_joint_vs_clean.iloc[0]):
                continue
            r = r.iloc[0]
            col, mk = FAM[ARMS[a][1]]
            sig = not (r.d_joint_vs_clean_lo <= 0 <= r.d_joint_vs_clean_hi)
            ax.plot([r.d_joint_vs_clean_lo, r.d_joint_vs_clean_hi], [yi, yi],
                    color=col, lw=1.6, alpha=0.75, solid_capstyle="round", zorder=2)
            ax.plot(r.d_joint_vs_clean, yi, mk, ms=4.6, zorder=3,
                    color=col if sig else "white", mec=col, mew=1.1)
        for i, m in enumerate(MODELS):
            ys = [v for (mm, _), v in y.items() if mm == m]
            if ys and i % 2 == 0:
                ax.axhspan(min(ys) - 0.5, max(ys) + 0.5, color=GRID, alpha=0.25, zorder=0)
        ax.set_title(title, color=INK)
        ax.set_xlabel(r"$\Delta$ joint accuracy vs. no intervention")
        ax.grid(axis="x", color=GRID, lw=0.5, alpha=0.7, zorder=0)
        ax.set_axisbelow(True)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)

    axes[0].set_yticks(list(y.values()))
    axes[0].set_yticklabels([SHORT[m] if a is None else f"   {ARMS[a][0]}"
                            for (m, a) in y.keys()])
    for tick, (m, a) in zip(axes[0].get_yticklabels(), y.keys()):
        if a is None:
            tick.set_fontweight("bold")
            tick.set_color(INK)
    axes[0].set_ylim(-0.7, len(rows) - 0.3)
    axes[0].tick_params(axis="y", length=0)

    fams_shown = [ARMS[a][1] for a in fig_arms if a in ARMS]
    legend_for = [("mean-span / DiffPCA projection", "projection"),
                  ("whitened operator (LEACE, Wiener)", "operator"),
                  ("energy-matched control", "control")]
    handles = [Line2D([], [], color=FAM[f][0], marker=FAM[f][1], ls="-", lw=1.6, ms=4.6, label=lab)
               for lab, f in legend_for if f in fams_shown]
    handles.append(Line2D([], [], color=INK2, marker="o", ls="none", ms=4.6,
                          mfc="white", mec=INK2, label="CI includes zero"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles) + 1, frameon=False,
               handlelength=1.6, bbox_to_anchor=(0.55, -0.035))
    fig.subplots_adjust(wspace=0.06)
    save(fig, "fig_joint")


# ------------------------------------------------------------------ Figure 2

def fig_frontier() -> None:
    # the FULL candidate set is the search log; lambda_reselect_* holds only the four picks
    frames = []
    for m in MODELS:
        p = E8 / "searchlogs" / f"{m}.csv"
        if p.exists():
            frames.append(pd.read_csv(p).assign(model=m))
    d = pd.concat(frames, ignore_index=True).rename(columns={"fidelity": "fid"})
    d = d[d.lang.isin(["bn", "sw", "th"])]
    d["family"] = d.cond.map(lambda c: ARMS.get(c, (None, None))[1])
    d = d[d.family.isin(["projection", "operator"])].dropna(subset=["fid", "acc"])
    # Accuracy relative to THAT ARM'S OWN best setting for that model x language. This is the
    # quantity the "you just tuned for accuracy" objection is about: re-tuned with fidelity in
    # the objective, does this arm keep its own accuracy? Normalising against the best across
    # all arms instead would conflate that with which arm wins, so keep it per-arm.
    d["acc_rel"] = d.acc - d.groupby(["model", "lang", "cond"]).acc.transform("max")

    present = [m for m in MODELS if m in set(d.model)]
    fig, axes = plt.subplots(2, 3, figsize=(7.1, 3.5), sharex=True, sharey=True)
    for ax, m in zip(axes.ravel(), present):
        g = d[d.model == m]
        # the target region: keeps the language (fid >= 0.9) AND within 0.02 of the best accuracy
        ax.add_patch(Rectangle((0.9, -0.02), 0.12, 0.06, facecolor=AQUA, alpha=0.13,
                               edgecolor="none", zorder=0))
        ax.axvline(0.9, color=INK2, lw=0.7, ls=(0, (4, 2)), zorder=1)
        ax.axhline(0, color=GRID, lw=0.7, zorder=1)
        for fam in ("projection", "operator"):
            col, mk = FAM[fam]
            gg = g[g.family == fam]
            ax.plot(gg.fid, gg.acc_rel, mk, ms=3.2, mfc=col, mec="white", mew=0.35,
                    alpha=0.85, ls="none", zorder=3 if fam == "operator" else 2)
        ax.set_title(SHORT[m], color=INK)
        # count LANGUAGES whose arm can sit in the box, per family -- mirrors B1's "langs OK"
        def langs_ok(fam: str) -> str:
            gg = g[g.family == fam]
            ok = {l for l in gg.lang.unique()
                  if ((gg.lang == l) & (gg.fid >= 0.9) & (gg.acc_rel >= -0.02)).any()}
            return f"{len(ok)}/{gg.lang.nunique()}"
        ax.text(0.035, 0.025,
                "languages reaching the box\n"
                f"projection {langs_ok('projection')}     operator {langs_ok('operator')}",
                transform=ax.transAxes, fontsize=6.6, color=INK2, ha="left", va="bottom",
                linespacing=1.5,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.9, pad=1.6))
        ax.set_xlim(-0.04, 1.06)
        ax.set_ylim(-0.46, 0.045)   # lower bound leaves a clear band for the annotation
        ax.grid(color=GRID, lw=0.4, alpha=0.6, zorder=0)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    fig.supxlabel("response fidelity on dev", fontsize=8.5, y=0.06)
    fig.supylabel("accuracy, relative to that arm's best setting for the language",
                  fontsize=8.5, x=0.012)
    handles = [Line2D([], [], color=c, marker=mk, ls="none", ms=4.4, mec="white", mew=0.4,
                      label=lab)
               for lab, (c, mk) in [("projection (Alg1, DiffPCA)", FAM["projection"]),
                                    ("whitened operator (LEACE, Wiener)", FAM["operator"])]]
    handles.append(Line2D([], [], color=AQUA, marker="s", ls="none", ms=6, alpha=0.4,
                          mec="none", label=r"keeps language $\wedge$ accuracy"))
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               handlelength=1.2, bbox_to_anchor=(0.55, -0.055))
    fig.subplots_adjust(wspace=0.08, hspace=0.22, bottom=0.14, left=0.105)
    save(fig, "fig_frontier")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig_joint()
    fig_frontier()
