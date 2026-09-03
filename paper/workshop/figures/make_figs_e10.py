#!/usr/bin/env python
"""Figures for E10 (probe erasure), generated from the CSV. No hand-edited numbers.

  fig_e10_layer_<tag>   Figure 1 — probe accuracy vs LAYER, frozen vs retrained, one panel per
                        recipe, at rank 10 / lambda 1. The gap between the two lines is the
                        result: frozen at the floor while retrained recovers means the language
                        signal was displaced, not erased.
  fig_e10_rank_<tag>    Figure 2 — FROZEN accuracy vs RANK at the trough, all four subspaces
                        (retrained is saturated at ~1.0 and carries no signal; see _line_panel).
                        The `random` line is what dimensionality alone costs; a recipe that only
                        matches it has erased nothing in particular.
  fig_e10_dose_<tag>    Figure 3 — FROZEN accuracy vs LAMBDA at the trough, rank 10.

Source: results/E10/<tag>/E10_probe_erasure_<tag>.csv (scripts/e10_probe_erasure.py)

Design notes (kept deliberately, do not "tidy" these away):
  * The chance band is the MEASURED label-permutation floor from the CSV, not the analytic 1/11.
    Everything is read against it, so it is drawn on every panel.
  * Frozen and retrained get different colours AND different markers — the distinction is the
    whole figure, and it has to survive greyscale.
  * Clean (unedited) accuracy is a dashed reference line, never a bar: the comparison of interest
    is arm-vs-control at matched rank, not arm-vs-clean.
  * alg1 stops at rank 10 by construction, so its line in Figure 2 simply ends. Do not pad it.
  * Print figures: one light surface, no dark variant.

Usage:
    python paper/workshop/figures/make_figs_e10.py [path-to-csv ...]
"""
from __future__ import annotations

import glob
import json
import os
import pathlib
import sys

import matplotlib as mpl
import numpy as np
import pandas as pd

mpl.use("Agg")
import matplotlib.pyplot as plt

from matplotlib.lines import Line2D

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import paperstyle  # noqa: E402

# This script previously set no font at all, so its figures came out in matplotlib's DejaVu Sans
# against the paper's Times, in Type 3. paperstyle fixes both; see its docstring.
paperstyle.assert_serif_available()
paperstyle.apply()

E10 = pathlib.Path(os.environ.get("E10_DIR", "results/E10"))
OUT = pathlib.Path(__file__).parent / "E10"   # per-experiment subdir; \graphicspath in
OUT.mkdir(parents=True, exist_ok=True)          # main.tex lists it, so .tex keeps bare names

INK, INK2, GRID = "#0b0b0b", "#52514e", "#d8d7d2"
BLUE, ORANGE, AQUA, PLUM = "#2a78d6", "#eb6834", "#1baf7a", "#8b5fbf"
KIND = {"frozen": (ORANGE, "o"), "retrained": (BLUE, "s")}
SUB = {"alg1": (INK, "o"), "diffpca": (BLUE, "s"), "pooled": (AQUA, "^"), "random": (PLUM, "D")}
RECIPES = ("alg1", "diffpca")


def _anchor(df, tag):
    """The layer the run was ANCHORED at, plus a disclosure when the repo now disagrees.

    `trough_layer` in the CSV is the anchor the probe job was *launched* with, and the rank and
    lambda ladders were only computed there — so it cannot be retargeted after the fact by reading
    a different layer, the way the layer sweep can. Qwen3-8B was launched at L20 from the stale
    pre-`enable_thinking` headline CSV; `results/shared/trough_Qwen3-8B.json` now says L21 (see
    CLAUDE.md Correction #8). Rather than relabel a panel with a layer it does not contain, the
    figure keeps the honest anchor and says so on its face.
    """
    anchor = int(df.trough_layer.iloc[0])
    j = pathlib.Path("results/shared") / f"trough_{tag}.json"
    if j.exists():
        cur = int(json.loads(j.read_text())["trough_layer"])
        if cur != anchor:
            return anchor, (f"anchored at L{anchor}; the current-cache trough is L{cur} "
                            f"— ladders exist only at the anchor, so this is not retargetable")
    return anchor, ""


def _note(fig, text, y=-0.055):
    # `y` is passed explicitly because Figure 1 carries a three-column legend below the axes and
    # the note has to clear it; the single-panel figures have nothing under them.
    if text:
        fig.text(0.5, y, text, ha="center", fontsize=7.5, color=INK2, style="italic")


def _style(ax):
    ax.grid(True, color=GRID, lw=0.6, alpha=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)


def _floor_band(ax, df, layers=None):
    """The measured permutation floor. A band, because it varies a little across layers."""
    f = df if layers is None else df[df.layer.isin(layers)]
    lo, hi = float(f.acc_floor.min()), float(f.acc_floor.max())
    ax.axhspan(lo, max(hi, lo + 0.004), color=GRID, alpha=0.9, zorder=0)


def _save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {OUT / name}.pdf / .png")


def fig_layer(df, tag):
    arms = df[(df["rank"] == 10) & (df.lam == 1.0) & (df.subspace.isin(RECIPES))]
    if arms.empty:
        print("  (no rank-10 / lam-1 rows — skipping Figure 1)")
        return
    clean = df[df.subspace == "clean"].sort_values("layer")
    trough, note = _anchor(df, tag)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True)
    for ax, name in zip(axes, RECIPES):
        sub = arms[arms.subspace == name]
        _floor_band(ax, df, sorted(sub.layer.unique()))
        ax.plot(clean.layer, clean.acc, ls=(0, (4, 2)), color=INK2, lw=1.4, zorder=2)
        for kind, (c, m) in KIND.items():
            row = sub[sub.probe_kind == kind].sort_values("layer")
            ax.plot(row.layer, row.acc, "-", marker=m, color=c, lw=2, ms=3.4, zorder=3)
        ax.axvline(trough, color=INK2, ls="--", lw=0.9, alpha=0.7, zorder=1)
        ax.set_title(name, fontsize=10.5, color=INK)
        ax.set_xlabel("layer (edit and probe at the same layer)", fontsize=9, color=INK2)
        _style(ax)
    axes[0].set_ylabel("language-probe accuracy", fontsize=9.5, color=INK2)
    axes[0].set_ylim(0, 1)
    h = [Line2D([], [], color=INK2, ls=(0, (4, 2)), lw=1.4, label="clean (no ablation)"),
         Line2D([], [], color=ORANGE, marker="o", lw=2, ms=4, label="frozen (trained on clean)"),
         Line2D([], [], color=BLUE, marker="s", lw=2, ms=4, label="retrained (trained on ablated)"),
         Line2D([], [], color=GRID, lw=7, label="permutation floor"),
         Line2D([], [], color=INK2, ls="--", lw=0.9, label=f"trough (L{trough})")]
    fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, fontsize=8.5,
               bbox_to_anchor=(0.5, -0.10))
    fig.suptitle(f"E10 · does ablation erase language, or move it? — {tag} · rank 10, λ=1",
                 fontsize=11, color=INK, y=1.02)
    _note(fig, note, y=-0.20)
    fig.tight_layout()
    _save(fig, f"fig_e10_layer_{tag}")


def _line_panel(df, tag, *, xcol, xlabel, fname, title, logx, subset, probe="frozen"):
    # `probe` defaults to FROZEN, not retrained. Retrained is pinned at >=0.9993 in all 127 cells
    # of this run -- the 11-way task is solvable from script identity alone, so clean is 1.0000 at
    # every layer including layer 0. Plotting retrained here drew four subspaces as one flat line
    # at the top of an empty axis. The frozen arm is the only one that moves; retrained is kept as
    # a reference line, because the GAP between them is the result.
    sub = subset[subset.probe_kind == probe]
    if sub.empty:
        print(f"  (no rows for {fname} — skipping)")
        return
    trough, note = _anchor(df, tag)
    fig, ax = plt.subplots(figsize=(6.4, 4.3))
    _floor_band(ax, df, [trough])
    cl = df[(df.subspace == "clean") & (df.layer == trough)]
    if not cl.empty:
        ax.axhline(float(cl.acc.iloc[0]), ls=(0, (4, 2)), color=INK2, lw=1.4, zorder=2)
    ret = subset[subset.probe_kind == "retrained"].acc
    if probe != "retrained" and not ret.empty:
        ax.axhline(float(ret.mean()), color=INK, lw=2.2, zorder=4)
        ax.text(0.5, float(ret.mean()) - 0.055, f"retrained, every subspace (mean {ret.mean():.4f})",
                transform=ax.get_yaxis_transform(), ha="center", fontsize=7.5, color=INK)
    for name, (c, m) in SUB.items():
        row = sub[sub.subspace == name].sort_values(xcol)
        if row.empty:
            continue
        ax.plot(row[xcol], row.acc, "-", marker=m, color=c, lw=1.8, ms=5, label=name, zorder=3)
    if logx:
        ax.set_xscale("log")
        ticks = sorted(sub[xcol].unique())
        ax.set_xticks(ticks)
        ax.get_xaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
    ax.set_xlabel(xlabel, fontsize=9, color=INK2)
    ax.set_ylabel(f"{probe}-probe accuracy", fontsize=9.5, color=INK2)
    ax.set_ylim(0, 1.10)
    ax.set_title(f"{title} — {tag}, trough L{trough}", fontsize=10.5, color=INK)
    ax.legend(frameon=False, fontsize=8)
    _style(ax)
    _note(fig, note)
    fig.tight_layout()
    _save(fig, fname)


def fig_rank(df, tag):
    trough, _ = _anchor(df, tag)
    _line_panel(df, tag, xcol="rank", xlabel="rank ablated (log scale)",
                fname=f"fig_e10_rank_{tag}", logx=True,
                title="E10 · how many dimensions erasure needs (λ=1)",
                subset=df[(df.layer == trough) & (df.lam == 1.0) & (df.subspace != "clean")])


def fig_dose(df, tag):
    trough, _ = _anchor(df, tag)
    _line_panel(df, tag, xcol="lam", xlabel="λ (ablation strength)",
                fname=f"fig_e10_dose_{tag}", logx=False,
                title="E10 · how hard a push erasure needs (rank 10)",
                subset=df[(df.layer == trough) & (df["rank"] == 10) & (df.subspace != "clean")])


def main(argv):
    paths = ([pathlib.Path(a) for a in argv[1:]] if len(argv) > 1
             else sorted(pathlib.Path(p) for p in glob.glob(str(E10 / "*" / "E10_probe_erasure_*.csv"))))
    if not paths:
        print(f"no E10 CSVs under {E10}/ — run the `probe` phase first.", file=sys.stderr)
        return 3
    for p in paths:
        df = pd.read_csv(p)
        tag = str(df.model_tag.iloc[0])
        print(f"{p}  ({len(df)} rows, tag={tag})")
        fig_layer(df, tag)
        fig_rank(df, tag)
        fig_dose(df, tag)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
