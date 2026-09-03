#!/usr/bin/env python
"""Figures for the E3 rank sweep, generated from the CSVs. No hand-edited numbers.

  fig_rho_rank_<mode>_<tag>.pdf   rho vs LAYER, one panel per recipe (alg1 | diffpca), one line
                                  per rank. The trough is the point of the left panel; the right
                                  panel is where the rank axis lives, since alg1 stops at L-1.

  fig_rank_curve_<mode>_<tag>.pdf rho vs RANK at the trough layer -- the "how much does another
                                  direction buy you" read, plotted as excess over the measured
                                  random floor so high rank is not flattered.

Sources: results/E3/<tag>/E3_rank_sweep_{math,mgsm}_<tag>_n<N>.csv (scripts/e3_rank_sweep.py)

Design notes (kept deliberately, do not "tidy" these away):
  * Rank is an ORDERED variable, so it gets a sequential colormap (viridis, dark = low rank),
    not the categorical hues used for the E8/E9 arm families. Reading a rank ladder off three
    categorical colours is exactly the mistake this avoids.
  * The random floor is drawn per rank as a faint dotted line on the layer panels, and is
    SUBTRACTED on the rank-curve figure. rho ~ r/d, so the floor moves from 0.003 at r=10 to
    0.028 at r=100 (d=3584) -- raw rho-vs-rank would flatter high rank for free.
  * alg1 is capped at L-1 = 10 by construction, so its panel simply carries fewer lines. That
    asymmetry is the finding; do not pad it to match diffpca.
  * math and mgsm are NEVER put on a shared y-axis by this script, and each figure states its
    corpus in the title. MGSM vectors are out of the fitting domain, so B's lower absolute level
    means nothing on its own -- only the shape over depth and the ordering across ranks transfer.
  * Print figures: one light surface, no dark variant.

Usage:
    python paper/workshop/figures/make_figs_e3rank.py                 # every CSV it can find
    python paper/workshop/figures/make_figs_e3rank.py <path-to-csv>   # just this one
"""
from __future__ import annotations

import glob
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

# src/trough.py is deliberately dependency-free (no torch, no config) precisely so this script,
# which runs under a plotting interpreter, can share the ONE trough rule with the sweep and with
# extract_trough.py. Three copies of that rule is what let Qwen3-8B report layer 1 three times.
_ROOT = next(p for p in [pathlib.Path.cwd(), *pathlib.Path.cwd().parents]
             if (p / "src" / "trough.py").exists())
sys.path.insert(0, str(_ROOT / "src"))
from trough import depth, interior_trough  # noqa: E402

E3 = pathlib.Path(os.environ.get("E3_DIR", "results/E3"))
OUT = pathlib.Path(__file__).parent / "E3"   # per-experiment subdir; \graphicspath in
OUT.mkdir(parents=True, exist_ok=True)          # main.tex lists it, so .tex keeps bare names

INK, INK2, GRID = "#0b0b0b", "#52514e", "#d8d7d2"
RECIPES = ("alg1", "diffpca")
CORPUS = {"math": "MATH, held-out problems", "mgsm": "MGSM (cross-corpus; subspace never saw it)"}


def _style(ax):
    ax.grid(True, color=GRID, lw=0.6, alpha=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)


def _rank_colors(ranks):
    """Sequential, dark = low rank. Rank is ordered; categorical hues would misread."""
    cmap = plt.get_cmap("viridis")
    return {r: cmap(0.08 + 0.84 * i / max(len(ranks) - 1, 1)) for i, r in enumerate(sorted(ranks))}


def _trough_layer(df) -> int:
    """The alg1 r=10 INTERIOR argmin — the same rule scripts/extract_trough.py uses, so the
    figure, the printed read-out and the band placement cannot disagree. Falls back to diffpca
    r=10 if alg1 is absent.

    Interior, not global: on Qwen3-8B the global argmin is layer 1, which put the trough marker
    at 3% depth AND computed the entire rank-curve panel there. See src/trough.py."""
    for name in ("alg1", "diffpca"):
        sub = df[(df.subspace == name) & (df["rank"] == 10)]
        if not sub.empty:
            layer, _v, g_layer, _gv = interior_trough(sub.layer.tolist(),
                                                      sub.rho_perprompt.tolist())
            if g_layer != layer:
                print(f"  note: global argmin is L{g_layer} ({depth(g_layer, sub.layer.tolist()):.0%} "
                      f"depth) — using interior trough L{layer}")
            return int(layer)
    return int(df.layer.median())


def fig_rho_by_layer(df, mode: str, tag: str) -> pathlib.Path:
    """rho vs layer, one panel per recipe, one line per rank."""
    ranks = sorted(df["rank"].unique())
    colors = _rank_colors(ranks)
    n_layers = int(df.layer.max()) + 1
    trough = _trough_layer(df)

    fig, axes = plt.subplots(1, len(RECIPES), figsize=(11, 4.2), sharey=True)
    for ax, name in zip(axes, RECIPES):
        sub = df[df.subspace == name]
        if sub.empty:
            ax.set_visible(False)
            continue
        present = sorted(sub["rank"].unique())
        for r in present:
            row = sub[sub["rank"] == r].sort_values("layer")
            ax.plot(row.layer, row.rho_perprompt, "-", color=colors[r], lw=1.7, zorder=3)
        # the floor at the largest rank shown — the most generous case, so the honest one to draw
        fl = df[(df.subspace == "random") & (df["rank"] == max(present))].sort_values("layer")
        if not fl.empty:
            ax.plot(fl.layer, fl.rho_perprompt, ":", color=INK2, lw=1.1, zorder=2)
        ax.axvline(trough, color=INK2, ls="--", lw=0.9, alpha=0.7, zorder=1)
        cap = " (capped at L−1 = 10 by construction)" if name == "alg1" else ""
        ax.set_title(f"{name}{cap}", fontsize=10, color=INK)
        ax.set_xlabel("layer", fontsize=9, color=INK2)
        _style(ax)
    axes[0].set_ylabel(r"captured fraction $\rho$ (held-out, mean over 55 pairs)",
                       fontsize=9, color=INK2)
    axes[0].set_ylim(0, 1)

    handles = [Line2D([], [], color=colors[r], lw=1.7, label=f"r={r}") for r in ranks]
    handles.append(Line2D([], [], color=INK2, ls=":", lw=1.1, label="random floor (top rank)"))
    handles.append(Line2D([], [], color=INK2, ls="--", lw=0.9, label=f"trough (L{trough})"))
    fig.legend(handles=handles, loc="center right", frameon=False, fontsize=8,
               bbox_to_anchor=(1.005, 0.5))
    fig.suptitle(rf"E3 · $\rho$ vs layer vs rank — {tag} · {CORPUS.get(mode, mode)}",
                 fontsize=11, color=INK, y=0.99)
    fig.tight_layout(rect=(0, 0, 0.88, 0.96))
    out = OUT / f"fig_rho_rank_{mode}_{tag}"
    for ext in ("pdf", "png"):
        fig.savefig(f"{out}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {out}.pdf / .png   ({n_layers} layers, ranks {ranks}, trough L{trough})")
    return out


def fig_rank_curve(df, mode: str, tag: str) -> pathlib.Path:
    """rho vs rank at the trough layer, as excess over the measured random floor.

    This is the "does r=1 -> 10 buy anything" panel. Excess, not raw rho: the floor rises with
    rank, so raw values reward high rank for dimensionality alone.
    """
    trough = _trough_layer(df)
    at = df[df.layer == trough]
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    marks = {"alg1": "o", "diffpca": "s"}
    for name in RECIPES:
        sub = at[at.subspace == name].sort_values("rank")
        if sub.empty:
            continue
        ax.plot(sub["rank"], sub.rho_excess, marks[name] + "-", ms=5, lw=1.7,
                color=INK if name == "alg1" else "#2a78d6", label=name, zorder=3)
    ax.axvline(10, color=INK2, ls="--", lw=0.9, alpha=0.7, zorder=1)
    # Anchored in axes fraction, not data: the y limit is not settled until autoscale finishes,
    # and a data-space anchor put this label straight through the diffpca marker at r=20.
    ax.annotate("L−1 = 10\n(alg1 stops here)", xy=(10, 1.0),
                xycoords=("data", "axes fraction"),
                xytext=(4, -4), textcoords="offset points", va="top",
                fontsize=7.5, color=INK2,
                bbox=dict(fc="white", ec="none", alpha=0.75, pad=1.0))
    ax.set_xscale("log")
    ax.set_xticks(sorted(df["rank"].unique()))
    ax.get_xaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
    ax.set_xlabel("rank (log scale)", fontsize=9, color=INK2)
    ax.set_ylabel(r"$\rho$ − random floor at the same rank", fontsize=9, color=INK2)
    ax.set_title(rf"E3 · what another direction buys, at the trough (L{trough})"
                 f"\n{tag} · {CORPUS.get(mode, mode)}", fontsize=10, color=INK)
    ax.legend(frameon=False, fontsize=8)
    _style(ax)
    fig.tight_layout()
    out = OUT / f"fig_rank_curve_{mode}_{tag}"
    for ext in ("pdf", "png"):
        fig.savefig(f"{out}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {out}.pdf / .png")
    return out


def _parse(path: pathlib.Path) -> tuple[str, str]:
    """(mode, model_tag) from E3_rank_sweep_<mode>_<tag>_n<N>.csv."""
    stem = path.stem
    body = stem[len("E3_rank_sweep_"):]
    mode, rest = body.split("_", 1)
    tag = rest.rsplit("_n", 1)[0]
    return mode, tag


# Emphasis, not decoration: the operating point is drawn heaviest, and the architecturally
# identical control next to it. Distinct markers so the contrast survives greyscale.
CROSS = {
    "Qwen2.5-7B-Instruct":        ("#c8481f", "o", 2.6, "Qwen2.5-7B  (operating point)"),
    "DeepSeek-R1-Distill-Qwen-7B": ("#1f6fb4", "s", 2.0, "R1-Distill-7B  (same architecture)"),
    "Qwen3-8B":                   ("#4f8a2e", "^", 2.0, "Qwen3-8B"),
}


def fig_cross_model(frames: dict, mode: str) -> pathlib.Path | None:
    """rho vs RELATIVE DEPTH, one line per model, at the protocol arm (alg1, rank 10).

    Relative depth on the x-axis, not raw layer: the models are 28, 36 and 28 layers deep, and
    the claim is that the trough sits at the same *fraction* of the stack in all of them. Raw
    layer numbers would make three troughs at 59-67% look like three different findings.

    rho is NOT normalized per model. Qwen3-8B genuinely sits higher and troughs shallower, and
    flattening that to compare shapes would hide a real difference in how dispersed its language
    geometry is. The shape claim is carried by the trough markers and the step annotation instead.
    """
    have = [t for t in CROSS if t in frames]
    if len(have) < 2:
        return None
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    note = []
    for tag in have:
        df = frames[tag]
        a = df[(df.subspace == "alg1") & (df["rank"] == 10)].sort_values("layer")
        layers, rho = a.layer.tolist(), a.rho_perprompt.tolist()
        span = max(layers)
        t_layer, t_val, _g, _gv = interior_trough(layers, rho)
        colour, marker, lw, label = CROSS[tag]
        ax.plot([l / span for l in layers], rho, color=colour, lw=lw, marker=marker, ms=3.6,
                label=label, zorder=3)
        ax.plot([t_layer / span], [t_val], marker=marker, ms=11, mfc="none", mec=colour,
                mew=2.0, zorder=4)
        # Two ways to say "abrupt", because sigma alone misleads here. Qwen3-8B LOOKS steep on
        # this axis, but it spends three layers climbing; Qwen2.5-7B spends one. The share of the
        # three-layer recovery banked in the first layer separates them (86% vs 22% vs 1-6%) and
        # is stable across both corpora, where sigma is not.
        ser = a.set_index("layer").rho_perprompt
        d = ser.diff()
        step = d.get(t_layer + 1, float("nan"))
        sd = d.drop(index=[i for i in [t_layer + 1] if i in d.index]).std()
        r1, r3 = ser.get(t_layer + 1, float("nan")) - ser[t_layer], ser.get(t_layer + 3, float("nan")) - ser[t_layer]
        share = (r1 / r3 * 100) if r3 and r3 == r3 and abs(r3) > 1e-9 else float("nan")
        note.append(f"{label.split('  ')[0]}: L{t_layer} ({t_layer/span:.0%})   "
                    f"step {step:+.3f} ({step/sd:.1f}$\\sigma$)   "
                    f"{share:.0f}% of recovery in 1 layer")
    ax.axvspan(0.55, 0.70, color="#000000", alpha=0.045, zorder=0)
    # Mid-height: the legend occupies the bottom of the band and the per-model note the top.
    ax.text(0.625, 0.30, "55-70%\ndepth", ha="center", fontsize=8, color=INK2,
            linespacing=1.4, transform=ax.get_xaxis_transform())
    ax.text(0.02, 0.975, "\n".join(note), transform=ax.transAxes, va="top", fontsize=8.5,
            color=INK, linespacing=1.5)
    ax.set_xlabel("relative depth  (layer / final layer)")
    ax.set_ylabel(r"captured fraction $\rho$   (alg1, rank 10, held-out)")
    ax.set_ylim(0, 1)
    ax.set_xlim(-0.02, 1.02)
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    ax.set_title(rf"E3 · the trough is universal, the step is not — {CORPUS.get(mode, mode)}",
                 fontsize=11, color=INK)
    _style(ax)
    fig.tight_layout()
    out = OUT / f"fig_rho_cross_model_{mode}"
    for ext in ("pdf", "png"):
        fig.savefig(f"{out}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {out}.pdf / .png   ({len(have)} models: {', '.join(have)})")
    return out


def main(argv: list[str]) -> int:
    paths = ([pathlib.Path(a) for a in argv[1:]] if len(argv) > 1
             else sorted(pathlib.Path(p) for p in glob.glob(str(E3 / "*" / "E3_rank_sweep_*.csv"))))
    if not paths:
        print(f"no E3 rank-sweep CSVs under {E3}/ — run the `sweep` phase first.", file=sys.stderr)
        return 3
    frames: dict[str, dict] = {}
    for p in paths:
        if not p.exists():
            print(f"missing: {p}", file=sys.stderr)
            return 3
        mode, tag = _parse(p)
        if mode not in CORPUS:
            # e3_rank_sweep.py also writes a per-pair side file. It is named E3_pairrho_* precisely
            # so it does not match the glob above, but a future sibling might — skip rather than
            # emit a figure titled with a garbage mode.
            print(f"  skipping {p.name}: unrecognized mode {mode!r}")
            continue
        df = pd.read_csv(p)
        print(f"{p}  ({len(df)} rows, mode={mode}, tag={tag})")
        fig_rho_by_layer(df, mode, tag)
        fig_rank_curve(df, mode, tag)
        frames.setdefault(mode, {})[tag] = df
    for mode, by_tag in sorted(frames.items()):
        fig_cross_model(by_tag, mode)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
