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
from matplotlib.patches import Rectangle

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import paperstyle  # noqa: E402

E8 = pathlib.Path(os.environ.get("E8_DIR", "results/E8"))
OUT = pathlib.Path(__file__).parent / "E8"   # per-experiment subdir; \graphicspath in
OUT.mkdir(parents=True, exist_ok=True)          # main.tex lists it, so .tex keeps bare names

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

# Family, fonttype and savefig defaults come from paperstyle so the ACL font rules live in one
# place; only the sizes and inks tuned for a two-column float belong here.
paperstyle.assert_serif_available()
paperstyle.apply(**{
    "font.size": 8, "axes.labelsize": 8.5, "axes.titlesize": 9,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.edgecolor": INK2, "axes.linewidth": 0.6,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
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


# ------------------------------------------------------------------ Figure 3

# Three families, three validated categorical hues. A cross (DiffPCA span fed to a whitened
# operator) is grouped with the operators, since that is the axis it varies. The baseline is ink,
# not a fourth hue: it is a reference, not a series.
TRADEOFF_FAM = {
    "alg1_tuned":                ("mean-span projection", BLUE,   "o"),
    "diffpca_tuned":             ("DiffPCA projection",   ORANGE, "s"),
    "diffpca_raw_tuned":         ("DiffPCA projection",   ORANGE, "s"),
    "leace_tuned":               ("whitened operator",    AQUA,   "^"),
    "wiener_tuned":              ("whitened operator",    AQUA,   "^"),
    "shrink_tuned":              ("whitened operator",    AQUA,   "^"),
    "diffpca_wiener_tuned":      ("whitened operator",    AQUA,   "^"),
    "diffpca_oblique_tuned":     ("whitened operator",    AQUA,   "^"),
    "diffpca_raw_wiener_tuned":  ("whitened operator",    AQUA,   "^"),
    "diffpca_raw_oblique_tuned": ("whitened operator",    AQUA,   "^"),
}
FAM_ORDER = ["mean-span projection", "DiffPCA projection", "whitened operator"]
FAM_STYLE = {"mean-span projection": (BLUE, "o"), "DiffPCA projection": (ORANGE, "s"),
             "whitened operator": (AQUA, "^")}

# --- E9: the trade-off grid's SIX families ---------------------------------------------------------
#
# The A1 map above lumps every whitened operator into one family, which is right for the tuned-point
# figure (there is one dot per arm) and wrong for E9, whose whole point is the shape of each
# family's own cloud across rank and dose. E9 conds are parameterized, not a fixed enum, so they are
# PARSED (`e9_grid.parse_arm`) rather than looked up -- a hardcoded map would silently drop all 37.
PURPLE, GOLD, TEAL = "#7c4bbd", "#c79a12", "#0f8f9e"
E9_FAM_ORDER = ["alg1_proj", "alg1_leace", "alg1_wiener",
                "diffpca_proj", "diffpca_leace", "diffpca_wiener"]
E9_FAM_STYLE = {"alg1_proj": (BLUE, "o"), "alg1_leace": (AQUA, "^"), "alg1_wiener": (TEAL, "v"),
                "diffpca_proj": (ORANGE, "s"), "diffpca_leace": (PURPLE, "D"),
                "diffpca_wiener": (GOLD, "P")}
E9_FAM_LABEL = {"alg1_proj": "Alg1 x projection", "alg1_leace": "Alg1 x LEACE",
                "alg1_wiener": "Alg1 x Wiener", "diffpca_proj": "DiffPCA x projection",
                "diffpca_leace": "DiffPCA x LEACE", "diffpca_wiener": "DiffPCA x Wiener"}
#: marker size by dose rung, so the dose axis is readable without a second encoding
E9_RUNG_SIZE = {0.5: 9, 1.0: 34, 1.5: 18, 2.0: 26}


def fig_tradeoff() -> None:
    """Accuracy against response fidelity, per model, on the frozen test set.

    One large ink marker per panel is the unmodified model, pooled over languages. Small
    translucent points are individual (arm, language) cells; the large outlined marker of each
    colour is that family's pooled position. Spread within a family is across languages and arms,
    not across intervention strength: the test-side lambda ladders were never populated (that run
    set E6_LADDER_K=1), so only each arm's tuned point exists. The dev-side strength sweep is
    Figure 2.
    """
    items_dir = os.environ.get("E8_ITEMS_DIR", "results/E8/items")
    frames = []
    for m in MODELS:
        fs = sorted(glob.glob(f"{items_dir}/{m}__*.csv"))
        if fs:
            frames.append(pd.concat([pd.read_csv(f) for f in fs], ignore_index=True).assign(model=m))
    if not frames:
        # `results/E8/items/` is gitignored -- the canonical per-item copies live on
        # origin/e7-mgsm-results-2026-07-23 and in the HF dataset repo. Skip rather than abort,
        # so the later figures (which read committed CSVs) still build on a fresh clone.
        print(f"[fig_tradeoff] no per-item CSVs under {items_dir} — skipping "
              "(see scripts/e8_joint_metric_smoke.py for the git show recipe)")
        return
    d = pd.concat(frames, ignore_index=True)
    # Default: all ten evaluation languages (te excluded everywhere in E8). Set E8_TRADEOFF_LANGS
    # to restrict -- e.g. "bn,sw,th" to match the low-resource pool the tables report.
    langs = os.environ.get("E8_TRADEOFF_LANGS")
    d = d[d.lang.isin(langs.split(","))] if langs else d[d.lang != "te"]
    suffix = "_low" if langs else ""
    d["correct"] = d.correct.astype(float)
    d["fid"] = (d.output_lang == d.lang).astype(float)
    cell = d.groupby(["model", "cond", "lang"])[["correct", "fid"]].mean().reset_index()
    cell["family"] = cell.cond.map(lambda c: TRADEOFF_FAM.get(c, (None,))[0])

    present = [m for m in MODELS if m in set(cell.model)]
    fig, axes = plt.subplots(2, 3, figsize=(7.1, 4.6), sharex=True, sharey=True)
    for ax, m in zip(axes.ravel(), present):
        g = cell[cell.model == m]
        base = g[g.cond == "clean"]
        bx, by = base.fid.mean(), base.correct.mean()
        ax.axvline(bx, color=INK2, lw=0.7, ls=(0, (4, 2)), zorder=1)
        ax.axhline(by, color=INK2, lw=0.7, ls=(0, (4, 2)), zorder=1)
        for fam in FAM_ORDER:
            gg = g[g.family == fam]
            if not len(gg):
                continue
            col, mk = FAM_STYLE[fam]
            ax.scatter(gg.fid, gg.correct, s=13, marker=mk, c=col, alpha=0.30,
                       edgecolors="none", zorder=2)                      # per (arm, language)
            ax.scatter([gg.fid.mean()], [gg.correct.mean()], s=62, marker=mk, c=col,
                       edgecolors="white", linewidths=1.0, zorder=4)     # family centroid
        ax.scatter([bx], [by], s=150, marker="*", c=INK, edgecolors="white", linewidths=0.8,
                   zorder=6)                                            # the reference
        ax.set_title(SHORT[m], color=INK)
        ax.set_xlim(-0.05, 1.07)
        ax.set_ylim(-0.04, 1.0)
        ax.grid(color=GRID, lw=0.4, alpha=0.6, zorder=0)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    fig.supxlabel("responds in the language it was asked in", fontsize=8.5, y=0.075)
    fig.supylabel("accuracy", fontsize=8.5, x=0.02)

    handles = [Line2D([], [], color=INK, marker="*", ls="none", ms=11, mec="white", mew=0.6,
                      label="no intervention (pooled)")]
    handles += [Line2D([], [], color=FAM_STYLE[f][0], marker=FAM_STYLE[f][1], ls="none", ms=6,
                       mec="white", mew=0.6, label=f) for f in FAM_ORDER]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False,
               handlelength=1.0, bbox_to_anchor=(0.55, -0.045))
    fig.subplots_adjust(wspace=0.09, hspace=0.22, bottom=0.16, left=0.09)
    save(fig, f"fig_tradeoff{suffix}")


def _e9_cells() -> "pd.DataFrame | None":
    """Load the E9 grid as one cell-per-(model, cond, lang) frame, preferring the small CSV.

    Two sources, in order. `E9_DOTS_GLOB` (default `results/E9/*/E9_grid_dots_*.csv`) is the ~70 KB
    per-cell summary that `scripts/e9_tradeoff_grid.py` writes alongside the per-item dump; it is
    committed, so the figure regenerates from a clean clone. `E9_ITEMS_DIR` is the 100 MB+ per-item
    dump, which is gitignored and lives in the HF dataset repo -- it is the fallback, and the only
    source for a run whose dots CSV was not kept.

    The dots file carries `family` / `rank` / `rung` / `clamped` / `trunc` already (verified equal to
    `e9_grid.parse_arm` on all 37 arms), so the item path exists only to reproduce them.
    """
    dots = sorted(pathlib.Path().glob(os.environ.get(
        "E9_DOTS_GLOB", "results/E9/*/E9_grid_dots_*.csv")))
    dots = [f for f in dots if "smoke" not in f.name]
    if dots:
        fr = []
        for f in dots:
            c = pd.read_csv(f)
            # the dots CSV has no `model` column -- it is one file per model tag, named for it
            c["model"] = f.stem.replace("E9_grid_dots_", "")
            fr.append(c)
        cell = pd.concat(fr, ignore_index=True).rename(columns={"acc": "correct"})
        return cell[["model", "cond", "lang", "correct", "fid", "trunc",
                     "family", "rank", "rung", "clamped"]]

    items_dir = pathlib.Path(os.environ.get("E9_ITEMS_DIR", "results/E9/items"))
    fs = sorted(items_dir.glob("*__*.csv"))
    if not fs:
        return None
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3] / "src"))
    from e9_grid import parse_arm
    d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    d["correct"] = d.correct.astype(float)
    d["fid"] = (d.output_lang.astype(str) == d.lang).astype(float)
    d["trunc"] = d.truncated.astype(float)
    cell = (d.groupby(["model", "cond", "lang"])[["correct", "fid", "trunc"]].mean().reset_index()
            .merge(d.drop_duplicates(["cond", "lang"])[["cond", "lang", "clamped"]],
                   on=["cond", "lang"], how="left"))
    parsed = cell.cond.map(lambda c: parse_arm(c) or {})
    for k in ("family", "rank", "rung"):
        cell[k] = parsed.map(lambda p, k=k: p.get(k))
    return cell


def fig_tradeoff_grid() -> None:
    """E9: the trade-off cloud, ONE PANEL PER LANGUAGE, on all 250 problems.

    Source: `_e9_cells()` -- the committed dots CSV by preference, the per-item dump as fallback.
    Spread within a family here IS across intervention strength and rank: marker size encodes the
    dose rung and the filled centre marker is Zhao's published lambda verbatim. Languages are
    faceted, not pooled -- the per-language lambda calibration is the point.

    Two honesty annotations, both of which change how the cloud should be read:

    * **Hollow marker = truncation-confounded** -- this cell's truncation rate differs from its own
      clean reference by more than `E9_TRUNC_EPS` (default 0.05, matching `e8_joint_metric.py`), so
      it is measuring the generation cap as much as the edit. On Qwen2.5-7B this fires on 112 of 407
      cells, overwhelmingly in `bn` / `sw` / `te` / `th`, whose clean truncation is already 0.37-0.79
      against a 512-token cap. NB this is a different meaning of "hollow" from `fig_joint`, where it
      marks a CI covering zero; that convention is not used in this figure, so there is no clash
      within a panel, but the captions must not be copied between the two.
    * **Shaded band = the decode-chaos floor** -- +-1.96 SD of the accuracy of the rank-1 arms that
      are effectively no-ops in that language (fidelity within 0.02 of clean). Greedy decode is
      chaotic: a near-zero edit still reshuffles ~10% of items, so accuracy moves without any effect
      being present. A dot inside the band has not been shown to differ from the untouched model.
      Drawn only where at least three no-op arms survive the filter (so not for `sw`).

    A ringed marker means that cell's dose solve CLAMPED -- it sits at a dose it was not asked for.
    Retained because the mechanism is live, though on the 250-problem run nothing clamps (all 418
    cells are `clamped=False`, unlike the n=512 pilot that `tradeoff_grid.md` was written from).

    E9's dots are n=250 and do NOT share an evaluation set with the A1 n=125 dots, so the two are
    never drawn on one axis here (design_rationale.md). Each panel carries its own clean reference.
    """
    cell = _e9_cells()
    if cell is None:
        print("[fig_tradeoff_grid] no E9 dots or item shards found — skipping "
              "(run scripts/e9_tradeoff_grid.py)")
        return
    eps = float(os.environ.get("E9_TRUNC_EPS", "0.05"))

    for model, gm in cell.groupby("model", sort=False):
        base_t = gm[gm.cond == "clean"].set_index("lang").trunc
        base_f = gm[gm.cond == "clean"].set_index("lang").fid
        gm = gm.assign(confounded=(gm.trunc - gm.lang.map(base_t)).abs() > eps)
        langs = sorted(gm.lang.unique())
        ncol = min(4, max(1, len(langs)))
        nrow = -(-len(langs) // ncol)
        # +1.45 not +0.9 of vertical slack: the legend runs to three rows once the two honesty
        # annotations are in it, and at +0.9 it climbs into the x-axis label.
        fig, axes = plt.subplots(nrow, ncol, figsize=(1.85 * ncol + 0.6, 1.85 * nrow + 1.45),
                                 sharex=True, sharey=True, squeeze=False)
        n_conf = n_band = 0
        for ax, lang in zip(axes.ravel(), langs):
            g = gm[gm.lang == lang]
            base = g[g.cond == "clean"]
            if len(base):
                bx, by = float(base.fid.iloc[0]), float(base.correct.iloc[0])
                # the decode-chaos floor: spread of the rank-1 arms that are no-ops *here*
                noop = g[(g["rank"] == 1)
                         & ((g.fid - float(base_f.get(lang, 1.0))).abs() <= 0.02)]
                if len(noop) >= 3:
                    band = 1.96 * float(noop.correct.std())
                    ax.axhspan(by - band, by + band, color=INK2, alpha=0.10, lw=0, zorder=0)
                    n_band += 1
                ax.axvline(bx, color=INK2, lw=0.7, ls=(0, (4, 2)), zorder=1)
                ax.axhline(by, color=INK2, lw=0.7, ls=(0, (4, 2)), zorder=1)
                ax.scatter([bx], [by], s=130, marker="*", c=INK, edgecolors="white",
                           linewidths=0.8, zorder=6)
            for fam in E9_FAM_ORDER:
                gg = g[g.family == fam]
                if not len(gg):
                    continue
                col, mk = E9_FAM_STYLE[fam]
                sizes = gg.rung.map(lambda r: E9_RUNG_SIZE.get(float(r), 16))
                conf = gg.confounded.to_numpy()
                n_conf += int(conf.sum())
                if (~conf).any():               # solid: truncation matches clean, dot is readable
                    ax.scatter(gg.fid[~conf], gg.correct[~conf], s=sizes[~conf], marker=mk, c=col,
                               alpha=0.75, edgecolors="none", zorder=3)
                if conf.any():                  # hollow: measuring the token cap as much as the edit
                    ax.scatter(gg.fid[conf], gg.correct[conf], s=sizes[conf], marker=mk,
                               facecolors="none", edgecolors=col, linewidths=0.8, alpha=0.9,
                               zorder=4)
                clamp = gg.clamped.astype(str).str.lower().isin(["true", "1"])
                if clamp.any():                 # ring the cells that did not reach their dose
                    ax.scatter(gg.fid[clamp], gg.correct[clamp], s=sizes[clamp] + 44, marker=mk,
                               facecolors="none", edgecolors=INK, linewidths=0.7, zorder=5)
            ax.set_title(lang, color=INK)
            ax.set_xlim(-0.05, 1.07)
            ax.set_ylim(-0.04, 1.0)
            ax.grid(color=GRID, lw=0.4, alpha=0.6, zorder=0)
            ax.set_axisbelow(True)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
        for ax in axes.ravel()[len(langs):]:
            ax.axis("off")
        fig.supxlabel("responds in the language it was asked in", fontsize=8.5, y=0.145)
        fig.supylabel("accuracy", fontsize=8.5, x=0.02)
        handles = [Line2D([], [], color=INK, marker="*", ls="none", ms=11, mec="white", mew=0.6,
                          label="no intervention")]
        handles += [Line2D([], [], color=E9_FAM_STYLE[f][0], marker=E9_FAM_STYLE[f][1], ls="none",
                           ms=6, mec="white", mew=0.6, label=E9_FAM_LABEL[f])
                    for f in E9_FAM_ORDER if (gm.family == f).any()]
        handles += [Line2D([], [], color=INK2, marker="o", ls="none", ms=6, mfc="none", mew=0.9,
                           label="truncation-confounded"),
                    Rectangle((0, 0), 1, 1, color=INK2, alpha=0.10, label="decode-chaos floor")]
        fig.legend(handles=handles, loc="lower center", ncol=min(4, len(handles)), frameon=False,
                   handlelength=1.0, bbox_to_anchor=(0.5, 0.005))
        fig.subplots_adjust(wspace=0.09, hspace=0.28, bottom=0.235, left=0.1)
        save(fig, f"fig_tradeoff_grid_{SHORT.get(model, model)}")
        n_arm = gm[gm.cond != "clean"].cond.nunique()
        print(f"[fig_tradeoff_grid] {model}: {len(langs)} langs x {n_arm} arms, "
              f"{int(gm.family.notna().sum())} placed cells, "
              f"{int(gm.family.isna().sum() - (gm.cond == 'clean').sum())} unplaced; "
              f"{n_conf} truncation-confounded, {n_band}/{len(langs)} panels with a chaos floor")


# ------------------------------------------------------------------ Figure 3b

def fig_dose_response() -> None:
    """E9: turn the knob, watch BOTH axes -- the figure that shows there is no trade-off.

    One panel per family, dose rung on x (rank held at the centre, 10), accuracy and response
    fidelity on y as deltas from that language's untouched model, macro-meaned over the 11
    languages with a +-1 SE band across them.

    Why this exists. `fig_tradeoff_grid()` plots the cloud in (fidelity, accuracy) because the
    spec expected a frontier: spend fidelity, buy accuracy. The grid says otherwise. Regressing
    d_accuracy on d_fidelity over all 407 cells gives slope +0.080 (r = +0.168) -- POSITIVE, so
    the two fall together, where a trade-off needs them to move in opposition. At the arm level
    17 of 37 arms spend fidelity for no accuracy at all and 13 lose both; only 2 land in the
    trade quadrant, and both are Zhao's own recipe (`alg1_proj` at rank 10, rungs 0.5 and 1.0).

    A scatter cannot show that, because "no frontier" is the absence of a shape. This can: in
    every one of the six families the fidelity line falls and the accuracy line falls or stays
    flat, and in none of them does accuracy rise as fidelity is spent.
    """
    cell = _e9_cells()
    if cell is None:
        print("[fig_dose_response] no E9 dots or item shards found — skipping")
        return
    for model, gm in cell.groupby("model", sort=False):
        base = gm[gm.cond == "clean"].set_index("lang")
        g = gm[(gm["rank"] == 10) & gm.rung.notna()].copy()
        g["d_acc"] = g.correct - g.lang.map(base.correct)
        g["d_fid"] = g.fid - g.lang.map(base.fid)
        fams = [f for f in E9_FAM_ORDER if (g.family == f).any()]
        ncol = min(3, max(1, len(fams)))
        nrow = -(-len(fams) // ncol)
        fig, axes = plt.subplots(nrow, ncol, figsize=(2.3 * ncol + 0.6, 2.0 * nrow + 1.05),
                                 sharex=True, sharey=True, squeeze=False)
        for ax, fam in zip(axes.ravel(), fams):
            gg = g[g.family == fam]
            ax.axhline(0.0, color=INK2, lw=0.7, ls=(0, (4, 2)), zorder=1)
            for col, mk, key, lab in ((BLUE, "o", "d_acc", "accuracy"),
                                      (ORANGE, "s", "d_fid", "response fidelity")):
                m = gg.groupby("rung")[key].mean()
                se = gg.groupby("rung")[key].sem()
                ax.fill_between(m.index, m - se, m + se, color=col, alpha=0.16, lw=0, zorder=2)
                ax.plot(m.index, m.values, color=col, marker=mk, ms=4.2, lw=1.2, mec="white",
                        mew=0.6, label=lab, zorder=3)
            ax.set_title(E9_FAM_LABEL[fam], color=INK)
            ax.set_xticks([0.5, 1.0, 1.5, 2.0])
            ax.grid(color=GRID, lw=0.4, alpha=0.6, zorder=0)
            ax.set_axisbelow(True)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
        for ax in axes.ravel()[len(fams):]:
            ax.axis("off")
        fig.supxlabel(r"dose rung ($\times$ the cross-language anchor; "
                      r"1.0 = Zhao's published $\lambda$)", fontsize=8.5, y=0.10)
        fig.supylabel("change vs. no intervention", fontsize=8.5, x=0.015)
        h = [Line2D([], [], color=BLUE, marker="o", ms=4.6, lw=1.2, mec="white", mew=0.6,
                    label="accuracy"),
             Line2D([], [], color=ORANGE, marker="s", ms=4.6, lw=1.2, mec="white", mew=0.6,
                    label="response fidelity")]
        fig.legend(handles=h, loc="lower center", ncol=2, frameon=False, handlelength=1.6,
                   bbox_to_anchor=(0.5, 0.005))
        fig.subplots_adjust(wspace=0.10, hspace=0.30, bottom=0.20, left=0.11)
        save(fig, f"fig_dose_response_{SHORT.get(model, model)}")
        # The claim is about the ladder as a whole, not each step: at 0.001 resolution the two
        # flat families wiggle upward by ~0.002 between adjacent rungs, which is noise and not a
        # trade. Compare the ends -- lightest dose against heaviest.
        traded = []
        for f in fams:
            m = g[g.family == f].groupby("rung")[["d_acc", "d_fid"]].mean()
            lo, hi = m.index.min(), m.index.max()
            if m.d_acc[hi] > m.d_acc[lo] and m.d_fid[hi] < m.d_fid[lo]:
                traded.append(f)
        print(f"[fig_dose_response] {model}: {len(fams)} families x 4 rungs at rank 10; "
              f"families that trade end-to-end (accuracy up as fidelity falls): {len(traded)}")

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig_joint()
    fig_frontier()
    fig_tradeoff()
    fig_tradeoff_grid()
    fig_dose_response()
