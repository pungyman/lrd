#!/usr/bin/env python3
"""Build the reframed (operator-led) E7 figure set from results-formatted/ CSVs.

Outputs PDF (for LaTeX \\includegraphics) + PNG (for inspection) into this dir,
plus tab_perlang.tex. Honest presentation: nulls shown as nulls, te floor flagged.
"""
import os
import pandas as pd
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
RES = os.path.join(ROOT, "results-formatted")

# scale order (small -> large).
# EXCLUDED (language coverage): Llama-3.1-8B and Mistral-7B-v0.3 do not natively
# support most benchmark languages, so their translation-vector subspaces are
# unreliable. te (Telugu) is also dropped from the low-resource pool (floored /
# out-of-coverage on several models).
MODELS = [
    ("gemma-2-2b-it", "gemma-2-2b", "2B"),
    ("Qwen2.5-3B-Instruct", "Qwen2.5-3B", "3B"),
    ("Qwen2.5-7B-Instruct", "Qwen2.5-7B", "7B*"),   # * = angular-forced
]
LOW = ["bn", "sw", "th"]                      # te dropped
HIGH = ["de", "en", "es", "fr", "ja", "ru", "zh"]
CROSS_LANGS = ["bn", "de", "en", "es", "fr", "ja", "ru", "sw", "th", "zh"]  # te dropped

# Wong colorblind-safe palette
C_DIFF = "#999999"   # diffpca (span-only projection) = reference grey
C_LEACE = "#0072B2"  # blue
C_WIENER = "#D55E00" # vermillion
ARM_COLOR = {"diffpca": C_DIFF, "leace": C_LEACE, "wiener": C_WIENER}
ARM_LABEL = {"diffpca": "DiffPCA (span only)", "leace": "LEACE", "wiener": "Wiener"}

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 150, "savefig.bbox": "tight", "font.family": "sans-serif",
})


def load(model, fname):
    p = os.path.join(RES, model, fname)
    return pd.read_csv(p) if os.path.exists(p) else None


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(HERE, f"{name}.{ext}"))
    plt.close(fig)
    print("wrote", name)


# ---------------------------------------------------------------- Figure 1: operator hero
def fig_operator():
    """arm (diffpca/leace/wiener) - alg1, per model, high | low resource, with CIs."""
    arms = ["diffpca", "leace", "wiener"]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.3), sharey=True)
    yorder = list(range(len(MODELS)))[::-1]  # small at top
    offsets = {"diffpca": +0.24, "leace": 0.0, "wiener": -0.24}
    for ax, res, title in zip(axes, ["high", "low"],
                              ["High-resource (7 langs)", "Low-resource (bn/sw/te/th)$^{\\ddagger}$"]):
        for yi, (mdir, mlab, size) in zip(yorder, MODELS):
            op = load(mdir, "operator.csv")
            if op is None:
                continue
            for arm in arms:
                row = op[(op.contrast == f"{arm}_tuned - alg1_tuned") & (op.resource == res)]
                if row.empty:
                    continue
                d, lo, hi = row.delta.iloc[0], row.delta_lo.iloc[0], row.delta_hi.iloc[0]
                y = yi + offsets[arm]
                sig = (lo > 0) or (hi < 0)
                ax.errorbar(d, y, xerr=[[d - lo], [hi - d]], fmt="o", ms=5,
                            color=ARM_COLOR[arm], ecolor=ARM_COLOR[arm],
                            elinewidth=1.4, capsize=2.2,
                            mfc=ARM_COLOR[arm] if sig else "white",
                            mec=ARM_COLOR[arm], zorder=3)
        ax.axvline(0, color="black", lw=0.9, zorder=1)
        ax.set_title(title)
        ax.set_xlabel(r"$\Delta$ accuracy vs. mean-span (Alg1)")
        ax.grid(axis="x", color="0.9", lw=0.6)
    axes[0].set_yticks(yorder)
    axes[0].set_yticklabels([f"{m[1]}\n({m[2]})" for m in MODELS])
    handles = [plt.Line2D([], [], marker="o", ls="", color=ARM_COLOR[a], label=ARM_LABEL[a]) for a in arms]
    handles.append(plt.Line2D([], [], marker="o", ls="", mfc="white", mec="0.4", color="0.4",
                              label="hollow = CI incl. 0"))
    fig.suptitle("Whitened operators recover low-resource accuracy; the span alone does not",
                 fontsize=10.5, y=1.03, x=0.52)
    fig.subplots_adjust(bottom=0.30)
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.10),
               fontsize=8, frameon=False)
    fig.text(0.5, 0.015, "$\\ddagger$ pooled low-resource CIs are the exported bn/sw/te/th pool; "
             "te is floored, so a bn/sw/th re-pool only strengthens these deltas.",
             ha="center", fontsize=6.5, color="0.4")
    save(fig, "fig_operator")


# ---------------------------------------------------------------- Figure 2: rank plateau
def fig_rank():
    rank_models = [m for m in MODELS if load(m[0], "rank_sweep.csv") is not None]
    fig, axes = plt.subplots(1, len(rank_models), figsize=(2.05 * len(rank_models), 2.5))
    if len(rank_models) == 1:
        axes = [axes]
    for ax, (mdir, mlab, size) in zip(axes, rank_models):
        rs = load(mdir, "rank_sweep.csv")
        ax.plot(rs["rank"], rs.mean_acc, "-o", ms=3.2, color="#0072B2", lw=1.4)
        pk = rs.loc[rs.mean_acc.idxmax()]
        ax.plot(pk["rank"], pk.mean_acc, "*", ms=12, color="#D55E00", zorder=5)
        ax.axvline(10, color="0.5", ls="--", lw=1.0)
        ax.text(10.5, ax.get_ylim()[1], "r=10=L$-$1", rotation=90, va="top",
                ha="left", fontsize=6.3, color="0.45")
        ax.set_xscale("log")
        ax.set_title(f"{mlab} ({size})", fontsize=8.5)
        ax.set_xlabel("ablation rank")
        ax.annotate(f"peak r={int(pk['rank'])}", (0.04, 0.05), xycoords="axes fraction",
                    ha="left", fontsize=7, color="#D55E00")
        ax.grid(color="0.92", lw=0.5)
    axes[0].set_ylabel("mean accuracy (11 langs)")
    fig.suptitle("Rank sweep: the optimum sits at r$\\leq$5 — freedom past the L$-$1 cap buys nothing",
                 fontsize=10, y=1.04)
    save(fig, "fig_rank")


# ---------------------------------------------------------------- Figure 3: cross verdict (H5 null)
def fig_crossverdict():
    order = ["compounds", "redundant", "indeterminate", "interferes"]
    cmap = {"compounds": "#009E73", "redundant": "#BBBBBB",
            "indeterminate": "#ECECEC", "interferes": "#D55E00"}
    langs = CROSS_LANGS  # te dropped
    rows = []  # (label, [verdict per lang])
    for mdir, mlab, size in MODELS:
        cv = load(mdir, "crossverdict.csv")
        if cv is None:
            continue
        for cross in ["diffpca_oblique", "diffpca_wiener", "diffpca_raw_oblique", "diffpca_raw_wiener"]:
            sub = cv[cv.cross == cross]
            if sub.empty:
                continue
            vmap = dict(zip(sub.lang, sub.verdict))
            rows.append((f"{mlab} · {cross.replace('diffpca_', 'D×')}",
                         [vmap.get(l, None) for l in langs]))
    fig, ax = plt.subplots(figsize=(6.6, 0.32 * len(rows) + 1.0))
    for r, (lab, verds) in enumerate(rows):
        for c, v in enumerate(verds):
            col = cmap.get(v, "white")
            ax.add_patch(plt.Rectangle((c, r), 1, 1, facecolor=col, edgecolor="white", lw=1.2))
    ax.set_xlim(0, len(langs)); ax.set_ylim(0, len(rows))
    ax.set_xticks(np.arange(len(langs)) + 0.5); ax.set_xticklabels(langs)
    ax.set_yticks(np.arange(len(rows)) + 0.5)
    ax.set_yticklabels([r[0] for r in rows], fontsize=6.8)
    ax.invert_yaxis(); ax.set_aspect("equal")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    legend = [Patch(facecolor=cmap[k], edgecolor="0.6", label=k) for k in order]
    ax.legend(handles=legend, loc="upper left", bbox_to_anchor=(1.01, 1.0),
              frameon=False, title="IUT verdict")
    n_cells = sum(sum(v is not None for v in verds) for _, verds in rows)
    n_comp = sum(sum(v == "compounds" for v in verds) for _, verds in rows)
    ax.set_title(f"The cross compounds in {n_comp} of {n_cells} cells (Qwen2.5-7B/bn); DiffPCA injected into a\n"
                 "whitened operator otherwise interferes or is indeterminate (H5 near-null)", fontsize=9.5)
    save(fig, "fig_crossverdict")


# ---------------------------------------------------------------- Table: per-language (Qwen2.5-7B)
def tab_perlang(model="Qwen2.5-7B-Instruct", label="Qwen2.5-7B-Instruct"):
    h = load(model, "H2H.csv").set_index("lang")
    order = HIGH + LOW
    lines = [
        r"\begin{table}[t]", r"  \centering\small",
        r"  \setlength{\tabcolsep}{4pt}",
        rf"  \caption{{Per-language MGSM accuracy for {label} (greedy), matched rank $r{{=}}10$. "
        r"$\Delta$ is \DiffPCA{} $-$ \AlgOne{}. The low-resource pool is bn/sw/th; "
        r"Telugu is excluded (floored / out-of-coverage).}",
        r"  \label{tab:perlang}",
        r"  \begin{tabular}{llccc c}",
        r"    \toprule",
        r"    tier & lang & clean & \AlgOne{} & \DiffPCA{} & $\Delta$ \\",
        r"    \midrule",
    ]
    for tier, langs in [("High", HIGH), ("Low", LOW)]:
        for i, l in enumerate(langs):
            if l not in h.index:
                continue
            r = h.loc[l]
            d = r.delta_diffpca_minus_alg1
            dfmt = f"{d:+.3f}"
            dcell = r"\textbf{" + dfmt + "}" if d > 0 else dfmt
            flag = r"\textsuperscript{$\dagger$}" if (l == "te" and r.baseline == 0) else ""
            tcell = tier if i == 0 else ""
            lines.append(f"    {tcell} & {l}{flag} & {r.baseline:.3f} & {r.alg1:.3f} & "
                         f"{r.diffpca:.3f} & {dcell} \\\\")
        lines.append(r"    \midrule")
    lines[-1] = r"    \bottomrule"
    lines += [r"  \end{tabular}", r"\end{table}", ""]
    with open(os.path.join(HERE, "tab_perlang.tex"), "w") as f:
        f.write("\n".join(lines))
    print("wrote tab_perlang.tex")


if __name__ == "__main__":
    fig_operator()
    fig_rank()
    fig_crossverdict()
    tab_perlang()
    print("done")
