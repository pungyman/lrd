#!/usr/bin/env python3
"""Generate the figures and compact tables used by the 2026-09-07 rewrite.

All inputs are committed numerical summaries or CSVs produced by the analysis
pipeline.  Run from anywhere; outputs are written beside this script.
"""
from __future__ import annotations

import csv
import json
import statistics
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
ROOT = PAPER.parents[1]
sys.path.insert(0, str(HERE))
import paperstyle  # noqa: E402

paperstyle.assert_serif_available()
paperstyle.apply(
    **{
        "font.size": 8,
        "axes.titlesize": 8.5,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "lines.linewidth": 1.25,
    }
)

ALG = "#0072B2"
DIFF = "#D55E00"
GRID_COLORS = {"alg1": ALG, "diffpca": DIFF}
GRID_MARKERS = {"proj": "o", "leace": "s", "wiener": "^"}

FROZEN = "#D55E00"
RETRAINED = "#0072B2"


def load_json(name: str):
    return json.loads((PAPER / "numbers" / name).read_text())


def write(path: Path, text: str) -> None:
    path.write_text(text.rstrip() + "\n")


def grid_pooled_rows() -> dict[str, dict[str, str]]:
    path = ROOT / "results" / "E9" / "joint_pooled_Qwen2.5-7B-Instruct.csv"
    with path.open() as fh:
        return {r["cond"]: r for r in csv.DictReader(fh) if r["pool"] == "all11"}


def capture_figure() -> None:
    data = load_json("b5_geometry.json")
    models = [
        ("Qwen2.5-7B-Instruct", "Qwen2.5-7B"),
        ("Qwen3-8B", "Qwen3-8B"),
        ("DeepSeek-R1-Distill-Qwen-7B", "R1-Distill-7B"),
    ]
    corpora = [("math", "MATH held-out"), ("mgsm", "MGSM cross-corpus")]
    fig, axes = plt.subplots(2, 3, figsize=(7.05, 3.15), sharex="col")

    for row, (corpus, row_name) in enumerate(corpora):
        for col, (model, model_name) in enumerate(models):
            ax = axes[row, col]
            d = data["models"][model][corpus]
            n_layers = int(d["n_layers"])
            xs = [k / (n_layers - 1) for k in range(n_layers)]
            alg = [d["alg1_by_layer"][str(k)] for k in range(n_layers)]
            dif = [d["diffpca_by_layer"][str(k)] for k in range(n_layers)]
            ax.plot(xs, alg, color=ALG, label="Mean-SVD")
            ax.plot(xs, dif, color=DIFF, linestyle="--", label="DiffPCA")
            trough = d["alg1_trough"]
            tx, ty = trough["depth"], trough["rho"]
            ax.scatter([tx], [ty], s=26, facecolor="white", edgecolor=ALG,
                       linewidth=1.1, zorder=5)
            ax.grid(axis="y", color="#d9d9d9", linewidth=0.45, alpha=0.8)
            ax.set_xlim(0, 1)
            ax.set_ylim(0.18, 0.91)
            ax.set_xticks([0, 0.5, 1])
            if row == 0:
                ax.set_title(model_name)
            if col == 0:
                ax.set_ylabel(f"{row_name}\ntranslation capture")
            if row == 1:
                ax.set_xlabel("Relative depth")
            else:
                ax.tick_params(labelbottom=False)

    axes[0, 0].legend(frameon=False, loc="upper left", ncol=2,
                      handlelength=1.8, columnspacing=0.8)
    fig.subplots_adjust(left=0.095, right=0.995, top=0.92, bottom=0.15,
                        wspace=0.16, hspace=0.11)
    fig.savefig(HERE / "fig_capture_rewrite.pdf")
    fig.savefig(HERE / "fig_capture_rewrite.png", dpi=220)
    plt.close(fig)


def probe_depth_figure() -> None:
    """Contrast fixed and retrained language readouts across model depth."""
    models = [
        ("Qwen2.5-7B-Instruct", "Qwen2.5"),
        ("Qwen3-8B", "Qwen3"),
        ("DeepSeek-R1-Distill-Qwen-7B", "R1-Distill"),
    ]
    styles = {"alg1": "-", "diffpca": "--"}
    colors = {"frozen": FROZEN, "retrained": RETRAINED}

    fig, axes = plt.subplots(1, 3, figsize=(7.05, 2.1), sharex=True, sharey=True)
    for ax, (model, title) in zip(axes, models):
        path = (
            ROOT / "results" / "E10" / model
            / f"E10_probe_erasure_{model}.csv"
        )
        with path.open() as fh:
            rows = list(csv.DictReader(fh))
        rows = [
            r for r in rows
            if r["rank"] == "10"
            and float(r["lam"]) == 1.0
            and r["subspace"] in styles
            and r["probe_kind"] in colors
        ]
        max_layer = max(int(r["layer"]) for r in rows)
        floor = sum(float(r["acc_floor"]) for r in rows) / len(rows)
        ax.axhline(floor, color="#999999", linestyle=":", linewidth=0.9, zorder=1)
        for probe_kind in ("frozen", "retrained"):
            for subspace in ("alg1", "diffpca"):
                series = sorted(
                    (r for r in rows
                     if r["probe_kind"] == probe_kind and r["subspace"] == subspace),
                    key=lambda r: int(r["layer"]),
                )
                xs = [int(r["layer"]) / max_layer for r in series]
                ys = [float(r["acc"]) for r in series]
                ax.plot(xs, ys, color=colors[probe_kind],
                        linestyle=styles[subspace], linewidth=1.3,
                        marker="o" if probe_kind == "frozen" else "s",
                        markersize=2.5, markevery=max(1, len(series) // 6),
                        alpha=0.95, zorder=2)

        ax.set_title(title)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.025)
        ax.set_xticks([0, 0.5, 1])
        ax.set_yticks([0, 0.5, 1])
        ax.set_xlabel("Relative depth")
        ax.grid(axis="y", color="#e1e1e1", linewidth=0.45, alpha=0.8)
    axes[0].set_ylabel("Probe accuracy")

    handles = [
        Line2D([], [], color=FROZEN, marker="o", markersize=3, label="Frozen probe"),
        Line2D([], [], color=RETRAINED, marker="s", markersize=3, label="Retrained probe"),
        Line2D([], [], color="#333333", linestyle="-", label="Mean-SVD"),
        Line2D([], [], color="#333333", linestyle="--", label="DiffPCA"),
        Line2D([], [], color="#999999", linestyle=":", label="Permutation floor"),
    ]
    fig.legend(handles=handles, frameon=False, loc="upper center", ncol=5,
               bbox_to_anchor=(0.5, 1.01), handlelength=2.0,
               columnspacing=1.1, handletextpad=0.4)
    fig.subplots_adjust(left=0.08, right=0.995, top=0.79, bottom=0.25, wspace=0.16)
    fig.savefig(HERE / "fig_probe_depth_rewrite.pdf")
    fig.savefig(HERE / "fig_probe_depth_rewrite.png", dpi=220)
    plt.close(fig)


def grid_figure() -> None:
    rows = [r for cond, r in grid_pooled_rows().items() if cond != "clean"]

    # Panel (a): lay out the deliberately unbalanced cross as a matrix. Rank ten at
    # dose one is the pivot shared by the rank and dose sweeps, so it appears once.
    row_specs = [
        ("alg1", "proj", "Mean-SVD / projection"),
        ("alg1", "leace", "Mean-SVD / oblique"),
        ("alg1", "wiener", "Mean-SVD / Wiener"),
        ("diffpca", "proj", "DiffPCA / projection"),
        ("diffpca", "leace", "DiffPCA / oblique"),
        ("diffpca", "wiener", "DiffPCA / Wiener"),
    ]
    row_index = {(basis, operator): i for i, (basis, operator, _) in enumerate(row_specs)}
    rank_cols = {1: 0, 4: 1, 10: 2, 32: 3}
    dose_cols = {50: 4, 150: 5, 200: 6}
    matrix = np.full((len(row_specs), 7), np.nan)
    selected_cells = []
    selected_conditions = {
        "e9_alg1_proj_r10_d050",
        "e9_alg1_proj_r10_d100",
        "e9_alg1_proj_r1_d100",
    }
    for r in rows:
        _, basis, operator, rank_code, dose_code = r["cond"].split("_")
        rank = int(rank_code[1:])
        dose = int(dose_code[1:])
        col = rank_cols[rank] if dose == 100 else dose_cols[dose]
        row = row_index[(basis, operator)]
        matrix[row, col] = 100 * float(r["d_joint_vs_clean"])
        if r["cond"] in selected_conditions:
            selected_cells.append((row, col))
    assert np.count_nonzero(~np.isnan(matrix)) == 37

    fig = plt.figure(figsize=(7.05, 3.55))
    outer = fig.add_gridspec(1, 2, width_ratios=(1.1, 1), wspace=0.78)
    ax_grid = fig.add_subplot(outer[0])
    right = outer[1].subgridspec(2, 1, height_ratios=(3.5, 0.8), hspace=0.07)
    ax_main = fig.add_subplot(right[0])
    ax_tail = fig.add_subplot(right[1], sharex=ax_main)

    cmap = plt.get_cmap("RdBu").copy()
    cmap.set_bad("#f2f2f2")
    norm = TwoSlopeNorm(vmin=-20, vcenter=0, vmax=2)
    ax_grid.imshow(np.ma.masked_invalid(matrix), cmap=cmap, norm=norm,
                   aspect="auto", interpolation="none")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = matrix[i, j]
            if np.isnan(value):
                ax_grid.text(j, i, "--", ha="center", va="center",
                             fontsize=7, color="#aaaaaa")
                continue
            color = "white" if norm(value) < 0.18 or norm(value) > 0.82 else "#222222"
            ax_grid.text(j, i, f"{value:+.1f}", ha="center", va="center",
                         fontsize=7, color=color)
    for row, col in selected_cells:
        ax_grid.add_patch(Rectangle((col - 0.5, row - 0.5), 1, 1, fill=False,
                                    edgecolor="#111111", linewidth=1.15))
    ax_grid.axvline(3.5, color="white", linewidth=2.2)
    ax_grid.axhline(2.5, color="white", linewidth=2.2)
    ax_grid.set_xticks(range(7), ["1", "4", "10", "32", r"$0.5\times$",
                                      r"$1.5\times$", r"$2\times$"])
    ax_grid.set_yticks(range(6), [label for _, _, label in row_specs])
    ax_grid.tick_params(axis="both", length=0, labelsize=7.5)
    ax_grid.set_title("(a) Joint accuracy across all 37 settings", pad=19)
    ax_grid.text(1.5, 1.035, "Rank (fixed coefficients)", ha="center", va="bottom",
                 transform=ax_grid.get_xaxis_transform(), fontsize=7)
    ax_grid.text(5.0, 1.035, "Dose at rank 10", ha="center", va="bottom",
                 transform=ax_grid.get_xaxis_transform(), fontsize=7)
    for spine in ax_grid.spines.values():
        spine.set_visible(False)

    # Panel (b): the same cells in the outcome plane. The broken y-axis prevents
    # the three rank-32 failures from compressing the scientifically relevant region.
    outcome_colors = {"joint": "#009E73", "accuracy": "#E69F00", "other": "#777777"}
    outcome_markers = {"joint": "^", "accuracy": "D", "other": "o"}
    for r in rows:
        x = 100 * float(r["d_fid_strict_vs_clean"])
        y = 100 * float(r["d_correct_vs_clean"])
        joint = 100 * float(r["d_joint_vs_clean"])
        category = "joint" if joint > 0 else ("accuracy" if y > 0 else "other")
        for ax in (ax_main, ax_tail):
            ax.scatter(x, y, s=25, marker=outcome_markers[category], color=outcome_colors[category],
                       edgecolor="white", linewidth=0.35, zorder=3)
            if r["d_correct_vs_clean_confounded"] == "True":
                ax.scatter(x, y, s=24, marker="x", color="#222222",
                           linewidth=0.65, zorder=4)

    for ax in (ax_main, ax_tail):
        ax.axvline(0, color="#777777", linewidth=0.65, zorder=1)
        ax.grid(color="#e0e0e0", linewidth=0.45, alpha=0.7, zorder=0)
        ax.set_xlim(-58, 4)
    ax_main.axhline(0, color="#777777", linewidth=0.65, zorder=1)
    ax_main.set_ylim(-16.5, 5.5)
    ax_main.set_yticks([-15, -10, -5, 0, 5])
    ax_tail.set_ylim(-53.5, -38)
    ax_tail.set_yticks([-50, -40])
    ax_tail.set_xticks([-50, -25, 0])
    ax_main.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
    ax_tail.set_xlabel("Response-language fidelity change (points)")
    ax_main.set_title("(b) Accuracy and fidelity outcomes", pad=12)

    ax_main.spines["bottom"].set_visible(False)
    ax_tail.spines["top"].set_visible(False)
    d = 0.012
    break_kw = {"color": "#333333", "clip_on": False, "linewidth": 0.75}
    ax_main.plot((-d, +d), (-d, +d), transform=ax_main.transAxes, **break_kw)
    ax_main.plot((1 - d, 1 + d), (-d, +d), transform=ax_main.transAxes, **break_kw)
    ax_tail.plot((-d, +d), (1 - d, 1 + d), transform=ax_tail.transAxes, **break_kw)
    ax_tail.plot((1 - d, 1 + d), (1 - d, 1 + d), transform=ax_tail.transAxes, **break_kw)

    annotations = {
        "e9_alg1_proj_r10_d050": ("accuracy best", (-36, 4.3)),
        "e9_alg1_proj_r1_d100": ("joint best", (-12, 3.9)),
    }
    for r in rows:
        if r["cond"] not in annotations:
            continue
        label, xytext = annotations[r["cond"]]
        xy = (100 * float(r["d_fid_strict_vs_clean"]),
              100 * float(r["d_correct_vs_clean"]))
        ax_main.annotate(label, xy, xytext=xytext, textcoords="data", fontsize=7.2,
                         arrowprops={"arrowstyle": "-", "lw": 0.5,
                                     "color": "#555555"})

    handles = [
        Line2D([], [], marker="^", linestyle="none", color=outcome_colors["joint"],
               label="joint gain", markersize=4.4),
        Line2D([], [], marker="D", linestyle="none", color=outcome_colors["accuracy"],
               label="accuracy gain\nonly", markersize=4.4),
        Line2D([], [], marker="o", linestyle="none", color=outcome_colors["other"],
               label="no accuracy\ngain", markersize=4.4),
        Line2D([], [], marker="x", linestyle="none", color="#222222",
               label="truncation\nshift", markersize=4.4),
    ]
    fig.subplots_adjust(left=0.145, right=0.995, top=0.88, bottom=0.20)
    panel_a = ax_grid.get_position()
    panel_b = ax_tail.get_position()
    fig.text(panel_b.x0 - 0.065, 0.54, "Accuracy change (points)", rotation=90,
             ha="center", va="center")
    fig.legend(handles=handles, frameon=False, loc="center", ncol=1,
               bbox_to_anchor=((panel_a.x1 + panel_b.x0) / 2 - 0.03, 0.54),
               handletextpad=0.35, labelspacing=0.8,
               title="Point-estimate\nchanges", title_fontsize=7)
    fig.savefig(HERE / "fig_grid_rewrite.pdf")
    fig.savefig(HERE / "fig_grid_rewrite.png", dpi=220)
    plt.close(fig)


def probe_table() -> None:
    data = load_json("b6_probes.json")["models"]
    models = [
        ("Qwen2.5-7B-Instruct", "Qwen2.5"),
        ("Qwen3-8B", "Qwen3"),
        ("DeepSeek-R1-Distill-Qwen-7B", "R1-Distill"),
    ]
    rows = []
    for key, name in models:
        h = data[key]["headline_rank10_lam1_at_trough"]
        cells = [f'{h[s]["frozen"]:.3f}/{h[s]["retrained"]:.3f}'
                 for s in ("alg1", "diffpca", "pooled")]
        rows.append(f"{name} & " + " & ".join(cells) + r" \\")
    write(
        HERE / "tab_probe_rewrite.tex",
        """\\begin{tabular}{@{}lccc@{}}
\\toprule
Model & \\AlgOne{} & \\DiffPCA{} & \\Pooled{} \\\\
\\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}",
    )


def grid_table() -> None:
    data = grid_pooled_rows()

    def pct(cond: str, key: str) -> str:
        return f"{100 * float(data[cond][key]):.2f}"

    def delta(cond: str, key: str) -> str:
        value = 100 * float(data[cond][key])
        return f"${value:+.2f}$"

    selected = [
        ("Half dose, rank 10", "e9_alg1_proj_r10_d050"),
        ("Reference, rank 10", "e9_alg1_proj_r10_d100"),
        ("Reference, rank 1", "e9_alg1_proj_r1_d100"),
    ]
    rows = [
        "No intervention (absolute) & "
        + " & ".join(pct("clean", k) for k in ("correct", "fid_strict", "joint"))
        + r" \\"
    ]
    for label, cond in selected:
        rows.append(
            label
            + " & "
            + " & ".join(
                delta(cond, k)
                for k in ("d_correct_vs_clean", "d_fid_strict_vs_clean", "d_joint_vs_clean")
            )
            + r" \\"
        )
    write(
        HERE / "tab_grid_rewrite.tex",
        """\\begin{tabular}{@{}lrrr@{}}
\\toprule
Setting & Acc. & Lang. & Joint \\\\
\\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}",
    )


def trough_table() -> None:
    data = load_json("b5_geometry.json")["models"]
    specs = [
        ("Qwen2.5-7B-Instruct", "Qwen2.5"),
        ("Qwen3-8B", "Qwen3"),
        ("DeepSeek-R1-Distill-Qwen-7B", "R1"),
    ]
    rows = []
    for key, label in specs:
        for corpus, macro in (("math", r"\MATHD{}"), ("mgsm", r"\MGSM{}")):
            d = data[key][corpus]
            t = d["alg1_trough"]
            layer = str(t["layer"])
            rows.append(
                f"{label}/{macro} & {t['rho']:.3f} & "
                f"{d['diffpca_by_layer'][layer]:.3f} & {layer}/{t['depth']:.2f} & "
                f"{d['pearson_alg1_diffpca']:.4f} " + r"\\"
            )
    write(
        HERE / "tab_trough_rewrite.tex",
        """\\begin{tabular}{@{}lrrrr@{}}
\\toprule
Model/data & \\AlgOne{} & \\DiffPCA{} & $k$/depth & $r$ \\\\
\\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}",
    )


def prompt_table() -> None:
    data = load_json("b9_prompt_control.json")
    q25 = data["models"]["Qwen2.5-7B-Instruct"]["arms"]
    r1 = data["models"]["DeepSeek-R1-Distill-Qwen-7B"]["arms"]
    q3 = data["qwen3_8b_aggregates_only"]
    specs = [
        ("Qwen2.5", "standard", q25["en_cot"]["own"], q25["en_question"]["own"]),
        ("Qwen3", "thinking", q3["think"]["arms"]["en_cot"],
         q3["think"]["arms"]["en_question"]),
        ("Qwen3", "no thinking", q3["nothink"]["arms"]["en_cot"],
         q3["nothink"]["arms"]["en_question"]),
        ("R1-Distill", "standard", r1["en_cot"]["own"], r1["en_question"]["own"]),
    ]
    rows = []
    for model, mode, pivot, trans in specs:
        def pp(v):
            return "--" if v is None else f"{100*v:+.2f}"
        rows.append(
            f"{model} & {mode} & {pp(pivot['accuracy'])} & {pp(pivot['fidelity'])} & "
            f"{pp(pivot.get('joint'))} & {pp(trans['accuracy'])} " + r"\\"
        )
    write(
        HERE / "tab_prompt_rewrite.tex",
        """\\begin{tabular}{@{}llrrrr@{}}
\\toprule
& & \\multicolumn{3}{c}{Prompt pivot} & Translate test \\\\
\\cmidrule(lr){3-5} \\cmidrule(l){6-6}
Model & Mode & $\\Delta A$ & $\\Delta F$ & $\\Delta J$ & $\\Delta A$ \\\\
\\midrule
""" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}",
    )


def intervention_prompt_table() -> None:
    """Compare all methods on the nine languages shared by both pivot arms.

    Published accuracies are transcribed in a separately sourced JSON. Our marginal
    metrics come from per-language aggregates; joint scores require item-based tables.
    Every delta uses the baseline run belonging to that method and generation protocol.
    """
    published = load_json("zhao2025_mgsm_table1.json")
    joint_data = load_json("b9_prompt_control.json")["models"]
    languages = sorted(set(published["language_order"]) - {"en", "zh"})
    specs = [
        ("Qwen2.5-7B-Instruct", "Qwen2.5", "Qwen2.5-7B-Instruct"),
        ("Qwen3-8B_think", "Qwen3 (thinking)", None),
        ("Qwen3-8B_nothink", "Qwen3 (no thinking)", None),
        ("DeepSeek-R1-Distill-Qwen-7B", "R1-Distill", "DeepSeek-R1-Distill-Qwen-7B"),
    ]
    grid_path = ROOT / "results/E9/joint_perlang_Qwen2.5-7B-Instruct.csv"
    grid = {}
    with grid_path.open() as fh:
        for row in csv.DictReader(fh):
            grid.setdefault(row["cond"], {})[row["lang"]] = row
    # Keep the configuration selected on the full 11-language grid fixed.
    grid_condition = "e9_alg1_proj_r10_d050"
    grid_delta = {
        metric: 100 * statistics.fmean(
            float(grid[grid_condition][lang][col]) - float(grid["clean"][lang][col])
            for lang in languages
        ) for metric, col in (("accuracy", "acc"), ("fidelity", "fid_strict"), ("joint", "joint"))
    }
    records, tex_rows = {}, []
    for tag, label, joint_tag in specs:
        path = ROOT / "results/E8" / f"promptctl_agg_{tag}.csv"
        by = {}
        with path.open() as fh:
            for row in csv.DictReader(fh):
                if row["lang"] != "lang":
                    by.setdefault(row["cond"], {})[row["lang"]] = row
        assert set(languages) == set(by["en_cot"]) & set(by["zh_cot"])
        record = {"aggregate_source": str(path.relative_to(ROOT)), "pivots": {},
                  "translate_test_accuracy_delta": {}}
        for pivot in ("en", "zh"):
            arm = f"{pivot}_cot"
            metrics = {
                metric: 100 * statistics.fmean(
                    float(by[arm][lang][col]) - float(by["clean"][lang][col])
                    for lang in languages
                ) for metric, col in (("accuracy", "acc"), ("fidelity", "response_fidelity"))
            }
            metrics["joint"] = None
            if joint_tag:
                per_language = joint_data[joint_tag]["per_language"]
                metrics["joint"] = 100 * statistics.fmean(
                    per_language[arm][lang]["joint"] - per_language["clean"][lang]["joint"]
                    for lang in languages
                )
            record["pivots"][pivot] = metrics
            record["translate_test_accuracy_delta"][pivot] = 100 * statistics.fmean(
                float(by[f"{pivot}_question"][lang]["acc"]) - float(by["clean"][lang]["acc"])
                for lang in languages
            )
        record["zhao_accuracy_delta"] = None
        if tag in published["models"]:
            pub = published["models"][tag]
            order = published["language_order"]
            record["zhao_accuracy_delta"] = statistics.fmean(
                pub["intervention"][order.index(lang)] - pub["clean"][order.index(lang)]
                for lang in languages
            )
        record["grid_delta"] = grid_delta if tag == "Qwen2.5-7B-Instruct" else None
        records[tag] = record

        def pp(value):
            return "--" if value is None else f"${value:+.2f}$"

        cells = [grid_delta[m] if record["grid_delta"] else None
                 for m in ("accuracy", "fidelity", "joint")]
        cells += [record["pivots"][p][m] for p in ("en", "zh")
                  for m in ("accuracy", "fidelity", "joint")]
        tex_rows.append(label + " & " + " & ".join(pp(v) for v in cells) + r" \\")

    write(HERE / "tab_intervention_prompt_rewrite.tex", r"""\begin{tabular}{@{}lrrrrrrrrr@{}}
\toprule
& \multicolumn{3}{c}{Grid accuracy winner} & \multicolumn{3}{c}{English prompt pivot} & \multicolumn{3}{c}{Chinese prompt pivot} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(l){8-10}
Model & Acc. & Lang. & Joint & Acc. & Lang. & Joint & Acc. & Lang. & Joint \\
\midrule
""" + "\n".join(tex_rows) + "\n\\bottomrule\n\\end{tabular}")
    write(PAPER / "numbers/intervention_prompt_comparison.json", json.dumps({
        "generated_by": "paper/workshop/figures/make_rewrite_assets.py",
        "units": "percentage-point change from each protocol's own baseline",
        "languages": languages,
        "published_source": published["source_url"],
        "published_table": "Table 1; per-language accuracy rows re-averaged on this basis",
        "grid_source": str(grid_path.relative_to(ROOT)),
        "grid_condition": grid_condition,
        "grid_selection_basis": "all 11 MGSM languages; no reselection on the nine-language basis",
        "fidelity_conventions": {
            "grid": "strict: unidentified outputs count as failures",
            "prompt_pivots": "conditional on an identifiable output language",
            "joint": "strict for every available joint score",
        },
        "models": records,
    }, indent=2))


if __name__ == "__main__":
    capture_figure()
    probe_depth_figure()
    grid_figure()
    probe_table()
    grid_table()
    trough_table()
    prompt_table()
    intervention_prompt_table()
