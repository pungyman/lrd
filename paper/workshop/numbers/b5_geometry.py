"""B5 -- what the two subspaces capture of held-out translation vectors.

Every number the geometry section quotes, derived from the E3 rank sweeps and written to
`b5_geometry.json` + `b5_geometry.md`. The sweep, not the headline-by-layer CSV, is the instrument
for all three models: R1-Distill has no headline CSV at all and the committed Qwen3-8B one is
pre-`enable_thinking` (CLAUDE.md Correction #8), so one instrument for three models beats a better
instrument for one. At rank 10 the sweep carries the same quantity the headline does.

Run from the repo root:  python3 paper/workshop/numbers/b5_geometry.py
"""
from __future__ import annotations

import csv
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from trough import depth, interior_trough  # noqa: E402

MODELS = [
    "Qwen2.5-7B-Instruct",
    "Qwen3-8B",
    "DeepSeek-R1-Distill-Qwen-7B",
    "GLM-Z1-9B-0414",
]
MODES = ["math", "mgsm"]
RANK = 10
COL = "rho_perprompt"


def load(tag: str, mode: str) -> list[dict]:
    p = ROOT / "results" / "E3" / tag / f"E3_rank_sweep_{mode}_{tag}_n7500.csv"
    with p.open() as fh:
        return list(csv.DictReader(fh))


def curve(rows: list[dict], subspace: str, rank: int, col: str = COL) -> dict[int, float]:
    return {
        int(r["layer"]): float(r[col])
        for r in rows
        if r["subspace"] == subspace and int(r["rank"]) == rank
    }


def pearson(a: list[float], b: list[float]) -> float:
    ma, mb = statistics.fmean(a), statistics.fmean(b)
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    den = (sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b)) ** 0.5
    return num / den if den else float("nan")


def spearman(a: list[float], b: list[float]) -> float:
    def rank_of(xs):
        order = sorted(range(len(xs)), key=lambda i: xs[i])
        r = [0.0] * len(xs)
        for pos, i in enumerate(order):
            r[i] = float(pos)
        return r
    return pearson(rank_of(a), rank_of(b))


def analyse(tag: str, mode: str) -> dict:
    rows = load(tag, mode)
    layers = sorted({int(r["layer"]) for r in rows})
    alg1 = curve(rows, "alg1", RANK)
    diff = curve(rows, "diffpca", RANK)
    none_ = curve(rows, "none", RANK)
    pooled = curve(rows, "pooled", RANK)
    rand = curve(rows, "random", RANK)
    floor = {
        int(r["layer"]): float(r["rho_floor"])
        for r in rows
        if r["subspace"] == "alg1" and int(r["rank"]) == RANK
    }

    a = [alg1[l] for l in layers]
    d = [diff[l] for l in layers]
    gap = [diff[l] - alg1[l] for l in layers]

    t_a = interior_trough(layers, a)
    t_d = interior_trough(layers, d)

    # alg1 == none is an algebraic identity (shared_methods.md); assert it rather than claim it.
    ident = max(abs(alg1[l] - none_[l]) for l in layers)

    return {
        "model_tag": tag,
        "mode": mode,
        "eval_source": rows[0]["eval_source"],
        "n_fit_problems": rows[0].get("n_fit_problems"),
        "n_layers": len(layers),
        "rank": RANK,
        "alg1_by_layer": {str(l): round(alg1[l], 6) for l in layers},
        "diffpca_by_layer": {str(l): round(diff[l], 6) for l in layers},
        "random_floor_by_layer": {str(l): round(rand[l], 6) for l in layers},
        "pearson_alg1_diffpca": round(pearson(a, d), 4),
        "spearman_alg1_diffpca": round(spearman(a, d), 4),
        "alg1_trough": {
            "layer": t_a[0], "rho": round(t_a[1], 4), "depth": round(depth(t_a[0], layers), 4),
            "global_argmin_layer": t_a[2], "global_argmin_rho": round(t_a[3], 4),
            "guard_overrode": t_a[0] != t_a[2],
        },
        "diffpca_trough": {
            "layer": t_d[0], "rho": round(t_d[1], 4), "depth": round(depth(t_d[0], layers), 4),
            "global_argmin_layer": t_d[2], "global_argmin_rho": round(t_d[3], 4),
            "guard_overrode": t_d[0] != t_d[2],
        },
        "gap_at_alg1_trough": round(diff[t_a[0]] - alg1[t_a[0]], 4),
        "gap_mean": round(statistics.fmean(gap), 4),
        "gap_min": round(min(gap), 4),
        "gap_max": round(max(gap), 4),
        "gap_min_layer": layers[gap.index(min(gap))],
        "gap_max_layer": layers[gap.index(max(gap))],
        "gap_negative_layers": [l for l, g in zip(layers, gap) if g < 0],
        "rho_at_first_layer": {"alg1": round(alg1[layers[0]], 4), "diffpca": round(diff[layers[0]], 4)},
        "rho_at_last_layer": {"alg1": round(alg1[layers[-1]], 4), "diffpca": round(diff[layers[-1]], 4)},
        "random_floor_at_alg1_trough": round(rand[t_a[0]], 6),
        "analytic_floor_at_alg1_trough": round(floor[t_a[0]], 6),
        "pooled_above_alg1_layers": [l for l in layers if pooled[l] > alg1[l]],
        "alg1_equals_none_max_abs_diff": round(ident, 9),
    }


def rank_titration(tag: str, mode: str) -> dict:
    """How capture at the alg1 trough grows with rank, for both recipes."""
    rows = load(tag, mode)
    layers = sorted({int(r["layer"]) for r in rows})
    t_layer = interior_trough(layers, [curve(rows, "alg1", RANK)[l] for l in layers])[0]
    ranks = sorted({int(r["rank"]) for r in rows})
    out = {"trough_layer": t_layer, "ranks": ranks}
    for sub in ("alg1", "diffpca", "pooled", "random"):
        out[sub] = {
            str(rk): round(curve(rows, sub, rk).get(t_layer, float("nan")), 4) for rk in ranks
        }
    return out


def main() -> None:
    out = {
        "generated_by": "paper/workshop/numbers/b5_geometry.py",
        "source": "results/E3/<tag>/E3_rank_sweep_{math,mgsm}_<tag>_n7500.csv",
        "column": COL,
        "rank": RANK,
        "note": (
            "rho_perprompt is the fraction of a HELD-OUT per-prompt translation vector captured by "
            "the rank-10 subspace. rho_meanvec is 1.0 for alg1 at every layer by construction and "
            "is not used here. The trough is src.trough.interior_trough, guarded to [0.15, 0.95] "
            "of depth, reporting the unguarded argmin alongside (CLAUDE.md Correction #9)."
        ),
        "models": {},
        "rank_titration": {},
    }
    for tag in MODELS:
        out["models"][tag] = {m: analyse(tag, m) for m in MODES}
        out["rank_titration"][tag] = {m: rank_titration(tag, m) for m in MODES}

    dest = Path(__file__).with_name("b5_geometry.json")
    dest.write_text(json.dumps(out, indent=2) + "\n")

    lines = ["# B5 -- capture of held-out translation vectors", "",
             f"Generated by `{out['generated_by']}` from `{out['source']}`, rank {RANK}, "
             f"column `{COL}`.", "",
             "## Trough, and the two curves' agreement", "",
             "| model | corpus | layers | alg1 trough | diffpca trough | depth | Pearson | Spearman | gap at trough |",
             "|---|---|---|---|---|---|---|---|---|"]
    for tag in MODELS:
        for m in MODES:
            r = out["models"][tag][m]
            ta, td = r["alg1_trough"], r["diffpca_trough"]
            lines.append(
                f"| {tag} | {m} | {r['n_layers']} | {ta['rho']:.4f} @ L{ta['layer']} | "
                f"{td['rho']:.4f} @ L{td['layer']} | {ta['depth']:.0%} | "
                f"{r['pearson_alg1_diffpca']:+.4f} | {r['spearman_alg1_diffpca']:+.4f} | "
                f"{r['gap_at_alg1_trough']:+.4f} |")
    lines += ["", "## The diffpca advantage, layer by layer", "",
              "| model | corpus | mean gap | min | max | layers where diffpca < alg1 |",
              "|---|---|---|---|---|---|"]
    for tag in MODELS:
        for m in MODES:
            r = out["models"][tag][m]
            neg = r["gap_negative_layers"]
            lines.append(
                f"| {tag} | {m} | {r['gap_mean']:+.4f} | {r['gap_min']:+.4f} @ L{r['gap_min_layer']} | "
                f"{r['gap_max']:+.4f} @ L{r['gap_max_layer']} | {len(neg)} |")
    lines += ["", "## Guards", ""]
    for tag in MODELS:
        for m in MODES:
            r = out["models"][tag][m]
            ta = r["alg1_trough"]
            g = (f"interior guard OVERRODE a global argmin at L{ta['global_argmin_layer']} "
                 f"(rho={ta['global_argmin_rho']:.4f})" if ta["guard_overrode"]
                 else "global argmin and interior trough agree")
            lines.append(f"- **{tag} / {m}**: {g}; `alg1 == none` to "
                         f"{r['alg1_equals_none_max_abs_diff']:.2e}; "
                         f"pooled above alg1 on {len(r['pooled_above_alg1_layers'])} layers; "
                         f"random floor at the trough {r['random_floor_at_alg1_trough']:.4f}.")
    Path(__file__).with_name("b5_geometry.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
