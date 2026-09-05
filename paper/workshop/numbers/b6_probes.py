"""B6 -- do the subspaces carry language identity? The frozen and retrained probes.

Two probes answer two different questions about the same ablated activations.

  frozen     trained on CLEAN activations, evaluated on ABLATED ones. A drop means the language
             signal has MOVED relative to the readout that was reading it: displacement.
  retrained  trained AND evaluated on ABLATED activations. A drop means the signal is no longer
             linearly decodable at all: erasure.

Reads `results/E10/<tag>/E10_probe_erasure_<tag>.csv` and writes `b6_probes.{json,md}`.

Two things bound what this table may claim, and both are printed with it.

  * The clean probe is at CEILING (1.000). "retrained stays at 1.000" therefore means "not erased",
    never "unchanged in margin" -- a saturated probe cannot report a partial loss.
  * LEACE at lambda=1 guarantees analytically that no linear probe beats chance
    (docs/experiments/leace_wiener_explainer.md). It is absent from this sweep, which is why the
    sweep is informative: every operator here is an orthogonal projection, so every drop is
    empirical rather than constructed.

Run from the repo root:  python3 paper/workshop/numbers/b6_probes.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
MODELS = ["Qwen2.5-7B-Instruct", "Qwen3-8B", "DeepSeek-R1-Distill-Qwen-7B"]
HEADLINE = {"rank": 10, "lam": 1.0}


def load(tag: str) -> list[dict]:
    p = ROOT / "results" / "E10" / tag / f"E10_probe_erasure_{tag}.csv"
    if not p.exists():
        return []
    with p.open() as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        r["layer"] = int(r["layer"])
        r["rank"] = int(r["rank"])
        r["lam"] = float(r["lam"])
        r["acc"] = float(r["acc"])
        r["acc_floor"] = float(r["acc_floor"])
        r["trough_layer"] = int(r["trough_layer"])
    return rows


def pick(rows, **kw):
    out = [r for r in rows if all(r[k] == v for k, v in kw.items())]
    return out[0] if len(out) == 1 else None


def analyse(tag: str) -> dict:
    rows = load(tag)
    if not rows:
        return {"model_tag": tag, "present": False}
    tl = rows[0]["trough_layer"]
    at_trough = [r for r in rows if r["layer"] == tl]
    subspaces = sorted({r["subspace"] for r in rows} - {"clean"})

    headline = {}
    for sub in subspaces:
        f = pick(at_trough, subspace=sub, probe_kind="frozen", **HEADLINE)
        t = pick(at_trough, subspace=sub, probe_kind="retrained", **HEADLINE)
        if f and t:
            headline[sub] = {
                "frozen": round(f["acc"], 4),
                "retrained": round(t["acc"], 4),
                "floor": round(f["acc_floor"], 4),
                "frozen_over_floor": round(f["acc"] - f["acc_floor"], 4),
            }

    dose = {}
    for sub in subspaces:
        lams = sorted({r["lam"] for r in at_trough if r["subspace"] == sub and r["rank"] == 10})
        dose[sub] = {
            f"{lam:g}": {
                "frozen": (lambda r: round(r["acc"], 4) if r else None)(
                    pick(at_trough, subspace=sub, probe_kind="frozen", rank=10, lam=lam)),
                "retrained": (lambda r: round(r["acc"], 4) if r else None)(
                    pick(at_trough, subspace=sub, probe_kind="retrained", rank=10, lam=lam)),
            }
            for lam in lams
        }

    rank_curve = {}
    for sub in subspaces:
        rks = sorted({r["rank"] for r in at_trough if r["subspace"] == sub and r["lam"] == 1.0})
        rank_curve[sub] = {
            str(rk): {
                "frozen": (lambda r: round(r["acc"], 4) if r else None)(
                    pick(at_trough, subspace=sub, probe_kind="frozen", rank=rk, lam=1.0)),
                "retrained": (lambda r: round(r["acc"], 4) if r else None)(
                    pick(at_trough, subspace=sub, probe_kind="retrained", rank=rk, lam=1.0)),
            }
            for rk in rks
        }

    retrained = [r for r in rows if r["probe_kind"] == "retrained"]
    frozen_layers = sorted(
        [r for r in rows if r["subspace"] == "alg1" and r["rank"] == 10 and r["lam"] == 1.0
         and r["probe_kind"] == "frozen"],
        key=lambda r: r["layer"])

    clean = pick(rows, layer=tl, subspace="clean", probe_kind="retrained", rank=0, lam=0.0)

    return {
        "model_tag": tag,
        "present": True,
        "trough_layer": tl,
        "n_layers": len({r["layer"] for r in rows}),
        "clean_probe_acc": round(clean["acc"], 4) if clean else None,
        "floor_at_trough": round(at_trough[0]["acc_floor"], 4),
        "floor_range_over_layers": [round(min(r["acc_floor"] for r in rows), 4),
                                    round(max(r["acc_floor"] for r in rows), 4)],
        "floor_measured_by_label_permutation": rows[0]["floor_measured"] == "True",
        "headline_rank10_lam1_at_trough": headline,
        "dose_response_rank10_at_trough": dose,
        "rank_curve_lam1_at_trough": rank_curve,
        "retrained": {
            "n_cells": len(retrained),
            "min_acc": round(min(r["acc"] for r in retrained), 6),
            "min_cell": (lambda r: {"layer": r["layer"], "subspace": r["subspace"],
                                    "rank": r["rank"], "lam": r["lam"]})(
                min(retrained, key=lambda r: r["acc"])),
            "n_below_0.99": sum(1 for r in retrained if r["acc"] < 0.99),
        },
        "frozen_alg1_r10_lam1_by_layer": {str(r["layer"]): round(r["acc"], 4) for r in frozen_layers},
        "frozen_alg1_r10_lam1_layer_range": [
            round(min(r["acc"] for r in frozen_layers), 4),
            round(max(r["acc"] for r in frozen_layers), 4),
        ],
    }


def main() -> None:
    out = {
        "generated_by": "paper/workshop/numbers/b6_probes.py",
        "source": "results/E10/<tag>/E10_probe_erasure_<tag>.csv",
        "headline_cell": HEADLINE,
        "models": {tag: analyse(tag) for tag in MODELS},
        "missing": ["Qwen3-8B (job 301105 in flight as of 2026-09-02; L20 run archived under "
                    "results/E10/Qwen3-8B/superseded/ and must not be used)"],
    }
    Path(__file__).with_name("b6_probes.json").write_text(json.dumps(out, indent=2) + "\n")

    L = ["# B6 -- frozen and retrained language probes", "",
         f"Generated by `{out['generated_by']}` from `{out['source']}`. Headline cell: rank "
         f"{HEADLINE['rank']}, lambda {HEADLINE['lam']}, at each model's trough layer.", "",
         "`frozen` = probe trained on clean activations, evaluated on ablated ones (displacement).",
         "`retrained` = probe trained and evaluated on ablated activations (erasure).", ""]

    L += ["## Headline: at the trough, rank 10, lambda 1.0", "",
          "| model | subspace | frozen | retrained | floor |", "|---|---|---|---|---|"]
    for tag in MODELS:
        m = out["models"][tag]
        if not m["present"]:
            L.append(f"| {tag} | -- | *not on disk* | | |")
            continue
        for sub, v in m["headline_rank10_lam1_at_trough"].items():
            L.append(f"| {tag} (L{m['trough_layer']}) | {sub} | {v['frozen']:.3f} | "
                     f"{v['retrained']:.3f} | {v['floor']:.3f} |")

    L += ["", "## Erasure, across the whole sweep", ""]
    for tag in MODELS:
        m = out["models"][tag]
        if not m["present"]:
            continue
        r = m["retrained"]
        c = r["min_cell"]
        L.append(f"- **{tag}**: the retrained probe's minimum over all {r['n_cells']} cells is "
                 f"**{r['min_acc']:.4f}** (L{c['layer']}, {c['subspace']}, rank {c['rank']}, "
                 f"lambda {c['lam']:g}); {r['n_below_0.99']} cells fall below 0.99. Clean probe "
                 f"{m['clean_probe_acc']:.3f}, permutation floor {m['floor_at_trough']:.3f} at the "
                 f"trough ({m['floor_range_over_layers'][0]:.3f}-{m['floor_range_over_layers'][1]:.3f} "
                 f"over layers).")

    L += ["", "## Dose response of the frozen probe (rank 10, at the trough)", "",
          "| model | subspace | " + " | ".join(f"lam={l}" for l in ["0", "0.25", "0.5", "0.75", "1"]) + " |",
          "|---|---|---|---|---|---|---|"]
    for tag in MODELS:
        m = out["models"][tag]
        if not m["present"]:
            continue
        for sub, d in m["dose_response_rank10_at_trough"].items():
            cells = [f"{d[k]['frozen']:.3f}" if k in d and d[k]["frozen"] is not None else "--"
                     for k in ["0", "0.25", "0.5", "0.75", "1"]]
            L.append(f"| {tag} | {sub} | " + " | ".join(cells) + " |")

    L += ["", "## Frozen probe against rank (lambda 1.0, at the trough)", ""]
    for tag in MODELS:
        m = out["models"][tag]
        if not m["present"]:
            continue
        for sub, d in m["rank_curve_lam1_at_trough"].items():
            got = [(k, v["frozen"]) for k, v in d.items() if v["frozen"] is not None]
            L.append(f"- **{tag} / {sub}**: " + ", ".join(f"r={k} {v:.3f}" for k, v in got))

    L += ["", "## How brittle the frozen probe is", ""]
    for tag in MODELS:
        m = out["models"][tag]
        if not m["present"]:
            continue
        lo, hi = m["frozen_alg1_r10_lam1_layer_range"]
        L.append(f"- **{tag}**: alg1 rank-10 lambda-1 frozen accuracy ranges {lo:.3f} to {hi:.3f} "
                 f"across the {m['n_layers']} layers, and is not monotone in depth. It is an "
                 f"out-of-distribution readout, so a single-layer value carries less than it looks.")

    if out["missing"]:
        L += ["", "## Not measured here", ""] + [f"- {x}" for x in out["missing"]]
    Path(__file__).with_name("b6_probes.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
