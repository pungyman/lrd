"""Collect every number the talk's charts draw into one JSON, read only from released files.

Source is a checkout of the public release (github.com/pungyman/BeyondAccuracy); pass its path.
Nothing here is typed in by hand: if a slide number disagrees with the paper, the fix belongs in
the release, and this script should be re-run, not edited.

    python3 -I talk/build/prep_data.py <BeyondAccuracy checkout> talk/build/deck_data.json
"""
import csv
import json
import sys
from pathlib import Path

REL = Path(sys.argv[1])
OUT = Path(sys.argv[2])

MODELS = [
    ("Qwen2.5-7B-Instruct", "Qwen2.5-7B"),
    ("Qwen3-8B", "Qwen3-8B"),
    ("DeepSeek-R1-Distill-Qwen-7B", "R1-Distill-7B"),
    ("GLM-Z1-9B-0414", "GLM-Z1-9B"),
]
NINE = ["bn", "de", "es", "fr", "ja", "ru", "sw", "te", "th"]
LOW = ["bn", "sw", "te", "th"]


def rows(path):
    with open(REL / path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def interior_trough(curve):
    """The interior argmin over 0.15 <= k/(K-1) <= 0.95, the rule in src/trough.py."""
    n = len(curve)
    ok = [k for k in range(n) if 0.15 <= k / (n - 1) <= 0.95]
    return min(ok, key=lambda k: curve[k])


data = {"source": "github.com/pungyman/BeyondAccuracy (public release)", "files": {}}

# --- Motivation: native-prompt MGSM accuracy by language (prompt-control clean arm, 1,024 cap).
f = "results/E8/promptctl_agg_Qwen2.5-7B-Instruct.csv"
seen = {}
for r in rows(f):
    if r["cond"] == "clean" and r["lang"] not in seen:
        seen[r["lang"]] = {"acc": 100 * float(r["acc"]), "trunc": 100 * float(r["truncation_rate"])}
data["motivation"] = {"model": "Qwen2.5-7B-Instruct", "langs": seen}
data["files"]["motivation"] = f

# --- Capture: rank-10 rho over depth, both estimators, both corpora, four models.
cap = {}
for tag, short in MODELS:
    cap[short] = {}
    for corpus in ("math", "mgsm"):
        f = f"results/E3/{tag}/E3_rank_sweep_{corpus}_{tag}_n7500.csv"
        rs = [r for r in rows(f) if r["rank"] == "10"]
        by = {}
        for r in rs:
            by.setdefault(r["subspace"], {})[int(r["layer"])] = r
        n = max(by["alg1"]) + 1
        a = [float(by["alg1"][k]["rho_perprompt"]) for k in range(n)]
        d = [float(by["diffpca"][k]["rho_perprompt"]) for k in range(n)]
        t = interior_trough(a)
        rand = by.get("random", {}).get(t)
        cap[short][corpus] = {
            "n_layers": n,
            "alg1": a,
            "diffpca": d,
            "trough": t,
            "alg1_at_trough": a[t],
            "diffpca_at_trough": d[t],
            "floor_at_trough": float(by["alg1"][t]["rho_floor"]),
            "random_at_trough": float(rand["rho_perprompt"]) if rand else None,
        }
        data["files"].setdefault("capture", []).append(f)
    # rank sweep at the trough for the backup slide (MATH, diffpca)
    f = f"results/E3/{tag}/E3_rank_sweep_math_{tag}_n7500.csv"
    t = cap[short]["math"]["trough"]
    cap[short]["math"]["diffpca_by_rank"] = {
        r["rank"]: float(r["rho_perprompt"])
        for r in rows(f) if r["subspace"] == "diffpca" and int(r["layer"]) == t
    }
data["capture"] = cap

# --- Probes: frozen vs retrained at each model's trough, rank 10, full projection.
pr = {}
for tag, short in MODELS:
    f = f"results/E10/{tag}/E10_probe_erasure_{tag}.csv"
    rs = rows(f)
    t = int(rs[0]["trough_layer"])
    cell = lambda sub, kind: [r for r in rs if int(r["layer"]) == t and r["subspace"] == sub
                              and r["rank"] == "10" and float(r["lam"]) == 1.0 and r["probe_kind"] == kind]
    retr = [float(r["acc"]) for r in rs if r["probe_kind"] == "retrained" and r["subspace"] != "clean"]
    pr[short] = {
        "trough": t,
        "frozen_alg1": float(cell("alg1", "frozen")[0]["acc"]),
        "frozen_diffpca": float(cell("diffpca", "frozen")[0]["acc"]),
        "frozen_pooled": float(cell("pooled", "frozen")[0]["acc"]),
        "retrained_alg1": float(cell("alg1", "retrained")[0]["acc"]),
        "retrained_diffpca": float(cell("diffpca", "retrained")[0]["acc"]),
        "floor": float(cell("alg1", "frozen")[0]["acc_floor"]),
        "retrained_min_all_cells": min(retr),
        "n_retrained_cells": len(retr),
        # frozen probe vs strength at the trough, rank 10 (the strength sweep slice)
        "frozen_by_lambda": {
            sub: {r["lam"]: float(r["acc"]) for r in rs
                  if int(r["layer"]) == t and r["subspace"] == sub and r["rank"] == "10" and r["probe_kind"] == "frozen"}
            for sub in ("alg1", "diffpca", "pooled", "random")
        },
    }
    data["files"].setdefault("probes", []).append(f)
data["probes"] = pr

# --- Intervention grid: 37 arms, pooled over all eleven languages (and the two subsets).
f = "results/E9/joint_pooled_Qwen2.5-7B-Instruct.csv"
grid = {}
for r in rows(f):
    g = grid.setdefault(r["pool"], {})
    rec = {"acc": 100 * float(r["correct"]), "fid": 100 * float(r["fid_strict"]),
           "joint": 100 * float(r["joint"]), "trunc": 100 * float(r["trunc_rate"])}
    if r["cond"] != "clean":
        for m, k in (("dA", "correct"), ("dF", "fid_strict"), ("dJ", "joint")):
            rec[m] = 100 * float(r[f"d_{k}_vs_clean"])
            rec[m + "_lo"] = 100 * float(r[f"d_{k}_vs_clean_lo"])
            rec[m + "_hi"] = 100 * float(r[f"d_{k}_vs_clean_hi"])
            rec[m + "_p_holm"] = float(r[f"d_{k}_vs_clean_p_holm"])
    g[r["cond"]] = rec
data["grid"] = grid
data["files"]["grid"] = f

# --- Prompt-language switch, nine languages, from the paper's own asset file.
f = "paper/workshop/numbers/intervention_prompt_comparison.json"
pc = json.load(open(REL / f, encoding="utf-8"))
data["prompt_switch"] = {
    m: {"en": v["pivots"]["en"], "zh": v["pivots"]["zh"],
        "zhao_dA": v.get("zhao_accuracy_delta"), "zhao_dF": v.get("zhao_fidelity_delta"),
        "translate_test_dA": v.get("translate_test_accuracy_delta")}
    for m, v in pc["models"].items()
}
data["files"]["prompt_switch"] = f

# --- GLM explicit target-language instruction, both seeds, nine languages.
glm = {}
for seed in (0, 1):
    f = f"results/E8/promptctl_joint_GLM-Z1-9B-0414_glm-v2-seed{seed}.csv"
    rs = rows(f)
    glm[seed] = {}
    for c in ("clean", "en_cot", "en_cot_target", "zh_cot", "zh_cot_target"):
        sel = [r for r in rs if r["cond"] == c and r["lang"] in NINE]
        assert len(sel) == 9, (c, len(sel))
        glm[seed][c] = {k: 100 * sum(float(r[k2]) for r in sel) / 9
                        for k, k2 in (("acc", "accuracy"), ("fid", "fidelity_strict"), ("joint", "joint"))}
    data["files"].setdefault("glm_instruction", []).append(f)
data["glm_instruction"] = glm

# --- Zhao et al. reported averages, as transcribed in the release.
f = "paper/workshop/numbers/zhao2025_mgsm_table1.json"
z = json.load(open(REL / f, encoding="utf-8"))
data["zhao"] = {m: v["reported_average"] for m, v in z["models"].items()}
data["files"]["zhao"] = f

OUT.write_text(json.dumps(data, indent=1), encoding="utf-8")

# Read-back of the numbers the slides state in prose, so a drift is visible at build time.
g = data["grid"]["all11"]
print("clean", {k: round(v, 2) for k, v in g["clean"].items()})
for c in ("e9_alg1_proj_r10_d050", "e9_alg1_proj_r1_d100"):
    print(c, {k: round(g[c][k], 2) for k in ("acc", "fid", "joint", "dA", "dF", "dJ", "dJ_lo", "dJ_hi", "dJ_p_holm")})
pos = sorted(((c, round(v["dJ"], 2)) for c, v in g.items() if c != "clean" and v["dJ"] > 0), key=lambda t: -t[1])
print("joint > clean:", pos, "| acc > clean:", sum(1 for c, v in g.items() if c != "clean" and v["dA"] > 0))
lo = data["grid"]["low"]["e9_alg1_proj_r1_d100"]
print("low pool r1:", round(lo["dJ"], 2), round(lo["dJ_lo"], 2), round(lo["dJ_hi"], 2), lo["dJ_p_holm"])
for m, v in data["capture"].items():
    print(m, "math trough", v["math"]["trough"], round(v["math"]["alg1_at_trough"], 3), round(v["math"]["diffpca_at_trough"], 3),
          "| mgsm", v["mgsm"]["trough"], round(v["mgsm"]["alg1_at_trough"], 3), round(v["mgsm"]["diffpca_at_trough"], 3),
          "| floor", round(v["math"]["floor_at_trough"], 4), "rand", v["math"]["random_at_trough"])
for m, v in data["probes"].items():
    print(m, {k: (round(x, 4) if isinstance(x, float) else x) for k, x in v.items()})
print("GLM", json.dumps(data["glm_instruction"]))
