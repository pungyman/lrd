"""Combine + report all completed E7 fixed-λ head-to-head batches (read-only, no GPU).

Three metric views per language:
  - accuracy: numeric MGSM answer correct (language-agnostic — the Zhao baseline / primary)
  - fidelity: fraction of *detectable* answers emitted in the target language (the G3 guard)
  - joint:    correct AND in the target language (the 'assistant utility' view; strict = a bare-number
              '?' detection counts as NOT in-language, lenient = gives '?' the benefit of the doubt)

Prints per-language tables, the diffpca−alg1 head-to-head under BOTH accuracy and joint, each arm vs
clean under both, and the low-resource pooled cluster-bootstrap. Run after each batch.
"""
import sys, pathlib, glob
_root = pathlib.Path("/Users/shaanilpunglia/Projects/LRD"); sys.path.insert(0, str(_root / "src"))
import pandas as pd
from evaluate import paired_delta, low_resource_summary, LOW_RESOURCE
from config import RESULTS_DIR

TAG = "Qwen2.5-3B-Instruct"
files = [f for f in sorted(glob.glob(str(RESULTS_DIR / f"E5_E7_fixedhth_b*_{TAG}.csv"))) if "_agg_" not in f]
if not files:
    sys.exit("no batch item CSVs found yet (E5_E7_fixedhth_b*_...csv)")
print("combining batches:", *[pathlib.Path(f).name for f in files], sep="\n  ")
df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
df = df.drop_duplicates(subset=["model", "task", "lang", "id", "cond"], keep="last")

# derived per-item columns
ol = df["output_lang"].astype(str)
df["in_lang"] = ol == df["lang"]
df["joint"] = df["correct"] & df["in_lang"]                       # strict: '?' (bare number) -> not in-lang
df["joint_lenient"] = df["correct"] & (df["in_lang"] | (ol == "?"))
langs = sorted(df["lang"].unique())
LR = [l for l in langs if l in LOW_RESOURCE]
print(f"\nlangs: {langs} (low-resource: {LR}) | conds: {sorted(df['cond'].unique())} | rows: {len(df)}")

def fid_of(g):
    d = g[g["output_lang"].astype(str) != "?"]
    return float((d["output_lang"] == g.name).mean()) if len(d) else float("nan")

acc = df.groupby(["lang", "cond"])["correct"].mean().unstack()
fid = df.groupby("lang").apply(lambda gl: gl.groupby("cond").apply(fid_of)).unstack() \
        if False else pd.DataFrame({c: df[df.cond == c].groupby("lang").apply(fid_of) for c in df.cond.unique()})
jnt = df.groupby(["lang", "cond"])["joint"].mean().unstack()

print("\n=== accuracy (numeric answer correct) ===");            print(acc.to_string())
print("\n=== response fidelity (answer in target language) ==="); print(fid.to_string())
print("\n=== JOINT (correct AND in target language) ===");        print(jnt.to_string())

def hth(metric_col, cb="diffpca_paperfixed", ca="alg1_paperfixed"):
    d = df.assign(correct=df[metric_col])
    return paired_delta(d, cb, ca)

print("\n=== HEAD-TO-HEAD  diffpca − alg1  (paired) ===")
for name, col in [("accuracy", "correct"), ("joint", "joint")]:
    h = hth(col)[["lang", "delta", "delta_lo", "delta_hi", "low_resource"]].rename(columns={"delta": f"{name}_Δ"})
    print(f"\n[{name}]");  print(h.to_string(index=False))

print("\n=== vs clean  (diffpca−clean / alg1−clean) ===")
for name, col in [("accuracy", "correct"), ("joint", "joint")]:
    dc = hth(col, "diffpca_paperfixed", "clean")[["lang", "delta"]].rename(columns={"delta": "diffpca−clean"})
    ac = hth(col, "alg1_paperfixed", "clean")[["lang", "delta"]].rename(columns={"delta": "alg1−clean"})
    m = dc.merge(ac, on="lang")
    print(f"\n[{name}]");  print(m.to_string(index=False))

if LR:
    print("\n=== low-resource pooled (cluster bootstrap), diffpca − alg1 ===")
    for name, col in [("accuracy", "correct"), ("joint", "joint")]:
        d = df.assign(correct=df[col])
        lr = low_resource_summary(hth(col), d, cond_b="diffpca_paperfixed", cond_a="alg1_paperfixed")
        row = lr[lr["low_resource"]]
        print(f"[{name}] ", row[["delta", "delta_lo", "delta_hi"]].to_string(index=False, header=False))
