"""Summary figure for the E7 local fixed-λ head-to-head (read-only; run with matplotlib available).

Two panels:
  A. diffpca − alg1 per language under accuracy vs the joint metric — the metric flip.
  B. response fidelity (alg1 vs diffpca) per language — why it flips (Alg1's language collapse).
Saves results/E7_fixedhth_summary_<tag>.png.
"""
import sys, pathlib, glob
_root = pathlib.Path("/Users/shaanilpunglia/Projects/LRD"); sys.path.insert(0, str(_root / "src"))
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import RESULTS_DIR
from evaluate import LOW_RESOURCE

TAG = "Qwen2.5-3B-Instruct"
files = [f for f in sorted(glob.glob(str(RESULTS_DIR / f"E5_E7_fixedhth_b*_{TAG}.csv"))) if "_agg_" not in f]
df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True).drop_duplicates(
    subset=["model", "task", "lang", "id", "cond"], keep="last")
ol = df["output_lang"].astype(str)
df["joint"] = df["correct"] & (ol == df["lang"])

order = df[df.cond == "clean"].groupby("lang")["correct"].mean() \
          .sort_values(ascending=False).index.tolist()   # descending clean accuracy (all langs present)
def perlang(col, cond):
    return df[df.cond == cond].groupby("lang")[col].mean()
def delta(col):
    return (perlang(col, "diffpca_paperfixed") - perlang(col, "alg1_paperfixed")).reindex(order)
def fid(cond):
    d = df[(df.cond == cond) & (ol != "?")]
    return (d["output_lang"] == d["lang"]).groupby(d["lang"]).mean().reindex(order)

acc_d, jnt_d = delta("correct"), delta("joint")
fid_a = fid("alg1_paperfixed").fillna(0); fid_d = fid("diffpca_paperfixed").fillna(0)
x = np.arange(len(order)); w = 0.38
lr_mask = [l in LOW_RESOURCE for l in order]

fig, (axA, axB) = plt.subplots(1, 2, figsize=(12, 4.4))

axA.axhline(0, color="#444", lw=0.8)
axA.bar(x - w/2, acc_d.values, w, label="accuracy", color="#c44e52")
axA.bar(x + w/2, jnt_d.values, w, label="joint (correct & in-lang)", color="#4c72b0")
axA.set_xticks(x); axA.set_xticklabels([l.upper() + ("*" if m else "") for l, m in zip(order, lr_mask)])
axA.set_title("A. DiffPCA − Alg1  (▲ = DiffPCA better)", fontsize=11, loc="left")
axA.set_ylabel("paired Δ"); axA.legend(fontsize=8, loc="lower right")
axA.annotate("low-resource pool:  accuracy −0.045 [−0.071,−0.017]   joint +0.011 [+0.004,+0.019]",
             (0.5, -0.28), xycoords="axes fraction", ha="center", fontsize=8.5, color="#333")

axB.bar(x - w/2, fid_a.values, w, label="alg1", color="#c44e52")
axB.bar(x + w/2, fid_d.values, w, label="diffpca", color="#4c72b0")
axB.axhline(1.0, color="#888", lw=0.7, ls=":"); axB.text(len(order)-1, 1.02, "clean ≈ 1.0", fontsize=8, color="#888", ha="right")
axB.set_xticks(x); axB.set_xticklabels([l.upper() + ("*" if m else "") for l, m in zip(order, lr_mask)])
axB.set_ylim(0, 1.1); axB.set_title("B. Response fidelity (answer in target language)", fontsize=11, loc="left")
axB.set_ylabel("fidelity"); axB.legend(fontsize=8, loc="upper right")

fig.suptitle("Qwen2.5-3B · fixed Zhao schedule (untuned) · rank 10 · MGSM n=250   (* = low-resource)",
             fontsize=11, y=1.00)
fig.tight_layout()
out = RESULTS_DIR / f"E7_fixedhth_summary_{TAG}.png"
fig.savefig(out, dpi=150, bbox_inches="tight")
print("wrote", out)
