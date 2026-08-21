#!/usr/bin/env python
"""A2 -- re-score response fidelity with Zhao et al.'s own language-ID instrument (CPU, no GPU).

Task A2 of docs/workshop/proposal_and_plan.md. Our fidelity metric uses `scoring.detlang`
(langdetect + script rules, '?' excluded from the denominator). Zhao et al. use fasttext
**GlotLID** top-1 against a hardcoded per-language label, on the newline-flattened full text,
with NO undetectable bucket -- every row gets a label and a mismatch scores 0
(`FreeEvalLM/freeEvalLM/tasks/language_fidelity/fidelity_evaluator.py`).

Running both instruments over the SAME stored responses closes the "your language detector is
just worse than ours" escape route, and tells us whether the joint-metric verdict is
instrument-independent.

Model: models/glotlid/model.bin (1.6 GB, cis-lmu/glotlid on HF -- the same `glotlid/model.bin`
their evaluator loads). Not committed (models/ is gitignored).

Note on fasttext-wheel 0.9.2 + numpy 2: the high-level `predict()` wrapper calls
`np.array(probs, copy=False)`, which raises under numpy>=2. `f.multilinePredict` skips that
wrapper entirely and batches, so it is both the working path and the fast one.

Input:  results/E8/items/<model>__<shard>.csv  (same staging as e8_joint_metric.py)
Output: results/E8/glotlid_items_<model>.csv     -- per item: both instruments' verdicts
        results/E8/glotlid_perlang_<model>.csv   -- arm x lang, fidelity under both
        results/E8/glotlid_compare.csv           -- pooled, both instruments, Δjoint vs clean
        stdout: the agreement table and the instrument-swap verdict

Usage: python scripts/e8_glotlid_rescore.py
"""
from __future__ import annotations

import glob
import os
import pathlib
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ITEMS_DIR = os.environ.get("E8_ITEMS_DIR", "results/E8/items")
OUT_DIR = pathlib.Path(os.environ.get("E8_OUT_DIR", "results/E8"))
GLOTLID = os.environ.get("E8_GLOTLID", "models/glotlid/model.bin")
BATCH = int(os.environ.get("E8_GLOTLID_BATCH", "4096"))

HIGH = ["de", "en", "es", "fr", "ja", "ru", "zh"]
LOW = ["bn", "sw", "th"]
POOLS = {"high": HIGH, "low": LOW}

# Zhao's hardcoded label map, extended to all 11 MGSM languages. Every label verified present
# in the model's 2102-label set.
LABEL = {
    "en": "__label__eng_Latn", "de": "__label__deu_Latn", "es": "__label__spa_Latn",
    "fr": "__label__fra_Latn", "ru": "__label__rus_Cyrl", "ja": "__label__jpn_Jpan",
    "zh": "__label__cmn_Hani", "bn": "__label__ben_Beng", "sw": "__label__swh_Latn",
    "te": "__label__tel_Telu", "th": "__label__tha_Thai",
}
REV = {v: k for k, v in LABEL.items()}
UNDET = {"?", "nan", "none", ""}


def flatten(s: object) -> str:
    """fasttext predicts one line at a time; a bare newline raises. Empty -> a single space so
    the row still receives a label (matching their no-undetectable-bucket behaviour)."""
    t = "" if s is None or (isinstance(s, float) and np.isnan(s)) else str(s)
    t = t.replace("\n", " ").replace("\r", " ").replace("\t", " ").replace("\v", " ").strip()
    return t or " "


def glotlid_labels(model, texts: list[str]) -> list[str]:
    out: list[str] = []
    for i in range(0, len(texts), BATCH):
        chunk = [flatten(t) + "\n" for t in texts[i:i + BATCH]]
        labels, _ = model.f.multilinePredict(chunk, 1, 0.0, "strict")
        out.extend(l[0] if l else "" for l in labels)
    return out


def main() -> None:
    import fasttext

    if not os.path.exists(GLOTLID):
        raise SystemExit(f"GlotLID model not found at {GLOTLID}\n"
                         f"  curl -sSL -o {GLOTLID} "
                         f"https://huggingface.co/cis-lmu/glotlid/resolve/main/model.bin")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model = fasttext.load_model(GLOTLID)

    models = sorted({os.path.basename(f).split("__")[0] for f in glob.glob(f"{ITEMS_DIR}/*.csv")})
    per_lang_all, cmp_all, agree_rows = [], [], []

    for m in models:
        d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{ITEMS_DIR}/{m}__*.csv"))],
                      ignore_index=True)
        d["glot_label"] = glotlid_labels(model, d["output"].tolist())
        d["glot_lang"] = d["glot_label"].map(REV).fillna("other")

        ol = d["output_lang"].astype(str).str.strip().str.lower()
        d["det_undet"] = d["output_lang"].isna() | ol.isin(UNDET)
        d["fid_det"] = (d["output_lang"] == d["lang"]).astype(float)
        d["fid_glot"] = (d["glot_label"] == d["lang"].map(LABEL)).astype(float)
        d["correct"] = d["correct"].astype(float)
        d["joint_det"] = (d["correct"].astype(bool) & d["fid_det"].astype(bool)).astype(float)
        d["joint_glot"] = (d["correct"].astype(bool) & d["fid_glot"].astype(bool)).astype(float)

        agree_rows.append({
            "model": m, "n": len(d),
            "binary_agreement": float((d.fid_det == d.fid_glot).mean()),
            "lang_agreement_detectable": float(
                (d.loc[~d.det_undet, "output_lang"] == d.loc[~d.det_undet, "glot_lang"]).mean()),
            "det_undet_rate": float(d.det_undet.mean()),
            "glot_other_rate": float((d.glot_lang == "other").mean()),
            "fid_det_mean": float(d.fid_det.mean()), "fid_glot_mean": float(d.fid_glot.mean()),
        })

        keep = ["model", "task", "lang", "cond", "id", "correct", "output_lang", "glot_lang",
                "fid_det", "fid_glot", "joint_det", "joint_glot", "truncated"]
        d[keep].to_csv(OUT_DIR / f"glotlid_items_{m}.csv", index=False)

        pl = d.groupby(["cond", "lang"]).agg(
            n=("correct", "size"), acc=("correct", "mean"),
            fid_det=("fid_det", "mean"), fid_glot=("fid_glot", "mean"),
            joint_det=("joint_det", "mean"), joint_glot=("joint_glot", "mean"),
        ).reset_index()
        pl.insert(0, "model", m)
        pl.to_csv(OUT_DIR / f"glotlid_perlang_{m}.csv", index=False)
        per_lang_all.append(pl)

        for pool, langs in POOLS.items():
            s = pl[pl.lang.isin(langs)]
            base = s[s.cond == "clean"]
            for arm in s.cond.unique():
                a = s[s.cond == arm]
                row = {"model": m, "pool": pool, "cond": arm,
                       "acc": a.acc.mean(),
                       "fid_det": a.fid_det.mean(), "fid_glot": a.fid_glot.mean(),
                       "joint_det": a.joint_det.mean(), "joint_glot": a.joint_glot.mean()}
                if not base.empty:
                    row["d_joint_det"] = a.joint_det.mean() - base.joint_det.mean()
                    row["d_joint_glot"] = a.joint_glot.mean() - base.joint_glot.mean()
                cmp_all.append(row)

    agree = pd.DataFrame(agree_rows)
    cmp = pd.DataFrame(cmp_all)
    pd.concat(per_lang_all, ignore_index=True).to_csv(OUT_DIR / "glotlid_perlang_all.csv", index=False)
    cmp.to_csv(OUT_DIR / "glotlid_compare.csv", index=False)
    agree.to_csv(OUT_DIR / "glotlid_agreement.csv", index=False)

    print("=" * 104)
    print("INSTRUMENT AGREEMENT  (detlang vs GlotLID, on identical stored responses)")
    print("=" * 104)
    print(f"{'model':<26}{'n':>7}{'in-lang agree':>15}{'lang agree':>12}"
          f"{'fid detlang':>13}{'fid GlotLID':>13}{'glot=other':>12}")
    print("-" * 104)
    for _, r in agree.iterrows():
        print(f"{r.model:<26}{int(r.n):>7}{r.binary_agreement:>15.3f}"
              f"{r.lang_agreement_detectable:>12.3f}{r.fid_det_mean:>13.3f}"
              f"{r.fid_glot_mean:>13.3f}{r.glot_other_rate:>12.3f}")

    print("\n" + "=" * 104)
    print("DOES THE VERDICT SURVIVE THE INSTRUMENT SWAP?  Δjoint vs clean, low-resource pool")
    print("=" * 104)
    key = ["alg1_tuned", "diffpca_tuned", "leace_tuned", "wiener_tuned"]
    print(f"{'model':<26}{'arm':<16}{'Δjoint detlang':>16}{'Δjoint GlotLID':>16}{'agree sign?':>13}")
    print("-" * 104)
    for m in agree.model:
        g = cmp[(cmp.model == m) & (cmp.pool == "low") & (cmp.cond.isin(key))]
        for _, r in g.iterrows():
            same = "yes" if np.sign(r.d_joint_det) == np.sign(r.d_joint_glot) else "NO"
            print(f"{m:<26}{r.cond:<16}{r.d_joint_det:>+16.3f}{r.d_joint_glot:>+16.3f}{same:>13}")
    print(f"\nwrote {OUT_DIR}/glotlid_{{items,perlang}}_<model>.csv, glotlid_compare.csv, "
          f"glotlid_agreement.csv")


if __name__ == "__main__":
    main()
