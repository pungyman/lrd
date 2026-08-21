#!/usr/bin/env python
"""Joint-metric smoke read over the E6 phase-2 per-item CSVs (CPU only, no model).

Produced every number in docs/workshop/proposal_and_plan.md §1.2. This is the *starting point*
for task A1 (which adds problem-cluster bootstrap CIs, Holm correction, both '?' conventions,
and per-language rows) -- not the finished analysis.

Input: a directory of per-item CSVs named <model>__<shard>.csv, e.g.
    gemma-2-2b-it__all.csv, Qwen2.5-7B-Instruct__s1.csv
Populate it from the results branch:
    mkdir -p results/E8/items
    for m in gemma-2-2b-it Qwen2.5-3B-Instruct Llama-3.1-8B-Instruct \
             Mistral-7B-Instruct-v0.3 Phi-3.5-mini-instruct; do
      git show origin/e7-mgsm-results-2026-07-23:results/shards/$m/all/E6_phase2_items_$m.csv \
        > results/E8/items/${m}__all.csv
    done
    for sh in s1 s2 s3; do
      git show origin/e7-mgsm-results-2026-07-23:results/shards/Qwen2.5-7B-Instruct/$sh/E6_phase2_items_Qwen2.5-7B-Instruct.csv \
        > results/E8/items/Qwen2.5-7B-Instruct__$sh.csv
    done

Usage: E8_ITEMS_DIR=results/E8/items python scripts/e8_joint_metric_smoke.py
"""
import glob, os, re, collections
import pandas as pd, numpy as np

HI = ['de','en','es','fr','ja','ru','zh']; LO = ['bn','sw','th']
SP = os.environ.get("E8_ITEMS_DIR", "results/E8/items")

def load(model):
    fs = sorted(glob.glob(f"{SP}/{model}__*.csv"))
    d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    d['prob'] = d.id.str.extract(r'-(\d+)$').astype(int)
    d['fid'] = (d.output_lang == d.lang).astype(float)
    d['joint'] = (d.correct.astype(bool) & (d.output_lang == d.lang)).astype(float)
    d['correct'] = d.correct.astype(float)
    return d

def pooled(d, cond, langs, col):
    s = d[(d.cond == cond) & (d.lang.isin(langs))]
    return s[col].mean() if len(s) else np.nan

models = sorted({os.path.basename(f).split('__')[0] for f in glob.glob(f"{SP}/*.csv")})
for m in models:
    d = load(m)
    conds = [c for c in d.cond.unique()]
    order = ['clean','alg1_tuned','diffpca_tuned','leace_tuned','wiener_tuned','shrink_tuned',
             'diffpca_wiener_tuned','diffpca_oblique_tuned','diffpca_raw_tuned',
             'diffpca_raw_wiener_tuned','diffpca_raw_oblique_tuned']
    conds = [c for c in order if c in conds] + [c for c in conds if c not in order]
    print("="*112); print(f"{m}   (langs={d.lang.nunique()}, arms={len(conds)}, n/cell={len(d)//(len(conds)*d.lang.nunique())})")
    print("="*112)
    hdr = f"{'arm':<28}{'acc_HI':>8}{'fid_HI':>8}{'jnt_HI':>8}   {'acc_LO':>8}{'fid_LO':>8}{'jnt_LO':>8}   {'Δjnt_LO vs clean':>18}{'Δjnt_LO vs alg1':>17}"
    print(hdr); print("-"*112)
    base = {c: (pooled(d,c,LO,'joint')) for c in conds}
    for c in conds:
        row = (f"{c:<28}"
               f"{pooled(d,c,HI,'correct'):>8.3f}{pooled(d,c,HI,'fid'):>8.3f}{pooled(d,c,HI,'joint'):>8.3f}   "
               f"{pooled(d,c,LO,'correct'):>8.3f}{pooled(d,c,LO,'fid'):>8.3f}{pooled(d,c,LO,'joint'):>8.3f}   "
               f"{base[c]-base.get('clean',np.nan):>18.3f}{base[c]-base.get('alg1_tuned',np.nan):>17.3f}")
        print(row)
    print()
