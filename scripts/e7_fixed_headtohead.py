#!/usr/bin/env python
"""E7 fixed-λ head-to-head: alg1 vs diffpca (rank 10) at Zhao's fixed schedule — NO tuning.

User spec (2026-07-24):
  - model  Qwen2.5-3B-Instruct; subspaces built on the FULL n=7500 MATH cache (all 11 langs)
  - rank   10 (== cfg.rank); DiffPCA angular (nb08's headline diffpca arm)
  - eval   MGSM, all 11 langs, ALL 250 items/lang (no dev/test split — nothing is tuned)
  - decode greedy (temp=0), max_new_tokens=512  (Qwen2.5-3B registry default)
  - edit   hard projection, scope=prompt_only, Zhao's depth-scaled FIXED schedule
           (paper_fixed_schedule): 36L -> ablate 13..25 @ +0.3, re-inject 26..35 @ -0.3,
           IDENTICAL for both arms so ONLY the span differs (the clean span isolation).
  - conds  clean / alg1_paperfixed / diffpca_paperfixed
  - RAM    the ~23 GB fp32 cache is used ONLY to build the (d,10) bases, then freed; the bases
           are cached to disk so a re-run / probe never touches the big cache again.

This is deliberately NOT wired into e5_scaleout / nb08 (which always tune). Artifacts use a
non-canonical `E7_fixedhth_*` prefix so they can't be globbed into the Table-1 ledger.

Probe knobs (measure before committing to the full ~2-6 h run):
  HTH_LANGS=en          # comma list; default = all 11
  HTH_N=20              # items/lang; default = all 250
  HTH_DTYPE=bf16        # bf16|fp16|fp32 (fall back if bf16-on-MPS misbehaves)
  E5_EVAL_BATCH / E5_EVAL_MAX_BATCH_TOKENS   # run_eval batching (defaults 16 / 4096)
"""
from __future__ import annotations
import gc, os, sys, time, pathlib

_root = next(p for p in [pathlib.Path.cwd(), *pathlib.Path.cwd().parents] if (p / "src" / "config.py").exists())
sys.path.insert(0, str(_root / "src"))

import torch
import pandas as pd

from config import Config, set_seeds, get_device, results_path, ACTS_DIR
from extract import load_model_and_tokenizer, load_or_extract_acts
from candidates import build_layer_subspaces
from benchmarks import eval_languages, load_benchmark
from intervene import InterventionSpec, MaskHolder, build_layer_hooks
from evaluate import run_eval, aggregate, paired_delta, low_resource_summary, write_results, LOW_RESOURCE
from tuning import paper_fixed_schedule

set_seeds(0)

_DT = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[os.environ.get("HTH_DTYPE", "bf16")]
cfg = Config(model_name=os.environ.get("E5_MODEL", "Qwen/Qwen2.5-3B-Instruct"),
             n_samples=int(os.environ.get("E5_N_SAMPLES", "7500")), dtype=_DT)
RANK = int(os.environ.get("HTH_RANK", str(cfg.rank)))          # cfg.rank == n_langs-1 == 10
TAG = cfg.model_name.split("/")[-1]
device = get_device()

LANGS = (os.environ["HTH_LANGS"].split(",") if os.environ.get("HTH_LANGS")
         else list(eval_languages("mgsm", cfg)))               # all 11 by default
N_ITEMS = int(os.environ["HTH_N"]) if os.environ.get("HTH_N") else None   # None -> all 250
N_SHOT = 8
# HTH_BATCH suffixes the persisted CSVs/log so staged batches (3 langs at a time) accumulate as
# separate files instead of clobbering each other; combine the per-batch item CSVs at the end.
BATCH = os.environ.get("HTH_BATCH", "")
_sfx = f"_{BATCH}" if BATCH else ""

PROG = results_path(f"E7_fixedhth_progress{_sfx}_{TAG}.log", TAG)
PROGBAR = results_path(f"E7_fixedhth_bar_{TAG}.txt", TAG)           # FIXED path (the live-relay target), overwritten each batch
def prog(msg):
    line = f"{time.strftime('%H:%M:%S')}  {msg}"
    with open(PROG, "a") as f:
        f.write(line + "\n")
    print(line, flush=True)

prog(f"=== E7 fixed-λ head-to-head | {TAG} | device {device} | dtype {_DT} | rank {RANK} "
     f"| langs {LANGS} | n/lang {N_ITEMS or 'all(250)'} ===")

# --- subspaces: build once from the big cache, then cache to disk (bases are tiny) --------------
subs_file = results_path(f"E7_fixedhth_subs_{TAG}_r{RANK}_n{cfg.n_samples}.pt", TAG)
if subs_file.exists():
    blob = torch.load(subs_file)
    subs_alg1, subs_diff, n_layers = blob["alg1"], blob["diffpca"], blob["n_layers"]
    prog(f"loaded cached subspaces {subs_file.name} (n_layers={n_layers}) — big cache NOT touched")
else:
    cache_pt = ACTS_DIR / f"acts_{TAG}_n{cfg.n_samples}_stratified-s0.pt"
    if not cache_pt.exists():
        sys.exit(
            f"\nMISSING n={cfg.n_samples} cache: {cache_pt}\n"
            f"Refusing to run — load_or_extract_acts would RE-EXTRACT (run the model over "
            f"{cfg.n_samples} prompts, hours).\nStage it from S3 first (after `aws sso login`):\n"
            f"  aws s3 cp s3://echome-tts-project/LRD/h100-2026-07-11/activations/{cache_pt.name} {ACTS_DIR}/\n"
            f"  aws s3 cp s3://echome-tts-project/LRD/h100-2026-07-11/activations/{cache_pt.name[:-3]}.meta.json {ACTS_DIR}/\n")
    prog(f"loading n={cfg.n_samples} cache (~fp32, big) to build the rank-{RANK} bases ...")
    acts = load_or_extract_acts(cfg)                            # {lang: (n, n_layers, d)}, CPU fp32
    n_layers = int(next(iter(acts.values())).shape[1])
    prog(f"cache loaded ({len(acts)} langs, n_layers={n_layers}); building alg1 + diffpca(angular) bases ...")
    subs_alg1 = build_layer_subspaces(acts, range(n_layers), name="alg1", rank=RANK)
    subs_diff = build_layer_subspaces(acts, range(n_layers), name="diffpca", rank=RANK, diffpca_angular=True)
    torch.save({"alg1": subs_alg1, "diffpca": subs_diff, "n_layers": n_layers}, subs_file)
    del acts; gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    prog(f"bases built + saved to {subs_file.name}; big cache FREED")

# --- Zhao's fixed schedule (depth-scaled), identical for both arms ------------------------------
paper_lam = paper_fixed_schedule(n_layers)
_ablate = sorted(l for l, v in paper_lam.items() if v > 0)
_inject = sorted(l for l, v in paper_lam.items() if v < 0)
prog(f"paper_fixed_schedule({n_layers}): ablate {_ablate[0]}..{_ablate[-1]} @ +{paper_lam[_ablate[0]]} | "
     f"re-inject {_inject[0]}..{_inject[-1]} @ {paper_lam[_inject[0]]}")

# --- model (bf16 on MPS by default) -------------------------------------------------------------
prog("loading model ...")
model, tok = load_model_and_tokenizer(cfg, device)
prog("model loaded; starting MGSM eval (clean / alg1_paperfixed / diffpca_paperfixed)")

def _hooks(subs):
    mh = MaskHolder(scope="prompt_only")
    return build_layer_hooks(InterventionSpec(subspaces=subs, lam=paper_lam, scope="prompt_only"),
                             mask_holder=mh), mh

def _fid(df, lang):
    """Per-lang response fidelity (aggregate()'s definition): frac of non-'?' answers in target lang."""
    d = df[df["output_lang"].astype(str) != "?"]
    return float((d["output_lang"] == lang).mean()) if len(d) else float("nan")

# --- progress bar: pre-load all langs (warms datasets + fixes the exact total), advance per batch --
prog("pre-loading MGSM items for all langs (warms datasets; sets the progress total) ...")
items_by_lang = {l: load_benchmark("mgsm", l, "test", cfg=cfg, n=N_ITEMS, seed=0, n_shot=N_SHOT)
                 for l in LANGS}
N_TOTAL = sum(len(v) for v in items_by_lang.values()) * 3          # 3 conditions per item
prog(f"{sum(len(v) for v in items_by_lang.values())} items x 3 conds = {N_TOTAL} generations to run")

_done = 0
_t0_run = time.time()
_cur = {"lang": "", "cond": ""}
def _hms(s):
    if s != s:  # NaN
        return "--"
    s = int(s)
    return f"{s//3600}h{(s % 3600)//60:02d}m" if s >= 3600 else f"{s//60}m{s % 60:02d}s"
def _write_bar():
    frac = _done / N_TOTAL if N_TOTAL else 0.0
    el = time.time() - _t0_run
    eta = (el / frac - el) if frac > 0.02 else float("nan")
    filled = int(round(28 * frac))
    bar = "█" * filled + "░" * (28 - filled)
    with open(PROGBAR, "w") as f:
        f.write(f"[{bar}] {100*frac:5.1f}%  {_done}/{N_TOTAL} gens  "
                f"@{_cur['lang'] or '-'}/{_cur['cond'] or '-'}  elapsed {_hms(el)}  ETA {_hms(eta)}\n")

# each run_eval batch is one model.generate call; wrap it so the bar advances by items completed
_orig_generate = model.generate
def _tracking_generate(*a, **k):
    out = _orig_generate(*a, **k)
    global _done
    try:
        _done += int(out.shape[0])
    except Exception:
        pass
    _write_bar()
    return out
model.generate = _tracking_generate
_write_bar()

frames = []
for lang in LANGS:
    t0 = time.time()
    items = items_by_lang[lang]
    _cur.update(lang=lang, cond="clean")
    df_clean = run_eval(model, tok, items, hooks=None, device=device,
                        model_name=cfg.model_name, cond="clean")
    _cur["cond"] = "alg1_paperfixed"
    h_a, mh_a = _hooks(subs_alg1)
    df_alg1 = run_eval(model, tok, items, hooks=h_a, mask_holder=mh_a, device=device,
                       model_name=cfg.model_name, cond="alg1_paperfixed")
    _cur["cond"] = "diffpca_paperfixed"
    h_d, mh_d = _hooks(subs_diff)
    df_diff = run_eval(model, tok, items, hooks=h_d, mask_holder=mh_d, device=device,
                       model_name=cfg.model_name, cond="diffpca_paperfixed")
    frames += [df_clean, df_alg1, df_diff]
    prog(f"{lang}: n={len(items)}  clean={df_clean['correct'].mean():.3f}  "
         f"alg1={df_alg1['correct'].mean():.3f}  diffpca={df_diff['correct'].mean():.3f}  "
         f"(fid alg1={_fid(df_alg1, lang):.3f} diff={_fid(df_diff, lang):.3f})  "
         f"[{time.time()-t0:.0f}s]")

# --- reads --------------------------------------------------------------------------------------
items_df = pd.concat(frames, ignore_index=True)
agg_df = pd.concat([aggregate(items_df[items_df["cond"] == c]) for c in items_df["cond"].unique()],
                   ignore_index=True)
item_path, agg_path = write_results(items_df, agg_df, TAG, phase=f"E7_fixedhth{_sfx}")

d_hth = paired_delta(items_df, "diffpca_paperfixed", "alg1_paperfixed")     # THE head-to-head
d_dc = paired_delta(items_df, "diffpca_paperfixed", "clean")
d_ac = paired_delta(items_df, "alg1_paperfixed", "clean")
paired = pd.concat([d.assign(contrast=name) for d, name in
                    [(d_hth, "diffpca-alg1"), (d_dc, "diffpca-clean"), (d_ac, "alg1-clean")]],
                   ignore_index=True)
paired_path = results_path(f"E7_fixedhth_paired{_sfx}_{TAG}.csv", TAG)
paired.to_csv(paired_path, index=False)

# low-resource pooled summary only makes sense when the batch actually contains low-resource langs
lowres_path = results_path(f"E7_fixedhth_lowres{_sfx}_{TAG}.csv", TAG)
if any(l in LOW_RESOURCE for l in LANGS):
    lowres = low_resource_summary(d_hth, items_df, cond_b="diffpca_paperfixed", cond_a="alg1_paperfixed")
    lowres.to_csv(lowres_path, index=False)
else:
    lowres = None
    prog(f"(no low-resource langs in this batch {LANGS}; skipping lowres summary)")

prog("=== DONE ===")
print("\n--- head-to-head (diffpca_paperfixed − alg1_paperfixed), per lang ---")
print(d_hth[["lang", "n", "acc_a", "acc_b", "delta", "delta_lo", "delta_hi", "low_resource"]]
      .to_string(index=False))
if lowres is not None:
    print("\n--- low-resource pooled (cluster bootstrap) ---")
    print(lowres.to_string(index=False))
print("\nwrote:", item_path, agg_path, paired_path,
      (lowres_path if lowres is not None else "(no lowres this batch)"), sep="\n  ")
