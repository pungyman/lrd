"""E6 Phase 2 — behavioral head-to-head of the Plan-B operators (E6_planb_operators.md §4 P2).

The nb08 (E5 P3) protocol verbatim, with the condition set swapped: per benchmark × eval
language, tune each geometry/operator SEPARATELY on the same seeded dev subsample via
`tuning.coordinate_search` (the affine specs ride the same search — tuning.py E6 note), freeze,
and report on test under one shared `prompt_only` scope:

    clean          no intervention
    alg1_tuned     hard projection of Algorithm-1 M_s (the incumbent, rank L-1)
    leace_tuned    whitened oblique erasure of the language-mean span (B1)
    wiener_tuned   random-effects posterior shrinkage (B3)
    shrink_tuned   energy-matched uniform shrink (the nonspecific control, H3)

Data-role discipline (E5 §2): every estimator is fit on parallel MATH only; λ tuned on dev
only; every reported number from test only. Artifacts mirror E5 P3, stamped E6:

    results/E6_phase2_items_<model>.csv      per-item rows, all conditions
    results/E6_phase2_agg_<model>.csv        per (task, lang, cond) accuracy + bootstrap CI
    results/E6_phase2_paired_<model>.csv     paired deltas: each operator − alg1, and − clean
    results/E6_phase2_searchlog_<model>.csv  the dev λ-sweep logs per condition
    results/E6_phase2_progress_<model>.log   streaming progress sidecar

Env (same knobs as the E5 notebooks, so scripts/e5_scaleout.py can chain it):
    E5_MODEL / E5_N_SAMPLES / E5_FULL, plus E6_LANGS (comma list) to override the eval subset.
"""
import os, sys, pathlib, time
_root = next(p for p in [pathlib.Path.cwd(), *pathlib.Path.cwd().parents]
             if (p / "src" / "config.py").exists())
sys.path.insert(0, str(_root / "src"))

import numpy as np
import pandas as pd

from config import Config, set_seeds, get_device, RESULTS_DIR
from extract import load_model_and_tokenizer, load_or_extract_acts, print_massive_activation_report
from candidates import build_layer_subspaces
from benchmarks import TASKS, eval_languages, load_benchmark, split_dev_test
from intervene import AffineSpec, MaskHolder, build_affine_hooks, build_layer_hooks
from operators import build_layer_edits
from tuning import coordinate_search
from evaluate import run_eval, aggregate, paired_delta

set_seeds(0)
cfg = Config(model_name=os.environ.get("E5_MODEL", "Qwen/Qwen2.5-1.5B-Instruct"),
             n_samples=int(os.environ.get("E5_N_SAMPLES", "512")))
FULL = bool(os.environ.get("E5_FULL"))
device = get_device()
MODEL_TAG = cfg.model_name.split("/")[-1]
SEED = 0

LANG_SUBSET = (set(os.environ["E6_LANGS"].split(",")) if os.environ.get("E6_LANGS")
               else (set(cfg.langs) if FULL else {"en", "sw"}))
N_SHOT, DEV_FRAC = 8, 0.5
N_GEN = None if FULL else 30
N_LIK = 2000 if FULL else 150
N_DEV_GEN = 60 if FULL else 8
N_DEV_LIK = 200 if FULL else 30
SEARCH_GRIDS = None if FULL else {"lam_mid": (0.2, 0.4), "lam_high": (0.0, -0.2)}

PROG = RESULTS_DIR / f"E6_phase2_progress_{MODEL_TAG}.log"
def prog(msg):
    line = f"{time.strftime('%H:%M:%S')}  {msg}"
    print(line, flush=True)
    with open(PROG, "a") as f:
        f.write(line + "\n")

prog(f"=== E6 P2 start | {MODEL_TAG} | full={FULL} | langs {sorted(LANG_SUBSET)} ===")

# ---- construction corpus: fit every estimator on the TRAIN problem half only ---------------------
model, tok = load_model_and_tokenizer(cfg, device)
acts = load_or_extract_acts(cfg)
n_layers = int(next(iter(acts.values())).shape[1])
_ = print_massive_activation_report(acts)

# Estimators fit on the full parallel-MATH corpus, exactly like nb08's M_s (the benchmark
# dev/test items are disjoint from MATH, so the E5 data-role discipline is unchanged).
t0 = time.time()
geoms: dict[str, dict[int, object]] = {
    "alg1": build_layer_subspaces(acts, range(n_layers), name="alg1", rank=cfg.rank),
    "leace": build_layer_edits(acts, range(n_layers), name="leace"),
    "wiener": build_layer_edits(acts, range(n_layers), name="wiener"),
    "shrink": build_layer_edits(acts, range(n_layers), name="shrink"),
}
prog(f"estimators built for {n_layers} layers in {time.time()-t0:.0f}s (n={cfg.n_samples})")


def _hooks_for(spec, mh):
    build = build_affine_hooks if isinstance(spec, AffineSpec) else build_layer_hooks
    return build(spec, mask_holder=mh)


def _dev_subsample(dev, task, seed=SEED):
    cap = N_DEV_GEN if task == "mgsm" else N_DEV_LIK
    if cap and len(dev) > cap:
        rng = np.random.default_rng(seed)
        pick = np.sort(rng.choice(len(dev), size=cap, replace=False))
        return [dev[i] for i in pick]
    return dev


def _tuned_run(mapping, dev_tune, test, cond):
    spec, log = coordinate_search(model, tok, dev_tune, mapping, n_layers,
                                  model_tag=MODEL_TAG, grids=SEARCH_GRIDS,
                                  scope="prompt_only", device=device,
                                  model_name=cfg.model_name)
    mh = MaskHolder(scope=spec.scope)
    df = run_eval(model, tok, test, hooks=_hooks_for(spec, mh), mask_holder=mh,
                  device=device, model_name=cfg.model_name, cond=cond)
    return spec, log, df


item_frames, log_frames = [], []
for task in TASKS:
    for lang in eval_languages(task, cfg):
        if lang not in LANG_SUBSET:
            continue
        prog(f"{task}/{lang}: loading + split")
        n = N_GEN if task == "mgsm" else N_LIK
        n_shot = N_SHOT if task == "mgsm" else 0
        items = load_benchmark(task, lang, "test", cfg=cfg, n=n, seed=SEED, n_shot=n_shot)
        dev, test = split_dev_test(items, dev_frac=DEV_FRAC, seed=SEED)
        dev_tune = _dev_subsample(dev, task)

        df_clean = run_eval(model, tok, test, hooks=None, device=device,
                            model_name=cfg.model_name, cond="clean")
        item_frames.append(df_clean)
        prog(f"{task}/{lang}: clean {df_clean['correct'].mean():.3f}")
        for name, mapping in geoms.items():
            cond = f"{name}_tuned"
            _, log, df = _tuned_run(mapping, dev_tune, test, cond)
            log.insert(0, "task", task); log.insert(1, "lang", lang); log.insert(2, "cond", cond)
            log_frames.append(log)
            item_frames.append(df)
            prog(f"{task}/{lang}: {cond} {df['correct'].mean():.3f}")

items_df = pd.concat(item_frames, ignore_index=True)
search_log = pd.concat(log_frames, ignore_index=True)
agg = pd.concat([aggregate(g).assign(cond=c) for c, g in items_df.groupby("cond")],
                ignore_index=True)

pairs = []
for name in ("leace", "wiener", "shrink"):
    d = paired_delta(items_df, f"{name}_tuned", "alg1_tuned")
    d.insert(0, "contrast", f"{name}_tuned - alg1_tuned")
    pairs.append(d)
for cond in ("alg1_tuned", "leace_tuned", "wiener_tuned", "shrink_tuned"):
    d = paired_delta(items_df, cond, "clean")
    d.insert(0, "contrast", f"{cond} - clean")
    pairs.append(d)
paired = pd.concat(pairs, ignore_index=True)

items_df.to_csv(RESULTS_DIR / f"E6_phase2_items_{MODEL_TAG}.csv", index=False)
agg.to_csv(RESULTS_DIR / f"E6_phase2_agg_{MODEL_TAG}.csv", index=False)
paired.to_csv(RESULTS_DIR / f"E6_phase2_paired_{MODEL_TAG}.csv", index=False)
search_log.to_csv(RESULTS_DIR / f"E6_phase2_searchlog_{MODEL_TAG}.csv", index=False)
prog(f"=== E6 P2 done | rows {len(items_df)} | conds {sorted(items_df['cond'].unique())} ===")
print(agg.to_string(index=False))
print(paired.to_string(index=False))
