"""E6 Phase 3 — the transport ladder and its oracle gate (E6_planb_operators.md §4 P3, H4/G2).

Part A — **patching oracle** (gate G2): for each dev MGSM item in language l, capture the
per-layer prompt-position-mean activations of the SAME item's English twin (MGSM is
index-aligned), then re-run the l item with the mid-band prefill edit
`h <- h + beta * (mean_en - mean_l)` — an item-matched, layer-wise shift onto the English
twin's representation. Its dev accuracy vs clean is the *ceiling* for any deployable transport:
if the ceiling is ~0, the whole transport family is dropped (G2).

Part B — **deployable ladder**: per eval language, closed-form transports fit on parallel MATH
(no English run at test time): meanshift/adain/gaussian_ot/translator with target "en" (the
pivot reading) plus meanshift to the barycenter (the ablate-analog rung), each dev-tuned via
the same `coordinate_search` and reported on test — protocol identical to E6 P2.

Artifacts:
    results/E6_phase3_oracle_<model>.csv     dev accuracy vs beta per language (+clean)
    results/E6_phase3_items_<model>.csv      per-item test rows, ladder conditions
    results/E6_phase3_agg_<model>.csv        per (task, lang, cond) accuracy + CI
    results/E6_phase3_paired_<model>.csv     paired deltas vs clean and vs alg1_tuned (from P2 spec re-run)
    results/E6_phase3_progress_<model>.log   streaming progress

Env: E5_MODEL / E5_N_SAMPLES / E5_FULL, E6_LANGS (default en,zh,sw; transports skip en).
"""
import os, sys, pathlib, time
_root = next(p for p in [pathlib.Path.cwd(), *pathlib.Path.cwd().parents]
             if (p / "src" / "config.py").exists())
sys.path.insert(0, str(_root / "src"))

import numpy as np
import pandas as pd
import torch

from config import Config, set_seeds, get_device, results_path
from extract import load_model_and_tokenizer, load_or_extract_acts
from benchmarks import load_benchmark, split_dev_test
from candidates import build_layer_subspaces
from intervene import (AffineEdit, AffineSpec, MaskHolder, build_affine_hooks,
                       build_layer_hooks, interventions)
from operators import build_layer_edits
from tuning import coordinate_search, place_bands, trough_layer
from evaluate import run_eval, aggregate, paired_delta

set_seeds(0)
cfg = Config(model_name=os.environ.get("E5_MODEL", "Qwen/Qwen2.5-1.5B-Instruct"),
             n_samples=int(os.environ.get("E5_N_SAMPLES", "512")))
FULL = bool(os.environ.get("E5_FULL"))
device = get_device()
MODEL_TAG = cfg.model_name.split("/")[-1]
SEED = 0
LANGS = (os.environ.get("E6_LANGS") or ("" if FULL else "en,zh,sw")).split(",")
LANGS = [l for l in (LANGS if LANGS != [""] else list(cfg.langs)) if l in cfg.langs]
N_SHOT = 8
N_GEN = None if FULL else 30
N_DEV_GEN = 60 if FULL else 8
DEV_FRAC = 0.5
BETAS = (0.25, 0.5, 1.0)
SEARCH_GRIDS = None if FULL else {"lam_mid": (0.2, 0.4), "lam_high": (0.0, -0.2)}
LADDER = ("meanshift_en", "adain_en", "gaussian_ot_en", "translator_en", "meanshift_bary")

PROG = results_path(f"E6_phase3_progress_{MODEL_TAG}.log", MODEL_TAG)
def prog(msg):
    line = f"{time.strftime('%H:%M:%S')}  {msg}"
    print(line, flush=True)
    with open(PROG, "a") as f:
        f.write(line + "\n")

prog(f"=== E6 P3 start | {MODEL_TAG} | langs {LANGS} ===")
model, tok = load_model_and_tokenizer(cfg, device)
acts = load_or_extract_acts(cfg)
n_layers = int(next(iter(acts.values())).shape[1])
trough = trough_layer(MODEL_TAG, n_layers)
mid_start, mid_end, _high_end = place_bands(trough, n_layers)
BAND = list(range(mid_start, mid_end))


# --- Part A: patching oracle ----------------------------------------------------------------------

def capture_prompt_means(prompt: str) -> dict[int, torch.Tensor]:
    """One prefill forward; returns {band layer -> (d,) mean over prompt positions} (fp32 cpu)."""
    store: dict[int, torch.Tensor] = {}
    def rec(layer):
        def fn(h):
            store[layer] = h[0].float().mean(dim=-2).squeeze(0).cpu()
            return h
        return fn
    hooks = {l: rec(l) for l in BAND}
    enc = tok(prompt, return_tensors="pt").to(device)
    with interventions(model, hooks), torch.no_grad():
        model(**enc)
    return store


def oracle_hooks(mean_l, mean_en, beta):
    edits = {l: AffineEdit(b=(mean_l[l] - mean_en[l])) for l in BAND}
    spec = AffineSpec(edits=edits, lam={l: beta for l in BAND}, scope="prompt_only")
    return build_affine_hooks(spec)


def _by_id(items):
    return {it.meta.get("index", i) if isinstance(getattr(it, "meta", None), dict) else i: it
            for i, it in enumerate(items)}


oracle_rows = []
en_items = load_benchmark("mgsm", "en", "test", cfg=cfg, n=N_GEN, seed=SEED, n_shot=N_SHOT)
en_dev, _ = split_dev_test(en_items, dev_frac=DEV_FRAC, seed=SEED)
rng = np.random.default_rng(SEED)
pick = np.sort(rng.choice(len(en_dev), size=min(N_DEV_GEN, len(en_dev)), replace=False))
en_dev = [en_dev[i] for i in pick]
en_means = {}
for i, it in enumerate(en_dev):
    en_means[i] = capture_prompt_means(it.prompt)
prog(f"oracle: captured English means for {len(en_dev)} dev items (band {BAND[0]}–{BAND[-1]})")

for lang in [l for l in LANGS if l != "en"]:
    items = load_benchmark("mgsm", lang, "test", cfg=cfg, n=N_GEN, seed=SEED, n_shot=N_SHOT)
    dev, _ = split_dev_test(items, dev_frac=DEV_FRAC, seed=SEED)
    dev = [dev[i] for i in pick]                      # same seeded positions = same MGSM items
    df = run_eval(model, tok, dev, hooks=None, device=device, model_name=cfg.model_name,
                  cond="clean")
    oracle_rows.append(dict(lang=lang, beta=0.0, acc=float(df["correct"].mean()), n=len(df)))
    prog(f"oracle {lang}: clean dev {oracle_rows[-1]['acc']:.3f}")
    for beta in BETAS:
        cor = []
        for i, it in enumerate(dev):
            mean_l = capture_prompt_means(it.prompt)
            hooks = oracle_hooks(mean_l, en_means[i], beta)
            df1 = run_eval(model, tok, [it], hooks=hooks, device=device,
                           model_name=cfg.model_name, cond=f"oracle_b{beta}")
            cor.append(float(df1["correct"].iloc[0]))
        oracle_rows.append(dict(lang=lang, beta=beta, acc=float(np.mean(cor)), n=len(cor)))
        prog(f"oracle {lang}: beta={beta} dev {oracle_rows[-1]['acc']:.3f}")
oracle_df = pd.DataFrame(oracle_rows)
oracle_df.to_csv(results_path(f"E6_phase3_oracle_{MODEL_TAG}.csv", MODEL_TAG), index=False)
prog(f"oracle written\n{oracle_df.to_string(index=False)}")


# --- Part B: deployable ladder --------------------------------------------------------------------

def ladder_mapping(name: str, lang: str):
    kind, target = name.rsplit("_", 1)
    target = "barycenter" if target == "bary" else target
    kw = dict(source=lang, target=target)
    if kind == "gaussian_ot":
        kw["rank"] = 128                          # factored storage; hooks stay light on MPS
    return build_layer_edits(acts, range(n_layers), name=kind, **kw)


subspaces_alg1 = build_layer_subspaces(acts, range(n_layers), name="alg1", rank=cfg.rank)

item_frames = []
for lang in [l for l in LANGS if l != "en"]:
    items = load_benchmark("mgsm", lang, "test", cfg=cfg, n=N_GEN, seed=SEED, n_shot=N_SHOT)
    dev, test = split_dev_test(items, dev_frac=DEV_FRAC, seed=SEED)
    dev_tune = [dev[i] for i in pick] if len(dev) > N_DEV_GEN else dev

    df_clean = run_eval(model, tok, test, hooks=None, device=device,
                        model_name=cfg.model_name, cond="clean")
    item_frames.append(df_clean)
    prog(f"mgsm/{lang}: clean test {df_clean['correct'].mean():.3f}")

    # alg1 reference under the identical dev/test protocol (paired anchor for the ladder)
    spec, _ = coordinate_search(model, tok, dev_tune, subspaces_alg1, n_layers,
                                model_tag=MODEL_TAG, grids=SEARCH_GRIDS, scope="prompt_only",
                                device=device, model_name=cfg.model_name)
    mh = MaskHolder(scope=spec.scope)
    df = run_eval(model, tok, test, hooks=build_layer_hooks(spec, mask_holder=mh),
                  mask_holder=mh, device=device, model_name=cfg.model_name, cond="alg1_tuned")
    item_frames.append(df)
    prog(f"mgsm/{lang}: alg1_tuned {df['correct'].mean():.3f}")

    for name in LADDER:
        t0 = time.time()
        mapping = ladder_mapping(name, lang)
        spec, _ = coordinate_search(model, tok, dev_tune, mapping, n_layers,
                                    model_tag=MODEL_TAG, grids=SEARCH_GRIDS,
                                    scope="prompt_only", device=device,
                                    model_name=cfg.model_name)
        mh = MaskHolder(scope=spec.scope)
        df = run_eval(model, tok, test, hooks=build_affine_hooks(spec, mask_holder=mh),
                      mask_holder=mh, device=device, model_name=cfg.model_name, cond=name)
        item_frames.append(df)
        prog(f"mgsm/{lang}: {name} {df['correct'].mean():.3f} ({time.time()-t0:.0f}s)")

items_df = pd.concat(item_frames, ignore_index=True)
agg = pd.concat([aggregate(g).assign(cond=c) for c, g in items_df.groupby("cond")],
                ignore_index=True)
pairs = []
for cond in ("alg1_tuned",) + LADDER:
    d = paired_delta(items_df, cond, "clean")
    d.insert(0, "contrast", f"{cond} - clean")
    pairs.append(d)
for cond in LADDER:
    d = paired_delta(items_df, cond, "alg1_tuned")
    d.insert(0, "contrast", f"{cond} - alg1_tuned")
    pairs.append(d)
paired = pd.concat(pairs, ignore_index=True)

items_df.to_csv(results_path(f"E6_phase3_items_{MODEL_TAG}.csv", MODEL_TAG), index=False)
agg.to_csv(results_path(f"E6_phase3_agg_{MODEL_TAG}.csv", MODEL_TAG), index=False)
paired.to_csv(results_path(f"E6_phase3_paired_{MODEL_TAG}.csv", MODEL_TAG), index=False)
prog(f"=== E6 P3 done | rows {len(items_df)} ===")
print(agg.to_string(index=False))
print(paired.to_string(index=False))
