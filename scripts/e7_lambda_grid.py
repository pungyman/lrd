#!/usr/bin/env python
"""E7 λ-grid sweep: reproduce Zhao's per-language grid search on the fidelity-collapse languages.

Why this exists (2026-08-13). `scripts/e7_fixed_headtohead.py` pins ONE λ cell — the most
aggressive corner of Zhao's grid, (λ_mid, λ_high) = (+0.3, −0.3) — and reports it. Zhao's Table 1
does not report a fixed cell: `mlrs/src/grid_search_analyzer.py` sweeps a 4x4 grid and keeps, **per
language**, the cell maximizing

    2 * (acc − acc_baseline) + (fidelity − fidelity_baseline)          [baseline = the (0,0) cell]

with the (0,0) cell excluded from the argmax. Fidelity is *in* their selection objective, so any
language where the aggressive corner collapses output language simply gets assigned a gentler λ.
That is the leading candidate explanation for our 27% AVG response fidelity vs their 91.20%.

This script runs that grid so the comparison is apples-to-apples. It does NOT endorse selection on
test — it *measures* what Zhao's rule would have picked, so the paper can report both our
dev-frozen λ and their selection-on-test λ side by side (see docs note in E7_results.md).

Design:
  - langs   de, te, sw by default: the fidelity-collapse cases (de 0.040 / te 0.000 / sw 0.016 at
            the fixed cell) spanning high / mid / low resource.
  - bands   IDENTICAL to `tuning.paper_fixed_schedule` (36L -> ablate 13..25, re-inject 26..35);
            only the two λ values vary, so this is a pure dose sweep over the shipped schedule.
  - arms    alg1 + diffpca (rank 10), from the SAME cached bases the fixed run used — the big
            n=7500 activation cache is never touched.
  - cells   (0,0) is the clean baseline: run once per lang, shared by both arms.
  - resume  one CSV shard per (lang, arm, cell) under results/E7/<tag>/lambda_grid/; an existing
            shard is skipped, so the ~20 h MPS run survives interruption. `LG_REDUCE_ONLY=1`
            re-reduces whatever shards exist without loading the model.
  - check   the (0.3,−0.3) cell is run first (after clean) and joined by item id against the
            existing E5_E7_fixedhth_* CSVs: agreement < 100% means something drifted.

Knobs (all optional):
  LG_LANGS=de,te,sw     LG_N=50            LG_ARMS=alg1,diffpca
  LG_MID=0,0.1,0.2,0.3  LG_HIGH=0,-0.1,-0.2,-0.3
  LG_NSHOT=8            # 8 keeps parity with the fixed run; Zhao's own MGSM prompt is ZERO-shot
  LG_DRYRUN=1           # print the plan + generation count and exit (no model load)
  LG_REDUCE_ONLY=1      # skip all generation, just reduce existing shards
  E5_MODEL / E5_N_SAMPLES / HTH_RANK / HTH_DTYPE / E5_EVAL_BATCH / E5_EVAL_MAX_BATCH_TOKENS
"""
from __future__ import annotations
import os, sys, time, pathlib, itertools

_root = next(p for p in [pathlib.Path.cwd(), *pathlib.Path.cwd().parents] if (p / "src" / "config.py").exists())
sys.path.insert(0, str(_root / "src"))

import torch
import pandas as pd

from config import Config, set_seeds, get_device, results_path
from extract import load_model_and_tokenizer
from benchmarks import load_benchmark
from intervene import InterventionSpec, MaskHolder, build_layer_hooks
from evaluate import run_eval, aggregate
from tuning import make_schedule, paper_fixed_schedule

set_seeds(0)

_DT = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[os.environ.get("HTH_DTYPE", "bf16")]
cfg = Config(model_name=os.environ.get("E5_MODEL", "Qwen/Qwen2.5-3B-Instruct"),
             n_samples=int(os.environ.get("E5_N_SAMPLES", "7500")), dtype=_DT)
RANK = int(os.environ.get("HTH_RANK", str(cfg.rank)))
TAG = cfg.model_name.split("/")[-1]

LANGS = os.environ.get("LG_LANGS", "de,te,sw").split(",")
ARMS = os.environ.get("LG_ARMS", "alg1,diffpca").split(",")
N_ITEMS = int(os.environ.get("LG_N", "50"))
N_SHOT = int(os.environ.get("LG_NSHOT", "8"))
MID_GRID = [float(x) for x in os.environ.get("LG_MID", "0,0.1,0.2,0.3").split(",")]
HIGH_GRID = [float(x) for x in os.environ.get("LG_HIGH", "0,-0.1,-0.2,-0.3").split(",")]
DRYRUN = os.environ.get("LG_DRYRUN") not in (None, "", "0")
REDUCE_ONLY = os.environ.get("LG_REDUCE_ONLY") not in (None, "", "0")

# routed dir, not a routed file: `.with_suffix("")` would eat ".5-3B-Instruct" off the tag
SHARD_DIR = pathlib.Path(os.environ.get(
    "LG_SHARD_DIR", results_path(f"E7_lambdagrid_items_{TAG}.csv", TAG).parent / "lambda_grid"))
SHARD_DIR.mkdir(parents=True, exist_ok=True)
PROG = results_path(f"E7_lambdagrid_progress_{TAG}.log", TAG)
PROGBAR = results_path(f"E7_lambdagrid_bar_{TAG}.txt", TAG)


def prog(msg):
    line = f"{time.strftime('%H:%M:%S')}  {msg}"
    with open(PROG, "a") as f:
        f.write(line + "\n")
    print(line, flush=True)


def cell_tag(mid: float, high: float) -> str:
    return f"m{mid:g}_h{high:g}"


def cond_label(arm: str, mid: float, high: float) -> str:
    """Condition string stamped on every row. (0,0) is the shared clean baseline."""
    return "clean" if (mid == 0.0 and high == 0.0) else f"{arm}_{cell_tag(mid, high)}"


def shard_path(lang: str, arm: str, mid: float, high: float) -> pathlib.Path:
    stem = "clean" if (mid == 0.0 and high == 0.0) else f"{arm}_{cell_tag(mid, high)}"
    return SHARD_DIR / f"{lang}__{stem}.csv"


# --- the work plan -------------------------------------------------------------------------------
# Cell-major so a partial run yields COMPLETE cells across every language (the selection rule needs
# whole cells, not whole languages). (0,0) first, then the fixed-λ corner as the consistency check,
# then the rest by ascending dose.
PAPER_CELL = (0.3, -0.3)
_cells = [c for c in itertools.product(MID_GRID, HIGH_GRID)]
_rest = sorted((c for c in _cells if c != (0.0, 0.0) and c != PAPER_CELL),
               key=lambda c: (c[0] + abs(c[1]), c[0]))
CELLS = [(0.0, 0.0)] + ([PAPER_CELL] if PAPER_CELL in _cells else []) + _rest

JOBS: list[tuple[str, str, float, float]] = []          # (lang, arm, mid, high)
for mid, high in CELLS:
    for arm in (["alg1"] if (mid == 0.0 and high == 0.0) else ARMS):   # clean is arm-independent
        for lang in LANGS:
            JOBS.append((lang, arm, mid, high))

TODO = [j for j in JOBS if not shard_path(*j).exists()]

prog(f"=== E7 λ-grid | {TAG} | rank {RANK} | langs {LANGS} | arms {ARMS} | n/lang {N_ITEMS} "
     f"| {N_SHOT}-shot ===")
prog(f"grid: mid {MID_GRID} x high {HIGH_GRID} = {len(CELLS)} cells "
     f"({len(JOBS)} shards; {len(JOBS) - len(TODO)} already on disk, {len(TODO)} to run)")
prog(f"shards -> {SHARD_DIR}")

N_TOTAL = len(TODO) * N_ITEMS
if not REDUCE_ONLY:
    prog(f"{N_TOTAL} generations remaining "
         f"(~{N_TOTAL * 16.5 / 3600:.1f} h at the fixed run's ~16.5 s/gen MPS average)")
if DRYRUN:
    for j in TODO[:12]:
        print("   todo:", j)
    if len(TODO) > 12:
        print(f"   ... +{len(TODO) - 12} more")
    sys.exit(0)


# --- subspaces: reuse the fixed run's cached bases; never rebuild from the big cache -------------
subs_file = results_path(f"E7_fixedhth_subs_{TAG}_r{RANK}_n{cfg.n_samples}.pt", TAG)
SUBS: dict[str, dict[int, torch.Tensor]] = {}
N_LAYERS = None
if not REDUCE_ONLY:
    if not subs_file.exists():
        sys.exit(f"\nMISSING cached bases: {subs_file}\nBuild them once with "
                 f"scripts/e7_fixed_headtohead.py (it needs the n={cfg.n_samples} activation "
                 f"cache); this script deliberately never touches the big cache.\n")
    blob = torch.load(subs_file)
    N_LAYERS = int(blob["n_layers"])
    SUBS = {"alg1": blob["alg1"], "diffpca": blob["diffpca"]}
    missing = [a for a in ARMS if a not in SUBS]
    if missing:
        sys.exit(f"cached bases have no arm(s) {missing} (have {sorted(SUBS)})")
    prog(f"loaded cached subspaces {subs_file.name} (n_layers={N_LAYERS}) — big cache NOT touched")

    # Band boundaries come from paper_fixed_schedule so the grid sweeps λ over EXACTLY the shipped
    # schedule's layers; only the two strengths vary.
    _paper = paper_fixed_schedule(N_LAYERS)
    MID_START = min(l for l, v in _paper.items() if v > 0)
    MID_END = max(l for l, v in _paper.items() if v > 0) + 1
    HIGH_END = max(l for l, v in _paper.items() if v < 0) + 1
    prog(f"bands (fixed): ablate {MID_START}..{MID_END - 1} | re-inject {MID_END}..{HIGH_END - 1}")


def build_hooks(arm: str, mid: float, high: float):
    lam = make_schedule(MID_START, MID_END, mid, HIGH_END, high, N_LAYERS)
    mh = MaskHolder(scope="prompt_only")
    spec = InterventionSpec(subspaces=SUBS[arm], lam=lam, scope="prompt_only")
    return build_layer_hooks(spec, mask_holder=mh), mh


# --- generation ----------------------------------------------------------------------------------
if not REDUCE_ONLY and TODO:
    prog("loading model ...")
    device = get_device()
    model, tok = load_model_and_tokenizer(cfg, device)
    items_by_lang = {l: load_benchmark("mgsm", l, "test", cfg=cfg, n=N_ITEMS, seed=0, n_shot=N_SHOT)
                     for l in LANGS}
    prog(f"model + items ready ({ {l: len(v) for l, v in items_by_lang.items()} })")

    _done, _t0 = 0, time.time()
    _cur = {"job": ""}

    def _hms(s):
        if s != s:
            return "--"
        s = int(s)
        return f"{s//3600}h{(s % 3600)//60:02d}m" if s >= 3600 else f"{s//60}m{s % 60:02d}s"

    def _write_bar():
        frac = _done / N_TOTAL if N_TOTAL else 0.0
        el = time.time() - _t0
        eta = (el / frac - el) if frac > 0.02 else float("nan")
        bar = "█" * int(round(28 * frac)) + "░" * (28 - int(round(28 * frac)))
        with open(PROGBAR, "w") as f:
            f.write(f"[{bar}] {100*frac:5.1f}%  {_done}/{N_TOTAL} gens  @{_cur['job']}  "
                    f"elapsed {_hms(el)}  ETA {_hms(eta)}\n")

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

    for lang, arm, mid, high in TODO:
        out_path = shard_path(lang, arm, mid, high)
        if out_path.exists():                      # a sibling process may have filled it
            continue
        label = cond_label(arm, mid, high)
        _cur["job"] = f"{lang}/{label}"
        t0 = time.time()
        if mid == 0.0 and high == 0.0:
            hooks, mh = None, None
        else:
            hooks, mh = build_hooks(arm, mid, high)
        df = run_eval(model, tok, items_by_lang[lang], hooks=hooks, mask_holder=mh,
                      device=device, model_name=cfg.model_name, cond=label)
        df["arm"] = "clean" if hooks is None else arm
        df["lam_mid"], df["lam_high"] = mid, high
        df.to_csv(out_path, index=False)           # written last => a shard on disk is complete
        det = df[~df["output_lang"].astype(str).isin(["", "?"])]
        fid = float((det["output_lang"] == lang).mean()) if len(det) else float("nan")
        prog(f"{lang:3s} {label:22s} acc={df['correct'].mean():.3f} fid={fid:.3f} "
             f"[{time.time()-t0:.0f}s]")

prog("generation phase done; reducing shards ...")


# --- reduce ---------------------------------------------------------------------------------------
shards = sorted(SHARD_DIR.glob("*.csv"))
if not shards:
    sys.exit("no shards on disk — nothing to reduce")
items_df = pd.concat([pd.read_csv(p) for p in shards], ignore_index=True)
items_path = results_path(f"E7_lambdagrid_items_{TAG}.csv", TAG)
items_df.to_csv(items_path, index=False)

agg = pd.concat([aggregate(g) for _, g in items_df.groupby("cond")], ignore_index=True)
key = items_df.groupby("cond")[["arm", "lam_mid", "lam_high"]].first()
agg = agg.join(key, on="cond")
agg_path = results_path(f"E7_lambdagrid_agg_{TAG}.csv", TAG)
agg.to_csv(agg_path, index=False)

# Zhao's selection rule, verbatim: per language, argmax of 2*Δacc + Δfidelity over the non-(0,0)
# cells, with the (0,0) cell as the baseline. Reported per arm.
base = (agg[agg["cond"] == "clean"].set_index("lang")[["acc", "response_fidelity"]]
        .rename(columns={"acc": "base_acc", "response_fidelity": "base_fid"}))
cand = agg[agg["cond"] != "clean"].join(base, on="lang")
cand["d_acc"] = cand["acc"] - cand["base_acc"]
cand["d_fid"] = cand["response_fidelity"] - cand["base_fid"]
cand["zhao_obj"] = 2 * cand["d_acc"] + cand["d_fid"]

sel = (cand.sort_values("zhao_obj", ascending=False)
           .groupby(["arm", "lang"], as_index=False).first()
           [["arm", "lang", "lam_mid", "lam_high", "acc", "response_fidelity",
             "base_acc", "base_fid", "d_acc", "d_fid", "zhao_obj", "n"]])
sel_path = results_path(f"E7_lambdagrid_selected_{TAG}.csv", TAG)
sel.to_csv(sel_path, index=False)

fixed = cand[(cand["lam_mid"] == PAPER_CELL[0]) & (cand["lam_high"] == PAPER_CELL[1])]

print("\n--- Zhao-rule selection (per language, 2*Δacc + Δfidelity, (0,0) excluded) ---")
print(sel.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
if len(fixed):
    print("\n--- the fixed cell we currently report (+0.3 / −0.3), same languages ---")
    print(fixed[["arm", "lang", "acc", "response_fidelity", "d_acc", "d_fid"]]
          .sort_values(["arm", "lang"]).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
for arm in sorted(sel["arm"].unique()):
    s, f = sel[sel["arm"] == arm], fixed[fixed["arm"] == arm]
    print(f"\nAVG over {LANGS}  [{arm}]  selected: acc {s['acc'].mean():.3f} "
          f"fid {s['response_fidelity'].mean():.3f}   |   fixed(+0.3,−0.3): "
          f"acc {f['acc'].mean():.3f} fid {f['response_fidelity'].mean():.3f}"
          if len(f) else
          f"\nAVG over {LANGS}  [{arm}]  selected: acc {s['acc'].mean():.3f} "
          f"fid {s['response_fidelity'].mean():.3f}")

# Consistency check: the (0.3,−0.3) cell must reproduce the fixed head-to-head run item-for-item.
prior = sorted(pathlib.Path(results_path(f"E5_E7_fixedhth_{TAG}.csv", TAG).parent)
               .glob(f"E5_E7_fixedhth_b*_{TAG}.csv"))
if prior:
    old = pd.concat([pd.read_csv(p) for p in prior], ignore_index=True)
    old = old[old["cond"].isin(["alg1_paperfixed", "diffpca_paperfixed"])].copy()
    old["arm"] = old["cond"].str.replace("_paperfixed", "", regex=False)
    new = items_df[(items_df["lam_mid"] == PAPER_CELL[0]) &
                   (items_df["lam_high"] == PAPER_CELL[1])].copy()
    for d in (new, old):                       # ids are strings ("mgsm-de-7"); keep the merge typed
        d["id"] = d["id"].astype(str)
    j = new.merge(old, on=["lang", "id", "arm"], suffixes=("_new", "_old"))
    if len(j):
        same = float((j["correct_new"] == j["correct_old"]).mean())
        print(f"\nconsistency vs E5_E7_fixedhth (+0.3/−0.3 cell): {len(j)} matched items, "
              f"{100*same:.1f}% identical `correct` "
              f"{'OK' if same == 1.0 else '<-- DRIFT, investigate before trusting the sweep'}")
    elif len(new):
        print("\nconsistency vs E5_E7_fixedhth: prior CSVs found but ZERO items joined "
              "(id/lang/arm keys disagree) — the check did not run.")

print("\nwrote:", items_path, agg_path, sel_path, sep="\n  ")
