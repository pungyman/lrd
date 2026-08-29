#!/usr/bin/env python
"""E9-λ: the (lambda_mid x lambda_high) grid on the orthogonal-projection arms. GPU, generation only.

WHY THIS EXISTS (2026-08-29). E9's trade-off grid varied lambda as a *dose* ladder — one alpha
rescaling BOTH bands (`dose.scale_schedule`), so the ablate:re-inject ratio was pinned at -1:1 in
all 407 cells. Zhao's own selection rule sweeps the two bands INDEPENDENTLY, and every asymmetric
schedule (ablate hard at mid, re-inject gently at high, or either band alone) is unreachable from a
uniform rescale. This script sweeps the two lambdas on a raw grid, so the off-diagonal cells exist.

Dose calibration is deliberately NOT used here. Dose earns its keep across operators, whose unit-
lambda edit energies differ 10-40x (E6), and across languages. Within ONE operator it is just
lambda, and it costs the asymmetry — which is the whole point of this run. The leace/wiener arms
keep their dose-calibrated E9 dots; only the projection arms are re-swept.

RELATION TO scripts/e7_lambda_grid.py. That script does the same sweep on the HF path at ~16.5
s/gen and reads `E7_fixedhth_subs_*.pt`. This one reuses E9's frozen `e9_specs/` edit-sets and the
vLLM seam (~10x faster, Corrections #1), so the cells are directly comparable to the E9 dots.

THE CROSS-CHECK CELL. (+0.3, -0.3) at rank 10 IS `e9_{basis}_proj_r10_d100` — same edits, same
bands, same lambda. It is run first after clean, and the reducer prints both numbers side by side.
A disagreement beyond decode noise means one of the two runs is wrong. NOTE this only holds when
LG2_MAX_NEW matches the E9 grid's cap (512); at the 1024 default the comparison is advisory, since
the E9 dots are truncation-confounded on te/bn.

BANDS. Read off `lam_zhao` in the frozen spec blob, so they are byte-identical to what E9 used and
to `tuning.paper_fixed_schedule` — ablate 10..19, re-inject 20..27 on a 28-layer model. Never
swept here (docs/workshop/design_rationale.md).

RESUME. One CSV shard per (lang, cond), written last, existing shards skipped. A walltime kill is
resumed by resubmitting the same phase.

KNOBS
  E5_MODEL=Qwen/Qwen2.5-7B-Instruct   model
  E5_N_SAMPLES=7500                   which calibration/spec set to read
  E5_ENGINE=vllm                      decode engine (default vllm here, unlike e9_tradeoff_grid)
  LG2_BASES=alg1,diffpca              comma list of subspace estimators
  LG2_RANK=10                         subspace rank (must have a frozen e9_specs blob)
  LG2_MID=0,0.1,0.2,0.3,0.4           ablate-band lambdas
  LG2_HIGH=0,-0.1,-0.2,-0.3,-0.4      re-inject-band lambdas
  LG2_LANGS=                          comma list; default = all 11 in the spec/calib table
  LG2_N=                              items per language; default = all 250 (never cut items)
  LG2_NSHOT=8                         few-shot exemplars (8 matches E9 and the A1 arms)
  LG2_MAX_NEW=1024                    generation cap. 512 truncates clean te 0.788 / bn 0.368.
  LG2_DRYRUN=1                        print the job plan and exit
  LG2_REDUCE_ONLY=1                   skip generation, reduce existing shards
  LG2_SHARD_DIR=e9_lamgrid            shard subdirectory under results/E9/<tag>/
"""
from __future__ import annotations

import itertools
import os
import pathlib
import sys
import time

_root = next(p for p in [pathlib.Path.cwd(), *pathlib.Path.cwd().parents]
             if (p / "src" / "config.py").exists())
sys.path.insert(0, str(_root / "src"))

import pandas as pd
import torch

from benchmarks import load_benchmark
from config import Config, get_device, results_path, set_seeds
from evaluate import aggregate, run_eval
from intervene import AffineSpec, MaskHolder, build_affine_hooks
from tuning import make_schedule

set_seeds(0)

cfg = Config(model_name=os.environ.get("E5_MODEL", "Qwen/Qwen2.5-7B-Instruct"),
             n_samples=int(os.environ.get("E5_N_SAMPLES", "7500")))
TAG = cfg.model_name.split("/")[-1]
# vLLM by default: unlike e9_tradeoff_grid (written when the HF path was still the reference), the
# engine gate has since passed on this model (campaign_status 2026-08-24) and 137k generations is
# not an HF-path workload.
ENGINE = os.environ.get("E5_ENGINE", "vllm").lower()

BASES = [b.strip() for b in os.environ.get("LG2_BASES", "alg1,diffpca").split(",") if b.strip()]
RANK = int(os.environ.get("LG2_RANK", "10"))
OPERATOR = "proj"
MID_GRID = [float(x) for x in os.environ.get("LG2_MID", "0,0.1,0.2,0.3,0.4").split(",")]
HIGH_GRID = [float(x) for x in os.environ.get("LG2_HIGH", "0,-0.1,-0.2,-0.3,-0.4").split(",")]
N_ITEMS = int(os.environ["LG2_N"]) if os.environ.get("LG2_N") else None      # None -> all 250
N_SHOT = int(os.environ.get("LG2_NSHOT", "8"))
MAX_NEW = int(os.environ.get("LG2_MAX_NEW", "1024"))
DRYRUN = os.environ.get("LG2_DRYRUN", "") not in ("", "0")
REDUCE_ONLY = os.environ.get("LG2_REDUCE_ONLY", "") not in ("", "0")

CLEAN = "clean"
PAPER_CELL = (0.3, -0.3)

CALIB_CSV = results_path(f"E9_calib_{TAG}.csv", TAG)
SPEC_DIR = CALIB_CSV.parent / "e9_specs"
SHARD_NAME = os.environ.get("LG2_SHARD_DIR", "e9_lamgrid")
SHARD_DIR = CALIB_CSV.parent / SHARD_NAME
_SFX = "" if SHARD_NAME == "e9_lamgrid" else f"_{SHARD_NAME}"
PROG = results_path(f"E9_lamgrid_progress_{TAG}.log", TAG)
PROGBAR = results_path(f"E9_lamgrid_bar_{TAG}.txt", TAG)


def prog(msg: str) -> None:
    line = f"{time.strftime('%H:%M:%S')}  {msg}"
    PROG.parent.mkdir(parents=True, exist_ok=True)
    with open(PROG, "a") as f:
        f.write(line + "\n")
    print(line, flush=True)


def cell_tag(mid: float, high: float) -> str:
    return f"m{mid:g}_h{high:g}"


def cond_label(basis: str, mid: float, high: float) -> str:
    """(0,0) is the shared clean baseline — it is basis-independent, so it is run ONCE."""
    if mid == 0.0 and high == 0.0:
        return CLEAN
    return f"lg_{basis}_{OPERATOR}_r{RANK}_{cell_tag(mid, high)}"


def shard_path(lang: str, cond: str) -> pathlib.Path:
    return SHARD_DIR / f"{lang}__{cond}.csv"


# --- the frozen edit-sets -------------------------------------------------------------------------
# Written by scripts/e9_dose_calibrate.py, one blob per (basis, operator, rank). This script never
# touches the 33 GB activation cache: the geometry is already decided.
_SPECS: dict[str, dict] = {}


def spec_blob(basis: str) -> dict:
    if basis not in _SPECS:
        path = SPEC_DIR / f"{basis}_{OPERATOR}_r{RANK}.pt"
        if not path.exists():
            sys.exit(f"\nMISSING frozen edit-set {path}\nRun scripts/e9_dose_calibrate.py first — "
                     f"it writes one blob per (basis, operator, rank) cell.\n"
                     f"present: {sorted(p.name for p in SPEC_DIR.glob('*.pt'))}\n")
        _SPECS[basis] = torch.load(path, weights_only=False)
    return _SPECS[basis]


def bands_from(blob: dict) -> tuple[int, int, int, int]:
    """`(mid_start, mid_end, high_end, n_layers)` read off the blob's Zhao schedule.

    Deriving the bands from the SAME object the E9 grid used is what makes the (0.3, -0.3) cell a
    real cross-check rather than an approximate one.
    """
    lam_zhao = {int(k): float(v) for k, v in blob["lam_zhao"].items()}
    mid = [l for l, v in lam_zhao.items() if v > 0]
    high = [l for l, v in lam_zhao.items() if v < 0]
    if not mid or not high:
        sys.exit(f"spec blob's lam_zhao has no two-band structure: {lam_zhao}")
    n_layers = int(blob.get("n_layers", max(lam_zhao) + 1))
    return min(mid), max(mid) + 1, max(high) + 1, n_layers


def build_spec(basis: str, mid: float, high: float) -> AffineSpec:
    """The basis's frozen edits at this cell's raw (lambda_mid, lambda_high). No dose solve.

    Language-independent by construction — that is the difference from the E9 grid, where alpha was
    solved per language. Here every language gets the same schedule, which is what makes the two
    lambdas readable as the paper's own knobs.
    """
    blob = spec_blob(basis)
    mid_start, mid_end, high_end, n_layers = bands_from(blob)
    lam = make_schedule(mid_start, mid_end, mid, high_end, high, n_layers)
    if not lam:
        sys.exit(f"cell ({mid}, {high}) produced an empty schedule — that is the clean cell")
    return AffineSpec(edits={int(k): v for k, v in blob["edits"].items()}, lam=lam,
                      scope="prompt_only")


# --- languages ------------------------------------------------------------------------------------
if os.environ.get("LG2_LANGS"):
    LANGS = [l.strip() for l in os.environ["LG2_LANGS"].split(",") if l.strip()]
elif CALIB_CSV.exists():
    LANGS = sorted(pd.read_csv(CALIB_CSV, usecols=["lang"]).lang.unique())
else:
    sys.exit(f"\nno LG2_LANGS given and no {CALIB_CSV} to read the language set from\n")

# --- the work plan --------------------------------------------------------------------------------
# Cell-major so a partial run yields COMPLETE cells across every language: a selection rule needs
# whole cells, not whole languages. clean first, then the E9 cross-check cell, then the rest by
# ascending total strength.
_cells = list(itertools.product(MID_GRID, HIGH_GRID))
_rest = sorted((c for c in _cells if c != (0.0, 0.0) and c != PAPER_CELL),
               key=lambda c: (c[0] + abs(c[1]), c[0]))
CELLS = [(0.0, 0.0)] + ([PAPER_CELL] if PAPER_CELL in _cells else []) + _rest

JOBS: list[tuple[str, str, str, float, float]] = []      # (lang, cond, basis, mid, high)
for mid, high in CELLS:
    for basis in (BASES[:1] if (mid == 0.0 and high == 0.0) else BASES):
        for lang in LANGS:
            JOBS.append((lang, cond_label(basis, mid, high), basis, mid, high))
TODO = [j for j in JOBS if not shard_path(j[0], j[1]).exists()]

n_per_lang = N_ITEMS or 250
prog(f"=== E9-lambda grid | {TAG} | engine={ENGINE} | {OPERATOR} r{RANK} | bases {BASES} ===")
prog(f"grid: mid {MID_GRID} x high {HIGH_GRID} = {len(CELLS)} cells x {len(BASES)} bases "
     f"(clean shared) -> {len(JOBS)} shards over {len(LANGS)} langs")
prog(f"n/lang={N_ITEMS or 'all(250)'} | {N_SHOT}-shot | max_new={MAX_NEW}")
prog(f"{len(JOBS) - len(TODO)} shards already on disk, {len(TODO)} to run "
     f"(~{len(TODO) * n_per_lang:,} generations)")
prog(f"shards -> {SHARD_DIR}")
if DRYRUN:
    for j in TODO[:16]:
        print("   todo:", j)
    if len(TODO) > 16:
        print(f"   ... +{len(TODO) - 16} more")
    sys.exit(0)

# Fail fast on a missing edit-set. Without this the first intervened cell is reached only after
# every clean shard has generated -- minutes of GPU, then an exit. Also pins the bands into the log
# BEFORE any generation, so a wrong-band run is visible at the top of the file rather than inferred
# from the results afterwards.
if not REDUCE_ONLY:
    for basis in BASES:
        ms, me, he, nl = bands_from(spec_blob(basis))
        prog(f"{basis}: edits for {len(spec_blob(basis)['edits'])} layers | bands (fixed) "
             f"ablate {ms}..{me - 1} | re-inject {me}..{he - 1} | n_layers={nl}")

# --- items and engine -----------------------------------------------------------------------------
device = get_device()
model = tok = None
items_by_lang: dict[str, list] = {}
if REDUCE_ONLY or not TODO:
    prog(f"no generation needed ({'LG2_REDUCE_ONLY' if REDUCE_ONLY else 'every shard on disk'})"
         f" — skipping model/engine load")
else:
    prog("pre-loading MGSM items ...")
    items_by_lang = {l: load_benchmark("mgsm", l, "test", cfg=cfg, n=N_ITEMS, seed=0, n_shot=N_SHOT)
                     for l in LANGS}
    prog("items: " + ", ".join(f"{l}={len(v)}" for l, v in items_by_lang.items()))

    if ENGINE == "vllm":
        # Size the KV window from the ACTUAL longest prompt and never below 8192: at 4096 vLLM
        # admits over-long te prompts and returns zero tokens with finish_reason="length"
        # (CLAUDE.md Corrections #4). MAX_NEW is bigger here than E9's 512, so the window is too.
        from transformers import AutoTokenizer

        from corpus import build_chat_inputs
        tok = AutoTokenizer.from_pretrained(cfg.model_name)
        longest = 0
        for lang, items in items_by_lang.items():
            enc = tok(build_chat_inputs(tok, [it.prompt for it in items]))["input_ids"]
            longest = max(longest, max(len(x) for x in enc))
        want_len = max(8192, longest + MAX_NEW + 128)
        os.environ.setdefault("E5_VLLM_MAX_MODEL_LEN", str(want_len))
        prog(f"vLLM: longest prompt {longest} tok + {MAX_NEW} new -> "
             f"E5_VLLM_MAX_MODEL_LEN={os.environ['E5_VLLM_MAX_MODEL_LEN']} (floor 8192)")
    else:
        from extract import load_model_and_tokenizer
        prog(f"loading HF model on {device} ...")
        model, tok = load_model_and_tokenizer(cfg, device)

# --- generation -----------------------------------------------------------------------------------
if TODO and not REDUCE_ONLY:
    N_TOTAL = sum(len(items_by_lang[l]) for l, *_ in TODO)
    _done, _t0 = 0, time.time()

    def _hms(s: float) -> str:
        if s != s:
            return "--"
        s = int(s)
        return f"{s//3600}h{(s % 3600)//60:02d}m" if s >= 3600 else f"{s//60}m{s % 60:02d}s"

    def _bar(cur: str) -> None:
        frac = _done / N_TOTAL if N_TOTAL else 0.0
        el = time.time() - _t0
        eta = (el / frac - el) if frac > 0.02 else float("nan")
        filled = int(round(28 * frac))
        with open(PROGBAR, "w") as f:
            f.write(f"[{'█' * filled}{'░' * (28 - filled)}] {100*frac:5.1f}%  {_done}/{N_TOTAL} gens"
                    f"  @{cur}  elapsed {_hms(el)}  ETA {_hms(eta)}\n")

    _bar("-")
    for lang, cond, basis, mid, high in TODO:
        out = shard_path(lang, cond)
        if out.exists():                       # a sibling job may have filled it
            continue
        items = items_by_lang[lang]
        t0 = time.time()
        _bar(f"{lang}/{cond}")
        if cond == CLEAN:
            hooks, mh, spec = None, None, None
        else:
            spec = build_spec(basis, mid, high)
            mh = MaskHolder(scope="prompt_only")
            hooks = build_affine_hooks(spec, mask_holder=mh)
        # Pass hooks AND intervention_spec: HF uses the hooks, vLLM the spec, and run_eval's
        # fail-loud guard rejects hooks-without-spec (silently-clean "intervened" rows).
        df = run_eval(model, tok, items, hooks=hooks, mask_holder=mh, intervention_spec=spec,
                      max_new_tokens=MAX_NEW, device=device, model_name=cfg.model_name, cond=cond)
        df["basis"] = "clean" if cond == CLEAN else basis
        df["operator"] = "clean" if cond == CLEAN else OPERATOR
        df["rank"] = 0 if cond == CLEAN else RANK
        df["lam_mid"], df["lam_high"] = mid, high
        df["lambda_source"] = "clean" if cond == CLEAN else "raw_grid"
        df["n_shot"] = N_SHOT
        SHARD_DIR.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)             # written last => a shard on disk is complete
        _done += len(items)
        det = df[~df["output_lang"].astype(str).isin(["", "?"])]
        fid = float((det["output_lang"] == lang).mean()) if len(det) else float("nan")
        prog(f"{lang:3s} {cond:34s} acc={df['correct'].mean():.3f} fid={fid:.3f} "
             f"trunc={df['truncated'].mean():.3f} [{time.time()-t0:.0f}s]")
        _bar(f"{lang}/{cond}")

# --- reduce -----------------------------------------------------------------------------------------
shards = sorted(SHARD_DIR.glob("*.csv")) if SHARD_DIR.exists() else []
if not shards:
    sys.exit("no shards on disk — nothing to reduce")
prog(f"reducing {len(shards)} shards ...")
items_df = pd.concat([pd.read_csv(p) for p in shards], ignore_index=True)
agg_df = pd.concat([aggregate(items_df[items_df["cond"] == c]) for c in items_df["cond"].unique()],
                   ignore_index=True)
item_path = results_path(f"E9_lamgrid_items{_SFX}_{TAG}.csv", TAG)
agg_path = results_path(f"E9_lamgrid_agg{_SFX}_{TAG}.csv", TAG)
items_df.to_csv(item_path, index=False)
agg_df.to_csv(agg_path, index=False)

# The cell coordinates, one row per (cond, language) — this IS the heatmap.
items_df["fid"] = (items_df.output_lang.astype(str) == items_df.lang).astype(float)
dots = (items_df.groupby(["cond", "lang"], sort=False)
        .agg(acc=("correct", "mean"), fid=("fid", "mean"),
             trunc=("truncated", "mean"), n=("correct", "size")).reset_index())
meta = items_df.drop_duplicates(["cond", "lang"])[
    ["cond", "lang"] + [c for c in ("basis", "operator", "rank", "lam_mid", "lam_high",
                                    "lambda_source", "engine") if c in items_df]]
dots = dots.merge(meta, on=["cond", "lang"], how="left")
dots_path = results_path(f"E9_lamgrid_dots{_SFX}_{TAG}.csv", TAG)
dots.to_csv(dots_path, index=False)
prog(f"wrote {item_path.name}, {agg_path.name}, {dots_path.name}")
prog(f"engines present: {sorted(items_df.engine.unique()) if 'engine' in items_df else ['<none>']}")

# The E9 cross-check, printed rather than asserted: the (+0.3, -0.3) cell is the same edits, bands
# and lambda as e9_<basis>_proj_r10_d100, so the two runs must agree up to decode noise (SD 0.0074
# on the rank-1 family spread) — WHEN the caps match. At LG2_MAX_NEW != 512 this is advisory only.
e9_dots = results_path(f"E9_grid_dots_{TAG}.csv", TAG)
if e9_dots.exists():
    ref = pd.read_csv(e9_dots)
    prog(f"--- (+0.3, -0.3) vs the E9 dose-grid centre  [caps {MAX_NEW} vs 512"
         f"{'' if MAX_NEW == 512 else ' — ADVISORY, not a gate'}] ---")
    for basis in BASES:
        here = dots[dots.cond == cond_label(basis, *PAPER_CELL)]
        there = ref[ref.cond == f"e9_{basis}_{OPERATOR}_r{RANK}_d100"]
        if len(here) and len(there):
            prog(f"  {basis:8s} this run acc={here.acc.mean():.3f} fid={here.fid.mean():.3f}"
                 f"   |   E9 acc={there.acc.mean():.3f} fid={there.fid.mean():.3f}"
                 f"   |   dacc={here.acc.mean()-there.acc.mean():+.3f}")

for cond, g in dots.groupby("cond", sort=False):
    prog(f"  {cond:34s} acc={g.acc.mean():.3f} fid={g.fid.mean():.3f} "
         f"({g.lang.nunique()} langs, n={int(g.n.sum())})")
