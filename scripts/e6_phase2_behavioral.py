"""E6 Phase 2 — behavioral head-to-head of the Plan-B operators (E6_planb_operators.md §4 P2).

The nb08 (E5 P3) protocol verbatim, with the condition set swapped: per benchmark × eval
language, tune each geometry/operator SEPARATELY on the same seeded dev subsample via
`tuning.coordinate_search` (the affine specs ride the same search — tuning.py E6 note), freeze,
and report on test under one shared `prompt_only` scope:

    clean                  no intervention
    alg1_tuned             hard projection of Algorithm-1 M_s (the incumbent, rank L-1)
    diffpca_tuned          hard projection of the angular DiffPCA span (rank-matched)
    leace_tuned            whitened oblique erasure of the language-mean span (B1)
    wiener_tuned           random-effects posterior shrinkage (B3)
    diffpca_oblique_tuned  E7 cross: DiffPCA span erased obliquely (leace within the diffPCA basis)
    diffpca_wiener_tuned   E7 cross: DiffPCA span shrunk softly (wiener within the diffPCA basis)
    diffpca_raw_oblique_tuned  E7 raw cross: RAW (non-angular) DiffPCA span erased obliquely (leace)
    diffpca_raw_wiener_tuned   E7 raw cross: RAW (non-angular) DiffPCA span shrunk softly (wiener)
    shrink_tuned           energy-matched uniform shrink (the nonspecific control, H3)

The two raw crosses (change #4) are gated with `diffpca_raw` on `not angular_forced(tag)` — absent on
the 4 massive-activation models where raw DiffPCA collapses.

The full target×operator matrix (mean-span vs diffPCA-span) × (projection / oblique / soft) — the
E7 novel contribution; the paired file adds each cross cell vs BOTH parents (G4 "compounds").

Data-role discipline (E5 §2): every estimator is fit on parallel MATH only; λ tuned on dev
only; every reported number from test only. Artifacts mirror E5 P3, stamped E6:

    results/E6_phase2_items_<model>.csv       per-item rows, all conditions
    results/E6_phase2_agg_<model>.csv         per (task, lang, cond) accuracy + bootstrap CI
    results/E6_phase2_paired_<model>.csv      paired deltas: each operator − alg1, and − clean
    results/E6_phase2_searchlog_<model>.csv   the dev λ-sweep logs per condition
    results/E6_phase2_doseladder_<model>.csv  test-side matched-dose frontier: acc + dose_mid/high
                                              per (arm, rung), the H4/G4 readout (audit #1)
    results/E6_phase2_ladderpaired_<model>.csv paired deltas at each matched-dose rung (operator−alg1,
                                              cross−parent) — H4/G4 read on TEST, not the dev envelope
    results/E6_phase2_crossverdict_<model>.csv IUT G4 verdict per cross (rung −1 = dev-argmax point,
                                              rung ≥0 = matched-dose rung)
    results/E6_phase2_progress_<model>.log    streaming progress sidecar

Dose comparability (E6 doc §5): the λ grids are PER ARM. At equal λ the gentle operators'
edits are 7-40x smaller than the hard projection's, and λ=1 is their designed operating point
(full linear guardedness / full posterior removal) — so leace/wiener search a grid reaching
λ≥1 while alg1 keeps the paper-adjacent grid and shrink shares alg1's (its ε is energy-matched
to alg1 at every λ). To keep arms comparable anyway, every searchlog row and every frozen spec
is annotated with its **dose** = Σ_l λ_l² e_l (e_l = unit-λ edit energy fraction at layer l,
`operators.edit_energy` on cached rows). The accuracy-vs-dose frontier is the headline readout,
not the raw λ argmax — and it is built **test-side**: each arm's dev-tuned schedule is scaled by
α=sqrt(D/dose_tuned) onto a common target-dose grid and re-evaluated on TEST (dose(α·λ)=α²·dose(λ)
preserves the ablate/re-inject band ratio), so H4/G4 are decided at MATCHED dose from honest test
accuracies rather than the dev search's max-envelope (E7_results audit #1).

Env (same knobs as the E5 notebooks, so scripts/e5_scaleout.py can chain it):
    E5_MODEL / E5_N_SAMPLES / E5_FULL; E6_LANGS (comma list) overrides the eval subset;
    E6_SEARCH = coordinate (default) | grid | optuna (multi-objective acc/fidelity search that
    un-freezes the ablate/inject bands — recommended for the 7B pair); E6_N_TRIALS (optuna).
"""
import os, sys, pathlib, time
_root = next(p for p in [pathlib.Path.cwd(), *pathlib.Path.cwd().parents]
             if (p / "src" / "config.py").exists())
sys.path.insert(0, str(_root / "src"))

import numpy as np
import pandas as pd
import torch

from config import Config, set_seeds, get_device, results_path
from extract import load_model_and_tokenizer, load_or_extract_acts, print_massive_activation_report
from candidates import build_layer_subspaces, layer_slice, pooled_long_form
from benchmarks import TASKS, eval_languages, load_benchmark, split_dev_test
from intervene import (AffineEdit, AffineSpec, InterventionSpec, MaskHolder,
                       build_affine_hooks, build_layer_hooks)
from operators import build_layer_edits, edit_energy, projection_edit
from tuning import (coordinate_search, grid_search, optuna_search, lam_from_params,
                    optuna_warmstart_delta)
from evaluate import (run_eval, aggregate, paired_delta, classify_crosses,
                      low_resource_summary, holm_adjust, LOW_RESOURCE)
from geometry import bootstrap_pvalue_cluster
from models import angular_forced

set_seeds(0)
cfg = Config(model_name=os.environ.get("E5_MODEL", "Qwen/Qwen2.5-1.5B-Instruct"),
             n_samples=int(os.environ.get("E5_N_SAMPLES", "512")))
FULL = bool(os.environ.get("E5_FULL"))
device = get_device()
MODEL_TAG = cfg.model_name.split("/")[-1]
SEED = 0

LANG_SUBSET = (set(os.environ["E6_LANGS"].split(",")) if os.environ.get("E6_LANGS")
               else (set(cfg.langs) if FULL else {"en", "sw"}))
# (E5_TASKS is resolved once in src/benchmarks.py, so the imported TASKS is already narrowed.)
N_SHOT, DEV_FRAC = 8, 0.5
N_GEN = int(os.environ["E5_N_GEN"]) if os.environ.get("E5_N_GEN") else (None if FULL else 30)
N_LIK = int(os.environ["E5_N_LIK"]) if os.environ.get("E5_N_LIK") else (2000 if FULL else 150)
N_DEV_GEN = int(os.environ["E5_N_DEV_GEN"]) if os.environ.get("E5_N_DEV_GEN") else (60 if FULL else 8)
N_DEV_LIK = int(os.environ["E5_N_DEV_LIK"]) if os.environ.get("E5_N_DEV_LIK") else (200 if FULL else 30)

# Per-arm λ grids (dose comparability — see module docstring). alg1 keeps the paper-adjacent
# grid (None -> tuning defaults on FULL); shrink shares it (energy-matched per λ by
# construction); the gentle operators get a grid that reaches their λ=1 operating point.
# Symmetric projection ceiling (Group F): the projection arms' top is the natural full-removal point
# λ=1.0 — a hard projection at λ>1 REFLECTS rather than removes, so 1.0 (not the gentle arms' 1.5) is
# the right ceiling. Pairs with the Group-A boundary flag: a prog() warning fires if alg1 still
# argmaxes at its edge, so a dose-starved projection baseline is visible rather than silent.
_PROJ_GRIDS = None if FULL else {"lam_mid": (0.2, 0.4, 0.7, 1.0), "lam_high": (0.0, -0.2, -0.5)}
_GENTLE_GRIDS = ({"lam_mid": (0.25, 0.5, 0.75, 1.0, 1.25), "lam_high": (0.0, -0.25, -0.5)}
                 if FULL else {"lam_mid": (0.5, 1.0), "lam_high": (0.0, -0.5)})
# Projection arms (alg1, diffpca) share the paper-adjacent grid; gentle operators — incl. the
# diffPCA×operator cross cells — reach their λ=1 operating point.
GRIDS_BY_ARM = {"alg1": _PROJ_GRIDS, "diffpca": _PROJ_GRIDS, "shrink": _PROJ_GRIDS,
                "diffpca_raw": _PROJ_GRIDS,          # raw DiffPCA is still a hard projection
                "leace": _GENTLE_GRIDS, "wiener": _GENTLE_GRIDS,
                "diffpca_oblique": _GENTLE_GRIDS, "diffpca_wiener": _GENTLE_GRIDS,
                "diffpca_raw_oblique": _GENTLE_GRIDS, "diffpca_raw_wiener": _GENTLE_GRIDS}  # raw × operator
# optuna λ ranges per arm (same dose logic, continuous). Projection ceiling raised to λ=1.0 / floor
# to -0.5 (Group F) so the hard-projection arms search their full symmetric ablate/re-inject range.
_PROJ_RANGE, _GENTLE_RANGE = ((0.05, 1.0), (-0.5, 0.0)), ((0.25, 1.5), (-0.5, 0.0))
RANGES_BY_ARM = {"alg1": _PROJ_RANGE, "diffpca": _PROJ_RANGE, "shrink": _PROJ_RANGE,
                 "diffpca_raw": _PROJ_RANGE,         # projection profile, gated to non-forced models
                 "leace": _GENTLE_RANGE, "wiener": _GENTLE_RANGE,
                 "diffpca_oblique": _GENTLE_RANGE, "diffpca_wiener": _GENTLE_RANGE,
                 "diffpca_raw_oblique": _GENTLE_RANGE, "diffpca_raw_wiener": _GENTLE_RANGE}  # raw × operator
# Boundary-triggered escalation (tuning.py; E7 execution-flow Q&A Q5): when an arm's frozen champion
# pins at a λ edge, the search window widens on exactly that side and re-runs, warm-started. The
# projection family's λ_mid cap IS its range top (λ>1 reflects — anti-language injection, not more
# ablation), so only its λ_high side can widen; gentle operators may escalate λ_mid to 1.5× their
# ceiling. E6_ESCALATE=0 disables (grid search has no escalation path — unused in E7).
ESCALATE = int(os.environ.get("E6_ESCALATE", "1"))
_PROJ_CAPS, _GENTLE_CAPS = (1.0, -1.0), (2.25, -1.0)
CAPS_BY_ARM = {arm: (_PROJ_CAPS if RANGES_BY_ARM[arm] == _PROJ_RANGE else _GENTLE_CAPS)
               for arm in RANGES_BY_ARM}
SEARCH = os.environ.get("E6_SEARCH", "coordinate")
N_TRIALS = int(os.environ.get("E6_N_TRIALS", "40"))
DOSE_ROWS = 256    # cached-row subsample per layer for the unit-λ energy table

# Low-resource dev pooling (Group C): hoist tuning from per-language to per (task, tune-group), so the
# low-resource headline langs share ONE λ*/band fit on a pooled dev slice instead of each getting a
# noisy tiny-dev fit. Default "" = per-language singletons = today's behavior exactly (non-regression).
#   "low"     -> all evaluate.LOW_RESOURCE langs present form ONE pooled "low" group; every other lang
#                stays its own singleton (high-resource numbers remain per-language, comparable).
#   "lowhigh" -> additionally pool the non-low langs into a "high" group.
# Invariant: ONLY dev tuning is pooled; every reported test number stays strictly per-language.
POOL_DEV = os.environ.get("E5_POOL_DEV", "")

# ---- test-side dose ladder (H4/G4 frontier — E7_results audit #1) --------------------------------
# The single dev-argmax spec gives ONE test point per arm, and the dose-vs-acc *frontier* only
# exists on the dev searchlog, whose accuracies λ-selection maximized (a winner's-curse envelope).
# The H4/G4 read ("a better operator/cross wins AT EQUAL DOSE") therefore needs multiple *test*
# points per arm at *matched* dose. We freeze each arm's dev-tuned schedule SHAPE and scale it by a
# scalar α to hit a grid of common target doses: dose(α·λ) = α²·dose(λ), so α = sqrt(D / dose_tuned)
# lands the arm exactly on target dose D while preserving its ablate/re-inject band ratio. Test
# accuracy at those scaled schedules is honest (test items never entered selection) — the exact
# test-side analogue of the rank-curve fix (freeze λ* on dev, sweep the other axis, score on test).
LADDER_K = int(os.environ.get("E6_LADDER_K", "4"))     # matched-dose rungs (0/1 disables the ladder)
ALPHA_MIN, ALPHA_MAX = 0.3, 3.0                        # clamp schedule scaling to sane extents


def _resolve_mde():
    """Minimum detectable effect for the IUT gate (Group F). Precedence mirrors tuning._resolve_trough:
    env float E6_MDE → E6_MDE_JSON {model_tag, mde} when the tag matches → 0.0 (strict CI verdict).

    Definition (documented in the E6/E7 docs): MDE = half-width of the *dev/pilot* paired-delta
    cluster-bootstrap CI for `diffpca_tuned − alg1_tuned` (or a pre-registered δ), computed on
    dev/pilot ONLY — never the confirmatory test split. The default 0.0 leaves every run that doesn't
    set the env byte-identical (the strict CI-based `iut_cross_verdict`, which can't say 'redundant')."""
    v = os.environ.get("E6_MDE")
    if v not in (None, ""):
        return float(v)
    jpath = os.environ.get("E6_MDE_JSON")
    if jpath and pathlib.Path(jpath).exists():
        import json
        meta = json.loads(pathlib.Path(jpath).read_text())
        if meta.get("model_tag") == MODEL_TAG:
            return float(meta.get("mde", 0.0))
        print(f"[mde] WARNING: E6_MDE_JSON={jpath} tag={meta.get('model_tag')} != {MODEL_TAG}; ignoring",
              flush=True)
    return 0.0


MDE = _resolve_mde()                                    # 0.0 => strict CI verdict (E7 deferred #7)

PROG = results_path(f"E6_phase2_progress_{MODEL_TAG}.log", MODEL_TAG)
def prog(msg):
    line = f"{time.strftime('%H:%M:%S')}  {msg}"
    print(line, flush=True)
    with open(PROG, "a") as f:
        f.write(line + "\n")

prog(f"=== E6 P2 start | {MODEL_TAG} | full={FULL} | langs {sorted(LANG_SUBSET)} ===")

# ---- construction corpus: fit every estimator on the FULL parallel-MATH cache --------------------
model, tok = load_model_and_tokenizer(cfg, device)
acts = load_or_extract_acts(cfg)
n_layers = int(next(iter(acts.values())).shape[1])
_ = print_massive_activation_report(acts)

# Estimators fit on the full parallel-MATH corpus, exactly like nb08's M_s (the benchmark
# dev/test items are disjoint from MATH, so the E5 data-role discipline is unchanged).
t0 = time.time()
geoms: dict[str, dict[int, object]] = {
    "alg1": build_layer_subspaces(acts, range(n_layers), name="alg1", rank=cfg.rank),
    "diffpca": build_layer_subspaces(acts, range(n_layers), name="diffpca", rank=cfg.rank),
    "leace": build_layer_edits(acts, range(n_layers), name="leace"),
    "wiener": build_layer_edits(acts, range(n_layers), name="wiener"),
    "shrink": build_layer_edits(acts, range(n_layers), name="shrink"),
}
# E7 diffPCA × operator cross: the diffPCA span (rank-matched) removed by a better OPERATOR — the
# oblique-whitened (leace) and soft-shrinkage (wiener) cells, injecting the angular diffPCA basis
# per layer. Screen-only wdiffpca/wiener_inst live in e6_phase01; these are the promoted eval arms.
_diffpca_ms = geoms["diffpca"]
geoms["diffpca_oblique"] = build_layer_edits(acts, range(n_layers), name="leace",
                                             basis_by_layer=_diffpca_ms)
geoms["diffpca_wiener"] = build_layer_edits(acts, range(n_layers), name="wiener",
                                            basis_by_layer=_diffpca_ms)
# E7 angular-vs-raw ablation (Group D): raw (non-angular) DiffPCA as a fully-tuned sibling projection
# arm — its OWN dev λ-search, so `diffpca` (angular) vs `diffpca_raw` is a genuine best-vs-best read.
# Gated to non-forced models: on the 4 massive-activation models raw DiffPCA collapses, and that
# collapse IS the finding, so we skip the arm there rather than report a degenerate number.
if not angular_forced(MODEL_TAG):
    geoms["diffpca_raw"] = build_layer_subspaces(acts, range(n_layers), name="diffpca",
                                                 rank=cfg.rank, diffpca_angular=False)
    # E7 raw-DiffPCA × operator crosses (change #4): the raw (non-angular) DiffPCA span injected into
    # the whitened operators — the raw-span analogue of diffpca_oblique/diffpca_wiener. Gated with
    # diffpca_raw (the raw span only exists on non-forced models), so their span parent is present.
    _diffpca_raw_ms = geoms["diffpca_raw"]
    geoms["diffpca_raw_oblique"] = build_layer_edits(acts, range(n_layers), name="leace",
                                                     basis_by_layer=_diffpca_raw_ms)
    geoms["diffpca_raw_wiener"] = build_layer_edits(acts, range(n_layers), name="wiener",
                                                    basis_by_layer=_diffpca_raw_ms)
else:
    prog(f"diffpca_raw SKIPPED: {MODEL_TAG} is angular-forced (raw DiffPCA collapses — the finding)")
prog(f"estimators built for {n_layers} layers in {time.time()-t0:.0f}s (n={cfg.n_samples}); "
     f"arms {sorted(geoms)}")

# ---- dose table: unit-λ edit energy fraction per (arm, layer) on cached rows ---------------------
t0 = time.time()
_rng = np.random.default_rng(SEED)
DOSE: dict[str, dict[int, float]] = {name: {} for name in geoms}
for layer in range(n_layers):
    X_l, _, _ = pooled_long_form(layer_slice(acts, layer))
    idx = torch.as_tensor(np.sort(_rng.choice(X_l.shape[0], size=min(DOSE_ROWS, X_l.shape[0]),
                                              replace=False)))
    X_l = X_l[idx]
    for name, mapping in geoms.items():
        obj = mapping[layer]
        edit = obj if isinstance(obj, AffineEdit) else projection_edit(obj)
        DOSE[name][layer] = edit_energy(edit, X_l)
prog(f"dose table built in {time.time()-t0:.0f}s "
     f"(trough-layer e: " + ", ".join(f"{n} {DOSE[n][n_layers // 2]:.3f}" for n in geoms) + ")")


def _schedule_dose(name, lam_by_layer):
    return float(sum(l * l * DOSE[name][layer] for layer, l in lam_by_layer.items()))


def _schedule_dose_split(name, lam_by_layer):
    """(dose_mid, dose_high): ablate-band (λ>0) vs re-inject-band (λ<0) edit energy (deferred #11).

    A single matched *total* dose can hide different mid/high compositions across arms, so the
    ladder annotates both. We split by **λ sign** rather than by a frozen band tuple, which is
    search-agnostic: coordinate/grid keep λ_mid>0 on the ablate band and λ_high≤0 on the re-inject
    band (so this is byte-identical to the old band-based split on any coordinate/grid spec — the mid
    band is exactly the λ>0 layers), while optuna — whose bands vary per trial, so there is no single
    `attrs["bands"]` tuple — still gets a correct, non-NaN split (the fix for the optuna→NaN headline
    bug). Zero-λ entries are already dropped upstream (make_schedule/make_bands), so the two branches
    partition the schedule exactly. Convention: mid = ablate (λ>0), high = re-inject (λ<0)."""
    dose_mid = sum(l * l * DOSE[name][layer] for layer, l in lam_by_layer.items() if l > 0)
    dose_high = sum(l * l * DOSE[name][layer] for layer, l in lam_by_layer.items() if l < 0)
    return float(dose_mid), float(dose_high)


def _scale_spec(spec, alpha):
    """Copy `spec` with every λ scaled by `alpha` (preserves band shape, scope, estimator)."""
    lam = {l: alpha * v for l, v in spec.lam.items()}
    if isinstance(spec, AffineSpec):
        return AffineSpec(edits=spec.edits, lam=lam, scope=spec.scope)
    return InterventionSpec(subspaces=spec.subspaces, lam=lam, scope=spec.scope)


def _dose_ladder_targets(tuned_doses, k=LADDER_K):
    """Common target-dose grid: the geomspace over the arms' tuned-dose range UNIONED with each arm's
    own tuned dose (Group F), so every arm has a rung exactly at its own operating point (α=1) rather
    than only at interpolated common doses. Sorted + de-duped; empty if degenerate."""
    pos = [float(d) for d in tuned_doses if d > 0]
    if k < 2 or len(pos) < 2:
        return []
    grid = list(np.geomspace(min(pos), max(pos), k))
    return sorted({round(float(d), 9) for d in (*grid, *pos)})   # union geomspace + each tuned dose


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


def _search(name, mapping, dev_tune):
    """Per-arm search dispatch (E6_SEARCH env), with the arm's own λ grid/ranges."""
    common = dict(model_tag=MODEL_TAG, scope="prompt_only", device=device,
                  model_name=cfg.model_name)
    mid_cap, high_cap = CAPS_BY_ARM[name]
    if SEARCH == "coordinate":
        return coordinate_search(model, tok, dev_tune, mapping, n_layers,
                                 grids=GRIDS_BY_ARM[name], escalate=ESCALATE,
                                 lam_mid_cap=mid_cap, lam_high_cap=high_cap, **common)
    if SEARCH == "grid":
        return grid_search(model, tok, dev_tune, mapping, n_layers,
                           grids=GRIDS_BY_ARM[name], **common)
    if SEARCH == "optuna":
        mid_r, high_r = RANGES_BY_ARM[name]
        study, specs = optuna_search(model, tok, dev_tune, mapping, n_layers,
                                     n_trials=N_TRIALS, lam_mid_range=mid_r,
                                     lam_high_range=high_r, escalate=ESCALATE,
                                     lam_mid_cap=mid_cap, lam_high_cap=high_cap, **common)
        best = study.best_trials
        champ_i = max(range(len(best)), key=lambda i: best[i].values[0])
        spec = specs[champ_i]
        log = study.trials_dataframe(attrs=("value", "params")).rename(
            columns={"values_0": "acc", "values_1": "fidelity"})
        log.attrs["boundary"] = study.user_attrs.get("boundary")     # Group A flag (per-trial → study)
        log.attrs["optuna_provenance"] = optuna_warmstart_delta(study, best[champ_i])   # Group G
        return spec, log
    raise ValueError(f"unknown E6_SEARCH={SEARCH!r}")


def _annotate_dose(name, log):
    """Populate the searchlog `dose` column for EVERY search mode (Group B: fixes optuna→NaN).

    Coordinate/grid logs carry `attrs["bands"]` + `lam_mid`/`lam_high` columns, so each row's
    schedule is (fixed bands × row λs). Optuna logs instead carry per-trial `params_*` columns (the
    bands themselves vary per trial, so there is no single band tuple), so each row's schedule is
    rebuilt via `lam_from_params`. Either way `E6_phase2_searchlog_*.csv` gains a real `dose` — the
    dose-vs-acc frontier the ladder reads is otherwise NaN for exactly the models we put on optuna."""
    cols = set(log.columns)
    bands = getattr(log, "attrs", {}).get("bands")
    if bands is not None and {"lam_mid", "lam_high"} <= cols:
        mid = range(bands["mid_start"], bands["mid_end"])
        high = range(bands["mid_end"], bands["high_end"])
        log["dose"] = [
            _schedule_dose(name, {**{l: r.lam_mid for l in mid}, **{l: r.lam_high for l in high}})
            for r in log.itertuples()
        ]
    elif {"params_a_start", "params_lam_mid"} <= cols:              # optuna band-mode trials
        band_keys = ("params_a_start", "params_a_end", "params_i_start", "params_i_end",
                     "params_lam_mid", "params_lam_high")
        def _row_dose(r):
            vals = [getattr(r, k) for k in band_keys]
            if any(pd.isna(v) for v in vals):
                return float("nan")                                # pruned/failed trial: no schedule
            p = {"a_start": int(r.params_a_start), "a_end": int(r.params_a_end),
                 "i_start": int(r.params_i_start), "i_end": int(r.params_i_end),
                 "lam_mid": float(r.params_lam_mid), "lam_high": float(r.params_lam_high)}
            return _schedule_dose(name, lam_from_params(p, n_layers, per_layer=False))
        log["dose"] = [_row_dose(r) for r in log.itertuples()]


def _tune(name, mapping, pooled_dev):
    """Tune one arm on the (possibly pooled) dev set -> (frozen spec, dose-annotated searchlog)."""
    spec, log = _search(name, mapping, pooled_dev)
    _annotate_dose(name, log)
    return spec, log


def _apply(spec, test, cond):
    """Evaluate a frozen spec on one language's test split -> per-item df stamped `cond`."""
    mh = MaskHolder(scope=spec.scope)
    return run_eval(model, tok, test, hooks=_hooks_for(spec, mh), mask_holder=mh,
                    device=device, model_name=cfg.model_name, cond=cond)


def _tune_group(lang):
    """The tuning group a lang belongs to under E5_POOL_DEV (default: its own singleton = today)."""
    if POOL_DEV in ("low", "lowhigh") and lang in LOW_RESOURCE:
        return "low"
    if POOL_DEV == "lowhigh":
        return "high"
    return lang


def _pooled_dev(devs_by_lang, task):
    """Build one dev set for a tune-group: ≈cap//n_langs seeded items per lang, concatenated to ≤cap.

    A singleton group returns `_dev_subsample(dev, task)` — byte-identical to the per-language path,
    so E5_POOL_DEV unset reproduces today's tuning exactly. For a multi-lang group each lang keeps its
    own `lang` on every item, so `_fidelity` (per-row lang match) and per-item accuracy stay correct
    on the mixed pool; only the dev *tuning* is pooled, never any reported test number."""
    cap = N_DEV_GEN if task == "mgsm" else N_DEV_LIK
    langs = sorted(devs_by_lang)
    if len(langs) == 1:
        return _dev_subsample(devs_by_lang[langs[0]], task)
    per = max(1, (cap or 0) // len(langs)) if cap else None
    pool = []
    for i, lang in enumerate(langs):
        d = devs_by_lang[lang]
        k = min(per, len(d)) if per else len(d)
        rng = np.random.default_rng(SEED + i)                      # distinct draw per lang
        pick = np.sort(rng.choice(len(d), size=k, replace=False))
        pool += [d[j] for j in pick]
    return pool[:cap] if cap and len(pool) > cap else pool


item_frames, log_frames, dose_rows = [], [], []
ladder_frames, ladder_rows = [], []          # test-side matched-dose frontier (H4/G4, audit #1)
provenance_rows = []                          # optuna warm-start provenance (Group G)
for task in TASKS:
    langs = [l for l in eval_languages(task, cfg) if l in LANG_SUBSET]
    if not langs:
        continue
    n = N_GEN if task == "mgsm" else N_LIK
    n_shot = N_SHOT if task == "mgsm" else 0

    # ---- Phase A: load + split every lang; keep dev/test per lang -----------------------------
    dev_by_lang, test_by_lang = {}, {}
    for lang in langs:
        prog(f"{task}/{lang}: loading + split")
        items = load_benchmark(task, lang, "test", cfg=cfg, n=n, seed=SEED, n_shot=n_shot)
        dev, test = split_dev_test(items, dev_frac=DEV_FRAC, seed=SEED)
        dev_by_lang[lang], test_by_lang[lang] = dev, test

    # group langs -> a tune-group each (default POOL_DEV unset: one singleton per lang = today)
    groups: dict[str, list[str]] = {}
    for lang in langs:
        groups.setdefault(_tune_group(lang), []).append(lang)

    # ---- Phase B: tune every arm ONCE per group on the (pooled) dev; annotate + log ------------
    group_frozen: dict[str, dict[str, object]] = {}
    for group, glangs in groups.items():
        pooled_dev = _pooled_dev({l: dev_by_lang[l] for l in glangs}, task)
        group_frozen[group] = {}
        loglang = glangs[0] if len(glangs) == 1 else group      # pooled group rows stamped lang="low"
        for name, mapping in geoms.items():
            cond = f"{name}_tuned"
            spec, log = _tune(name, mapping, pooled_dev)
            group_frozen[group][name] = spec
            log.insert(0, "task", task); log.insert(1, "lang", loglang); log.insert(2, "cond", cond)
            log_frames.append(log)
            bd = getattr(log, "attrs", {}).get("boundary")       # Group A boundary-argmax flag
            if bd and (bd.get("lam_mid") or bd.get("lam_high")):
                prog(f"{task}/{loglang}: WARNING {cond} argmax at dose ceiling {bd} (dose-starved?)")
            prov = getattr(log, "attrs", {}).get("optuna_provenance")
            if prov:
                provenance_rows.append(dict(task=task, group=loglang, arm=name, **prov))

    # ---- Phase C: per lang, eval clean + each arm's GROUP spec on that lang's test; ladder per lang.
    # Only dev tuning was pooled; every reported test number below stays strictly per-language.
    for lang in langs:
        frozen = group_frozen[_tune_group(lang)]
        test = test_by_lang[lang]
        df_clean = run_eval(model, tok, test, hooks=None, device=device,
                            model_name=cfg.model_name, cond="clean")
        item_frames.append(df_clean)
        prog(f"{task}/{lang}: clean {df_clean['correct'].mean():.3f}")
        for name in geoms:
            cond = f"{name}_tuned"
            spec = frozen[name]
            df = _apply(spec, test, cond)
            item_frames.append(df)
            dose = _schedule_dose(name, spec.lam)
            dose_rows.append(dict(task=task, lang=lang, cond=cond, dose=dose,
                                  lam=";".join(f"{l}:{v:+.2f}" for l, v in sorted(spec.lam.items()))))
            prog(f"{task}/{lang}: {cond} {df['correct'].mean():.3f} (dose {dose:.3f})")

        # ---- test-side dose ladder: re-evaluate each arm's frozen schedule, scaled to a common
        # target-dose grid, so H4/G4 can be read at MATCHED dose on test (not the dev max-envelope).
        targets = _dose_ladder_targets([_schedule_dose(nm, frozen[nm].lam) for nm in frozen])
        for name in frozen:
            spec0 = frozen[name]
            d0 = _schedule_dose(name, spec0.lam)
            if d0 <= 0:
                ladder_rows.append(dict(task=task, lang=lang, arm=name, rung=-1,
                                        dose_target=float("nan"), dose=float(d0),
                                        dose_mid=float("nan"), dose_high=float("nan"),
                                        alpha=float("nan"), acc=float("nan"),
                                        skipped="zero_dose"))       # audit row (Group F)
                continue
            for rung, D in enumerate(targets):
                alpha = (D / d0) ** 0.5
                if not (ALPHA_MIN <= alpha <= ALPHA_MAX):
                    ladder_rows.append(dict(task=task, lang=lang, arm=name, rung=rung,
                                            dose_target=float(D), dose=float("nan"),
                                            dose_mid=float("nan"), dose_high=float("nan"),
                                            alpha=float(alpha), acc=float("nan"),
                                            skipped="alpha_out_of_range"))   # audit row (Group F)
                    continue                  # schedule scaling would leave the arm's sane range
                spec_k = _scale_spec(spec0, alpha)
                mh = MaskHolder(scope=spec_k.scope)
                dfk = run_eval(model, tok, test, hooks=_hooks_for(spec_k, mh), mask_holder=mh,
                               device=device, model_name=cfg.model_name, cond=f"{name}_rung{rung}")
                ladder_frames.append(dfk)
                dmid, dhigh = _schedule_dose_split(name, spec_k.lam)
                ladder_rows.append(dict(task=task, lang=lang, arm=name, rung=rung,
                                        dose_target=float(D), dose=_schedule_dose(name, spec_k.lam),
                                        dose_mid=dmid, dose_high=dhigh, alpha=float(alpha),
                                        acc=float(dfk["correct"].mean()), skipped=""))
            prog(f"{task}/{lang}: ladder {name} rungs "
                 f"{[r['rung'] for r in ladder_rows if r['arm']==name and r['lang']==lang and not r['skipped']]}")

items_df = pd.concat(item_frames, ignore_index=True)
search_log = pd.concat(log_frames, ignore_index=True)
agg = pd.concat([aggregate(g).assign(cond=c) for c, g in items_df.groupby("cond")],
                ignore_index=True)
agg = agg.merge(pd.DataFrame(dose_rows), on=["task", "lang", "cond"], how="left")

_RAW = ("diffpca_raw",) if "diffpca_raw" in geoms else ()      # Group D arm, absent on forced models
_RAW_CROSSES = (("diffpca_raw_oblique", "diffpca_raw_wiener")  # change #4, same gate as diffpca_raw
                if "diffpca_raw" in geoms else ())
# G4 cross registry — the single source of truth for the pairs frame, the IUT verdict, the dose ladder
# and the Holm family: each cross cell -> (diffPCA-span parent, operator-on-mean-span parent). The raw
# crosses join only when their raw-span parent exists (non-forced models).
CROSSES = {"diffpca_oblique": ("diffpca", "leace"), "diffpca_wiener": ("diffpca", "wiener")}
if _RAW_CROSSES:
    CROSSES["diffpca_raw_oblique"] = ("diffpca_raw", "leace")
    CROSSES["diffpca_raw_wiener"] = ("diffpca_raw", "wiener")

pairs = []
# vs the alg1 incumbent (H2/H4)
for name in ("diffpca", "leace", "wiener", "shrink", "diffpca_oblique", "diffpca_wiener",
             *_RAW, *_RAW_CROSSES):
    d = paired_delta(items_df, f"{name}_tuned", "alg1_tuned")
    d.insert(0, "contrast", f"{name}_tuned - alg1_tuned")
    pairs.append(d)
# vs clean (absolute gain per arm)
for cond in ("alg1_tuned", "diffpca_tuned", "leace_tuned", "wiener_tuned", "shrink_tuned",
             "diffpca_oblique_tuned", "diffpca_wiener_tuned",
             *(f"{a}_tuned" for a in (*_RAW, *_RAW_CROSSES))):
    d = paired_delta(items_df, cond, "clean")
    d.insert(0, "contrast", f"{cond} - clean")
    pairs.append(d)
# G4: each cross cell vs BOTH parents (the diffPCA-span parent and the operator-on-mean-span parent).
# The cross "compounds" only if it beats both. Derived from CROSSES so the raw crosses ride along.
for cross, parents in CROSSES.items():
    for parent in parents:
        d = paired_delta(items_df, f"{cross}_tuned", f"{parent}_tuned")
        d.insert(0, "contrast", f"{cross}_tuned - {parent}_tuned")
        pairs.append(d)
# Angular-vs-raw DiffPCA headline (Group D): the SAME rank-matched span, angular vs raw fit. Absent on
# the forced models by design (no raw arm there).
if _RAW:
    d = paired_delta(items_df, "diffpca_tuned", "diffpca_raw_tuned")
    d.insert(0, "contrast", "diffpca_tuned - diffpca_raw_tuned")
    pairs.append(d)
paired = pd.concat(pairs, ignore_index=True)

# G4 single-point verdict at each arm's dev-argmax — CI-based IUT across both parents (audit #2).
tuned_verdict = classify_crosses(paired, CROSSES, mde=MDE)
tuned_verdict.insert(0, "rung", -1)          # -1 = the dev-argmax point, not a matched-dose rung

# ---- matched-dose frontier: H4 (operator vs alg1) + G4 (cross vs both parents) read at each common
# dose rung on TEST with paired CIs (audit #1). This is the read that replaces the dev max-envelope.
H4_ARMS = ("diffpca", "leace", "wiener", "shrink", "diffpca_oblique", "diffpca_wiener",
           *_RAW, *_RAW_CROSSES)
ladder_items = pd.concat(ladder_frames, ignore_index=True) if ladder_frames else None
ladder_paired_rows, ladder_verdict_rows = [], []
if ladder_items is not None:
    rungs = sorted({int(c.rsplit("rung", 1)[-1]) for c in ladder_items["cond"].unique()})
    for rung in rungs:                       # rungs are small ints (LADDER_K < 10), so suffix match is safe
        sub = ladder_items[ladder_items["cond"].str.endswith(f"_rung{rung}")].copy()
        # strip the rung suffix so arms read as `<arm>_tuned` for paired_delta / classify_crosses
        sub["cond"] = sub["cond"].str.replace(f"_rung{rung}", "_tuned", regex=False)
        present = set(sub["cond"])
        # H4: each operator vs the alg1 incumbent, both scaled to this rung's common target dose
        for name in H4_ARMS:
            if f"{name}_tuned" not in present or "alg1_tuned" not in present:
                continue
            try:
                d = paired_delta(sub, f"{name}_tuned", "alg1_tuned")
            except ValueError:
                continue                     # arm/alg1 didn't cover the same (task,lang) at this rung
            d.insert(0, "contrast", f"{name}_tuned - alg1_tuned"); d.insert(0, "rung", rung)
            ladder_paired_rows.append(d)
        # G4: each cross vs BOTH parents at matched dose -> IUT verdict
        cross_pairs = []
        for cross, parents in CROSSES.items():
            for parent in parents:
                if f"{cross}_tuned" not in present or f"{parent}_tuned" not in present:
                    continue
                try:
                    d = paired_delta(sub, f"{cross}_tuned", f"{parent}_tuned")
                except ValueError:
                    continue
                d.insert(0, "contrast", f"{cross}_tuned - {parent}_tuned")
                cross_pairs.append(d)
        if cross_pairs:
            cp = pd.concat(cross_pairs, ignore_index=True)
            v = classify_crosses(cp, CROSSES, mde=MDE); v.insert(0, "rung", rung)
            ladder_verdict_rows.append(v)
            cp.insert(0, "rung", rung); ladder_paired_rows.append(cp)

ladder_df = pd.DataFrame(ladder_rows)
ladder_paired = (pd.concat(ladder_paired_rows, ignore_index=True)
                 if ladder_paired_rows else pd.DataFrame())
cross_verdict = (pd.concat([tuned_verdict, *ladder_verdict_rows], ignore_index=True)
                 if ladder_verdict_rows else tuned_verdict)

# ---- Holm confirmatory family (Group F): per cross cell, p_IUT = max over its two parents of the
# ONE-SIDED cluster-bootstrap p (H1: cross − parent > 0) at the TUNED dev-argmax point (the
# intersection-union p); then Holm across all cross cells -> reject_holm. This discharges the
# "Holm across the cells" promise in iut_cross_verdict, upgrading the CI-only verdict into a
# multiplicity-controlled claim. Only the tuned point (rung -1) is the confirmatory family.
def _tuned_cluster_p(cond_b, cond_a, task, lang):
    m = (items_df["task"] == task) & (items_df["lang"] == lang)
    a = items_df[m & (items_df["cond"] == cond_a)].set_index("id")["correct"].astype(float)
    b = items_df[m & (items_df["cond"] == cond_b)].set_index("id")["correct"].astype(float)
    common = a.index.intersection(b.index)
    if len(common) == 0:
        return float("nan")
    diff = (b.reindex(common) - a.reindex(common)).to_numpy()
    clusters = np.array([str(i).rsplit("-", 1)[-1] for i in common])   # problem index of <task>-<lang>-<i>
    return bootstrap_pvalue_cluster(diff, clusters, side="greater", n_boot=1000, seed=SEED)

cross_pvals = {}
conds_present = set(items_df["cond"])
for cross, parents in CROSSES.items():
    if f"{cross}_tuned" not in conds_present:
        continue
    for task in sorted(items_df["task"].unique()):
        cmask = (items_df["task"] == task) & (items_df["cond"] == f"{cross}_tuned")
        for lang in sorted(items_df[cmask]["lang"].unique()):
            ps = [_tuned_cluster_p(f"{cross}_tuned", f"{p}_tuned", task, lang) for p in parents]
            ps = [p for p in ps if not np.isnan(p)]
            if ps:
                cross_pvals[(cross, task, lang)] = max(ps)            # IUT p = the worst parent
if cross_pvals:
    holm_df = holm_adjust(cross_pvals)
    holm_df[["cross", "task", "lang"]] = pd.DataFrame(holm_df["key"].tolist(), index=holm_df.index)
    holm_df = holm_df.rename(columns={"p": "p_iut", "reject": "reject_holm"})[
        ["cross", "task", "lang", "p_iut", "p_holm", "reject_holm"]]
    holm_df["rung"] = -1                          # the Holm family is the tuned dev-argmax point only
    # merge on rung too, so ladder rungs (rung>=0) get NaN Holm columns via the left join (which
    # upcasts reject_holm bool->object) instead of a nan-into-bool assignment that pandas rejects.
    cross_verdict = cross_verdict.merge(holm_df, on=["cross", "task", "lang", "rung"], how="left")

# ---- low-resource summary into P4 (Group F, H3): one signed delta + problem-cluster CI per
# (task, low_resource) for each headline contrast, pooling problems across the low-resource langs.
_lowres_contrasts = [("diffpca_tuned", "alg1_tuned"), ("leace_tuned", "alg1_tuned"),
                     ("wiener_tuned", "alg1_tuned"),
                     ("diffpca_oblique_tuned", "diffpca_tuned"), ("diffpca_oblique_tuned", "leace_tuned"),
                     ("diffpca_wiener_tuned", "diffpca_tuned"), ("diffpca_wiener_tuned", "wiener_tuned")]
if _RAW:
    _lowres_contrasts.append(("diffpca_tuned", "diffpca_raw_tuned"))
if _RAW_CROSSES:                                          # raw crosses vs both parents (change #4)
    _lowres_contrasts += [("diffpca_raw_oblique_tuned", "diffpca_raw_tuned"),
                          ("diffpca_raw_oblique_tuned", "leace_tuned"),
                          ("diffpca_raw_wiener_tuned", "diffpca_raw_tuned"),
                          ("diffpca_raw_wiener_tuned", "wiener_tuned")]
_lowres_rows = []
for cb, ca in _lowres_contrasts:
    if cb not in conds_present or ca not in conds_present:
        continue
    pdc = paired_delta(items_df, cb, ca)
    summ = low_resource_summary(pdc, items_df, cond_b=cb, cond_a=ca)
    summ.insert(0, "contrast", f"{cb} - {ca}")
    _lowres_rows.append(summ)
lowres = pd.concat(_lowres_rows, ignore_index=True) if _lowres_rows else pd.DataFrame()
provenance = pd.DataFrame(provenance_rows)                # optuna warm-start provenance (Group G)

items_df.to_csv(results_path(f"E6_phase2_items_{MODEL_TAG}.csv", MODEL_TAG), index=False)
agg.to_csv(results_path(f"E6_phase2_agg_{MODEL_TAG}.csv", MODEL_TAG), index=False)
paired.to_csv(results_path(f"E6_phase2_paired_{MODEL_TAG}.csv", MODEL_TAG), index=False)
search_log.to_csv(results_path(f"E6_phase2_searchlog_{MODEL_TAG}.csv", MODEL_TAG), index=False)
ladder_df.to_csv(results_path(f"E6_phase2_doseladder_{MODEL_TAG}.csv", MODEL_TAG), index=False)
ladder_paired.to_csv(results_path(f"E6_phase2_ladderpaired_{MODEL_TAG}.csv", MODEL_TAG), index=False)
cross_verdict.to_csv(results_path(f"E6_phase2_crossverdict_{MODEL_TAG}.csv", MODEL_TAG), index=False)
lowres.to_csv(results_path(f"E6_phase2_lowres_{MODEL_TAG}.csv", MODEL_TAG), index=False)
if not provenance.empty:
    provenance.to_csv(results_path(f"E6_phase2_optuna_provenance_{MODEL_TAG}.csv", MODEL_TAG), index=False)
prog(f"=== E6 P2 done | rows {len(items_df)} | conds {sorted(items_df['cond'].unique())} | "
     f"ladder rungs {len(ladder_df)} | verdicts {len(cross_verdict)} ===")
print(agg.to_string(index=False))
print(paired.to_string(index=False))
if not cross_verdict.empty:
    print(cross_verdict.to_string(index=False))
