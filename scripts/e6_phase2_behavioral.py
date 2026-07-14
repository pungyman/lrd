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
    shrink_tuned           energy-matched uniform shrink (the nonspecific control, H3)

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

from config import Config, set_seeds, get_device, RESULTS_DIR
from extract import load_model_and_tokenizer, load_or_extract_acts, print_massive_activation_report
from candidates import build_layer_subspaces, layer_slice, pooled_long_form
from benchmarks import TASKS, eval_languages, load_benchmark, split_dev_test
from intervene import (AffineEdit, AffineSpec, InterventionSpec, MaskHolder,
                       build_affine_hooks, build_layer_hooks)
from operators import build_layer_edits, edit_energy, projection_edit
from tuning import coordinate_search, grid_search, optuna_search
from evaluate import run_eval, aggregate, paired_delta, classify_crosses

set_seeds(0)
cfg = Config(model_name=os.environ.get("E5_MODEL", "Qwen/Qwen2.5-1.5B-Instruct"),
             n_samples=int(os.environ.get("E5_N_SAMPLES", "512")))
FULL = bool(os.environ.get("E5_FULL"))
device = get_device()
MODEL_TAG = cfg.model_name.split("/")[-1]
SEED = 0

LANG_SUBSET = (set(os.environ["E6_LANGS"].split(",")) if os.environ.get("E6_LANGS")
               else (set(cfg.langs) if FULL else {"en", "sw"}))
TASKS = tuple(os.environ["E5_TASKS"].split(",")) if os.environ.get("E5_TASKS") else TASKS  # e.g. E5_TASKS=mgsm
N_SHOT, DEV_FRAC = 8, 0.5
N_GEN = int(os.environ["E5_N_GEN"]) if os.environ.get("E5_N_GEN") else (None if FULL else 30)
N_LIK = int(os.environ["E5_N_LIK"]) if os.environ.get("E5_N_LIK") else (2000 if FULL else 150)
N_DEV_GEN = int(os.environ["E5_N_DEV_GEN"]) if os.environ.get("E5_N_DEV_GEN") else (60 if FULL else 8)
N_DEV_LIK = int(os.environ["E5_N_DEV_LIK"]) if os.environ.get("E5_N_DEV_LIK") else (200 if FULL else 30)

# Per-arm λ grids (dose comparability — see module docstring). alg1 keeps the paper-adjacent
# grid (None -> tuning defaults on FULL); shrink shares it (energy-matched per λ by
# construction); the gentle operators get a grid that reaches their λ=1 operating point.
_PROJ_GRIDS = None if FULL else {"lam_mid": (0.2, 0.4), "lam_high": (0.0, -0.2)}
_GENTLE_GRIDS = ({"lam_mid": (0.25, 0.5, 0.75, 1.0, 1.25), "lam_high": (0.0, -0.25, -0.5)}
                 if FULL else {"lam_mid": (0.5, 1.0), "lam_high": (0.0, -0.5)})
# Projection arms (alg1, diffpca) share the paper-adjacent grid; gentle operators — incl. the
# diffPCA×operator cross cells — reach their λ=1 operating point.
GRIDS_BY_ARM = {"alg1": _PROJ_GRIDS, "diffpca": _PROJ_GRIDS, "shrink": _PROJ_GRIDS,
                "leace": _GENTLE_GRIDS, "wiener": _GENTLE_GRIDS,
                "diffpca_oblique": _GENTLE_GRIDS, "diffpca_wiener": _GENTLE_GRIDS}
# optuna λ ranges per arm (same dose logic, continuous)
_PROJ_RANGE, _GENTLE_RANGE = ((0.05, 0.5), (-0.3, 0.0)), ((0.25, 1.5), (-0.5, 0.0))
RANGES_BY_ARM = {"alg1": _PROJ_RANGE, "diffpca": _PROJ_RANGE, "shrink": _PROJ_RANGE,
                 "leace": _GENTLE_RANGE, "wiener": _GENTLE_RANGE,
                 "diffpca_oblique": _GENTLE_RANGE, "diffpca_wiener": _GENTLE_RANGE}
SEARCH = os.environ.get("E6_SEARCH", "coordinate")
N_TRIALS = int(os.environ.get("E6_N_TRIALS", "40"))
DOSE_ROWS = 256    # cached-row subsample per layer for the unit-λ energy table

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
MDE = float(os.environ.get("E6_MDE", "0.0"))           # min. detectable effect for the IUT gate
#   (0.0 => strict CI-based verdict; set from the run's power analysis — E7_results deferred #7)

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


def _schedule_dose_split(name, lam_by_layer, bands):
    """(dose_mid, dose_high): ablate-band vs re-inject-band energy (E7_results deferred #11).

    A single matched *total* dose can hide different mid/high compositions across arms, so the
    ladder annotates both; `high` is every band-outside-mid layer (the re-injection band)."""
    if not bands:
        return float("nan"), float("nan")
    mid = range(bands["mid_start"], bands["mid_end"])
    dose_mid = sum(l * l * DOSE[name][layer] for layer, l in lam_by_layer.items() if layer in mid)
    dose_high = sum(l * l * DOSE[name][layer] for layer, l in lam_by_layer.items() if layer not in mid)
    return float(dose_mid), float(dose_high)


def _scale_spec(spec, alpha):
    """Copy `spec` with every λ scaled by `alpha` (preserves band shape, scope, estimator)."""
    lam = {l: alpha * v for l, v in spec.lam.items()}
    if isinstance(spec, AffineSpec):
        return AffineSpec(edits=spec.edits, lam=lam, scope=spec.scope)
    return InterventionSpec(subspaces=spec.subspaces, lam=lam, scope=spec.scope)


def _dose_ladder_targets(tuned_doses, k=LADDER_K):
    """Common geometric target-dose grid spanning the arms' tuned-dose range (empty if degenerate)."""
    pos = [d for d in tuned_doses if d > 0]
    if k < 2 or len(pos) < 2:
        return []
    return [float(d) for d in np.geomspace(min(pos), max(pos), k)]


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
    if SEARCH == "coordinate":
        return coordinate_search(model, tok, dev_tune, mapping, n_layers,
                                 grids=GRIDS_BY_ARM[name], **common)
    if SEARCH == "grid":
        return grid_search(model, tok, dev_tune, mapping, n_layers,
                           grids=GRIDS_BY_ARM[name], **common)
    if SEARCH == "optuna":
        mid_r, high_r = RANGES_BY_ARM[name]
        study, specs = optuna_search(model, tok, dev_tune, mapping, n_layers,
                                     n_trials=N_TRIALS, lam_mid_range=mid_r,
                                     lam_high_range=high_r, **common)
        best = study.best_trials
        spec = specs[max(range(len(best)), key=lambda i: best[i].values[0])]
        log = study.trials_dataframe(attrs=("value", "params")).rename(
            columns={"values_0": "acc", "values_1": "fidelity"})
        return spec, log
    raise ValueError(f"unknown E6_SEARCH={SEARCH!r}")


def _tuned_run(name, mapping, dev_tune, test, cond):
    spec, log = _search(name, mapping, dev_tune)
    bands = getattr(log, "attrs", {}).get("bands")
    if bands is not None and {"lam_mid", "lam_high"} <= set(log.columns):
        # dose per dev candidate, reconstructed from the fixed bands + the row's λs
        mid = range(bands["mid_start"], bands["mid_end"])
        high = range(bands["mid_end"], bands["high_end"])
        log["dose"] = [
            _schedule_dose(name, {**{l: r.lam_mid for l in mid}, **{l: r.lam_high for l in high}})
            for r in log.itertuples()
        ]
    mh = MaskHolder(scope=spec.scope)
    df = run_eval(model, tok, test, hooks=_hooks_for(spec, mh), mask_holder=mh,
                  device=device, model_name=cfg.model_name, cond=cond)
    return spec, log, df


item_frames, log_frames, dose_rows = [], [], []
ladder_frames, ladder_rows = [], []          # test-side matched-dose frontier (H4/G4, audit #1)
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
        frozen: dict[str, tuple] = {}         # name -> (tuned spec, band boundaries) for the ladder
        for name, mapping in geoms.items():
            cond = f"{name}_tuned"
            spec, log, df = _tuned_run(name, mapping, dev_tune, test, cond)
            frozen[name] = (spec, getattr(log, "attrs", {}).get("bands"))
            log.insert(0, "task", task); log.insert(1, "lang", lang); log.insert(2, "cond", cond)
            log_frames.append(log)
            item_frames.append(df)
            dose = _schedule_dose(name, spec.lam)
            dose_rows.append(dict(task=task, lang=lang, cond=cond, dose=dose,
                                  lam=";".join(f"{l}:{v:+.2f}" for l, v in sorted(spec.lam.items()))))
            prog(f"{task}/{lang}: {cond} {df['correct'].mean():.3f} (dose {dose:.3f})")

        # ---- test-side dose ladder: re-evaluate each arm's frozen schedule, scaled to a common
        # target-dose grid, so H4/G4 can be read at MATCHED dose on test (not the dev max-envelope).
        targets = _dose_ladder_targets([_schedule_dose(n, frozen[n][0].lam) for n in frozen])
        for name in frozen:
            spec0, bands = frozen[name]
            d0 = _schedule_dose(name, spec0.lam)
            if d0 <= 0:
                continue
            for rung, D in enumerate(targets):
                alpha = (D / d0) ** 0.5
                if not (ALPHA_MIN <= alpha <= ALPHA_MAX):
                    continue                  # schedule scaling would leave the arm's sane range
                spec_k = _scale_spec(spec0, alpha)
                mh = MaskHolder(scope=spec_k.scope)
                dfk = run_eval(model, tok, test, hooks=_hooks_for(spec_k, mh), mask_holder=mh,
                               device=device, model_name=cfg.model_name, cond=f"{name}_rung{rung}")
                ladder_frames.append(dfk)
                dmid, dhigh = _schedule_dose_split(name, spec_k.lam, bands)
                ladder_rows.append(dict(task=task, lang=lang, arm=name, rung=rung,
                                        dose_target=float(D), dose=_schedule_dose(name, spec_k.lam),
                                        dose_mid=dmid, dose_high=dhigh, alpha=float(alpha),
                                        acc=float(dfk["correct"].mean())))
            prog(f"{task}/{lang}: ladder {name} rungs "
                 f"{[r['rung'] for r in ladder_rows if r['arm']==name and r['lang']==lang]}")

items_df = pd.concat(item_frames, ignore_index=True)
search_log = pd.concat(log_frames, ignore_index=True)
agg = pd.concat([aggregate(g).assign(cond=c) for c, g in items_df.groupby("cond")],
                ignore_index=True)
agg = agg.merge(pd.DataFrame(dose_rows), on=["task", "lang", "cond"], how="left")

pairs = []
# vs the alg1 incumbent (H2/H4)
for name in ("diffpca", "leace", "wiener", "shrink", "diffpca_oblique", "diffpca_wiener"):
    d = paired_delta(items_df, f"{name}_tuned", "alg1_tuned")
    d.insert(0, "contrast", f"{name}_tuned - alg1_tuned")
    pairs.append(d)
# vs clean (absolute gain per arm)
for cond in ("alg1_tuned", "diffpca_tuned", "leace_tuned", "wiener_tuned", "shrink_tuned",
             "diffpca_oblique_tuned", "diffpca_wiener_tuned"):
    d = paired_delta(items_df, cond, "clean")
    d.insert(0, "contrast", f"{cond} - clean")
    pairs.append(d)
# G4: each cross cell vs BOTH parents (the diffPCA-span parent and the operator-on-mean-span parent).
# The cross "compounds" only if it beats both.
for cross, parents in (("diffpca_oblique", ("diffpca", "leace")),
                       ("diffpca_wiener", ("diffpca", "wiener"))):
    for parent in parents:
        d = paired_delta(items_df, f"{cross}_tuned", f"{parent}_tuned")
        d.insert(0, "contrast", f"{cross}_tuned - {parent}_tuned")
        pairs.append(d)
paired = pd.concat(pairs, ignore_index=True)

# G4 single-point verdict at each arm's dev-argmax — CI-based IUT across both parents (audit #2).
CROSSES = {"diffpca_oblique": ("diffpca", "leace"), "diffpca_wiener": ("diffpca", "wiener")}
tuned_verdict = classify_crosses(paired, CROSSES, mde=MDE)
tuned_verdict.insert(0, "rung", -1)          # -1 = the dev-argmax point, not a matched-dose rung

# ---- matched-dose frontier: H4 (operator vs alg1) + G4 (cross vs both parents) read at each common
# dose rung on TEST with paired CIs (audit #1). This is the read that replaces the dev max-envelope.
H4_ARMS = ("diffpca", "leace", "wiener", "shrink", "diffpca_oblique", "diffpca_wiener")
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

items_df.to_csv(RESULTS_DIR / f"E6_phase2_items_{MODEL_TAG}.csv", index=False)
agg.to_csv(RESULTS_DIR / f"E6_phase2_agg_{MODEL_TAG}.csv", index=False)
paired.to_csv(RESULTS_DIR / f"E6_phase2_paired_{MODEL_TAG}.csv", index=False)
search_log.to_csv(RESULTS_DIR / f"E6_phase2_searchlog_{MODEL_TAG}.csv", index=False)
ladder_df.to_csv(RESULTS_DIR / f"E6_phase2_doseladder_{MODEL_TAG}.csv", index=False)
ladder_paired.to_csv(RESULTS_DIR / f"E6_phase2_ladderpaired_{MODEL_TAG}.csv", index=False)
cross_verdict.to_csv(RESULTS_DIR / f"E6_phase2_crossverdict_{MODEL_TAG}.csv", index=False)
prog(f"=== E6 P2 done | rows {len(items_df)} | conds {sorted(items_df['cond'].unique())} | "
     f"ladder rungs {len(ladder_df)} | verdicts {len(cross_verdict)} ===")
print(agg.to_string(index=False))
print(paired.to_string(index=False))
if not cross_verdict.empty:
    print(cross_verdict.to_string(index=False))
