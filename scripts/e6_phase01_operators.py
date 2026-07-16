"""E6 Phase 0/1 runner (docs/experiments/E6_planb_operators.md): cache-only, CPU, no model.

Per model: P0 — ANOVA variance split per layer (raw + unit-rows), language SNR spectra over the
intervention band, massive-coordinate loadings and pivot convergence of every candidate at the
rho trough; P1 — the probe frontier at the trough (E4-P2 protocol: operators fit on the TRAIN
problem half, probes leave-problems-out CV over the TEST half only), for
{alg1, diffpca, leace, wiener, shrink} at lam=1 plus the raw baseline and a shuffled-label floor.

Artifacts (model-stamped, like E3/E4/E5):
    results/E6_phase0_anova_<model>.csv     layer x variance fractions (raw + unit rows)
    results/E6_phase0_snr_<model>.csv       band layer x direction: SNR + implied Wiener lam
    results/E6_phase0_massive_<model>.csv   condition x massive-coordinate loading (trough)
    results/E6_phase0_pivot_<model>.csv     condition x normalized dist-to-en (trough, test)
    results/E6_phase1_frontier_<model>.csv  condition x (lang/content probe, edit size, ...)

Usage:
    python scripts/e6_phase01_operators.py                     # all three cached models
    python scripts/e6_phase01_operators.py --models Qwen/Qwen2.5-1.5B-Instruct --sensitivity
"""
import sys, pathlib, argparse, time
_root = next(p for p in [pathlib.Path.cwd(), *pathlib.Path.cwd().parents]
             if (p / "src" / "config.py").exists())
sys.path.insert(0, str(_root / "src"))

import numpy as np
import pandas as pd
import scipy.linalg
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from config import Config, set_seeds
from extract import load_or_extract_acts, load_acts_meta
from candidates import build_candidate_subspaces, layer_slice, pooled_long_form
from geometry import split_problems
from operators import (leace_edit, projection_edit, uniform_shrink_edit, wdiffpca_edit,
                       wiener_edit)
from probe import residualize_problem
from tuning import trough_layer

MODELS = ("Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-3B-Instruct", "Qwen/Qwen2.5-7B-Instruct")
SEED = 0
RESULTS = _root / "results"


def log(*a):
    print(*a, flush=True)


# --- P0 pieces -----------------------------------------------------------------------------------

def anova_fracs(X, lang_idx, prob_idx):
    """Balanced two-way variance split; returns (f_content, f_language, f_resid)."""
    Xc = X - X.mean(axis=0)
    L, n = int(lang_idx.max()) + 1, int(prob_idx.max()) + 1
    m_lang = np.stack([Xc[lang_idx == l].mean(axis=0) for l in range(L)])
    m_prob = np.stack([Xc[prob_idx == p].mean(axis=0) for p in range(n)])
    ss_tot = (Xc ** 2).sum()
    ss_lang = n * (m_lang ** 2).sum()
    ss_prob = L * (m_prob ** 2).sum()
    return ss_prob / ss_tot, ss_lang / ss_tot, (ss_tot - ss_lang - ss_prob) / ss_tot


def snr_spectrum(X, lang_idx, shrink=0.1, k=12):
    """Top-k generalized eigenvalues of (S_between, S_within) — per-direction language SNR."""
    mu = X.mean(axis=0)
    L = int(lang_idx.max()) + 1
    m = np.stack([X[lang_idx == l].mean(axis=0) for l in range(L)]) - mu
    S_b = m.T @ m * (X.shape[0] / L)
    d = X.shape[1]
    S_w = np.zeros((d, d))
    for l in range(L):
        Z = X[lang_idx == l]
        Z = Z - Z.mean(axis=0)
        S_w += Z.T @ Z
    S_w = (1 - shrink) * S_w + shrink * (np.trace(S_w) / d) * np.eye(d)
    evals = scipy.linalg.eigh(S_b, S_w, eigvals_only=True)
    return np.sort(evals)[::-1][:k]


def massive_loading(edit, top, d):
    """Fraction of the edit operator's per-input-coordinate energy on the `top` coordinates.

    For the factored linear part E = diag + U V^T (+ dense), column j's energy is ||E[:, j]||^2;
    computed without materializing E except in the dense case.
    """
    col = np.zeros(d)
    if edit.diag is not None:
        col += edit.diag.numpy().astype(np.float64) ** 2
    if edit.U is not None:
        U = edit.U.numpy().astype(np.float64)
        V = edit.V.numpy().astype(np.float64)
        G = U.T @ U
        col += np.einsum("jr,rs,js->j", V, G, V)
    if edit.dense is not None:
        col += (edit.dense.numpy().astype(np.float64) ** 2).sum(axis=0)
    tot = col.sum()
    return float(col[top].sum() / tot) if tot > 0 else float("nan")


# --- P1 pieces -----------------------------------------------------------------------------------

def cv_probe(X, y, groups, n_splits=3, max_iter=1500):
    """Leave-problems-out CV probe accuracy; returns (mean, sd)."""
    gkf = GroupKFold(n_splits=n_splits)
    accs = [float(LogisticRegression(max_iter=max_iter).fit(X[tr], y[tr]).score(X[te], y[te]))
            for tr, te in gkf.split(X, y, groups=groups)]
    return float(np.mean(accs)), float(np.std(accs))


def shuffled_floor(X, y, groups, n_perms=3, seed=SEED, **kw):
    rng = np.random.default_rng(seed)
    return float(np.mean([cv_probe(X, rng.permutation(y), groups, **kw)[0]
                          for _ in range(n_perms)]))


def mean_removal(X_by_lang_before, X_by_lang_after):
    """1 - (post-edit language-mean spread energy / pre-edit) on the given rows."""
    def spread(d):
        means = np.stack([v.mean(axis=0) for v in d.values()])
        return ((means - means.mean(axis=0)) ** 2).sum()
    s0 = spread(X_by_lang_before)
    return float(1.0 - spread(X_by_lang_after) / s0) if s0 > 0 else float("nan")


# --- main ----------------------------------------------------------------------------------------

def run_model(model_name: str, band_half: int, sensitivity: bool):
    t0 = time.time()
    # n=512 is DELIBERATE: this is the cheap G1 promotion screen, not a reported delta — E7 §2 calls
    # the screen-vs-eval asymmetry explicit ("not a leak"), while P3/P4 fit the full n=7500. It is NOT
    # a stale hardcode, so do not "fix" it to E5_N_SAMPLES to match the sibling
    # e6_phase2_behavioral.py:82 — that script is the EVAL, this one is the SCREEN. (e5_scaleout.py's
    # comment claiming both read E5_N_SAMPLES is the thing that's wrong.) Cost, if tempted: n=7500
    # pushes 14.6x the rows through every estimator and through a 3-fold 11-class LogisticRegression,
    # and anova_fracs' per-problem loop is superlinear (measured: 14.6x n -> 38x time) — it would make
    # the screen cost more than the eval it screens for, at the END of every lane (P2 runs last).
    # The n=512 cache comes from cfg.acts_repo on HF (NOT the S3 n=7500 pull); run_e7_multigpu.sh
    # pre-stages it serially before dispatch, because load_or_extract_acts(device="cpu") below would
    # otherwise silently re-extract ON CPU — effectively a hang — if that download ever misses.
    cfg = Config(model_name=model_name, n_samples=512)
    tag = model_name.split("/")[-1]
    log(f"\n=== {tag} ===")
    acts = load_or_extract_acts(cfg, device="cpu")
    langs = list(cfg.langs)
    n_layers = acts[langs[0]].shape[1]
    trough = trough_layer(tag, n_layers)
    meta = load_acts_meta(cfg)
    types = np.asarray([lab["type"] for lab in meta["labels"]])

    # ---- P0: ANOVA per layer (raw + unit rows)
    rows = []
    for layer in range(n_layers):
        X_t, lang_t, prob_t = pooled_long_form(layer_slice(acts, layer))
        X = X_t.numpy().astype(np.float64)
        lang_idx, prob_idx = lang_t.numpy(), prob_t.numpy()
        fc, fl, fr = anova_fracs(X, lang_idx, prob_idx)
        Xc = X - X.mean(axis=0)
        Xu = Xc / np.maximum(np.linalg.norm(Xc, axis=1, keepdims=True), 1e-12)
        fcu, flu, fru = anova_fracs(Xu, lang_idx, prob_idx)
        rows.append(dict(layer=layer, f_content=fc, f_language=fl, f_resid=fr,
                         f_content_unit=fcu, f_language_unit=flu, f_resid_unit=fru))
    pd.DataFrame(rows).to_csv(RESULTS / f"E6_phase0_anova_{tag}.csv", index=False)
    log(f"[P0 anova] {n_layers} layers done ({time.time()-t0:.0f}s)")

    # ---- shared per-trough setup (train/test discipline)
    n = cfg.n_samples
    train_p, test_p = split_problems(n, frac=0.5, seed=SEED)
    train_p, test_p = np.asarray(train_p), np.asarray(test_p)
    train_t = torch.as_tensor(np.isin(np.arange(n), train_p))
    sl = layer_slice(acts, trough)
    sl_train = {l: a[train_t] for l, a in sl.items()}

    # ---- P0: SNR spectra over the band
    rows = []
    for layer in range(max(0, trough - band_half), min(n_layers, trough + band_half + 1)):
        sll = layer_slice(acts, layer)
        X_t, lang_t, _ = pooled_long_form({l: a[train_t] for l, a in sll.items()})
        snr = snr_spectrum(X_t.numpy().astype(np.float64), lang_t.numpy())
        rows += [dict(layer=layer, k=i + 1, snr=float(s), wiener_lam=float(s / (1 + s)))
                 for i, s in enumerate(snr)]
    pd.DataFrame(rows).to_csv(RESULTS / f"E6_phase0_snr_{tag}.csv", index=False)
    log(f"[P0 snr] band done ({time.time()-t0:.0f}s)")

    # ---- conditions at the trough (all fit on TRAIN problems only)
    subs, _ = build_candidate_subspaces(sl_train, cfg.rank, seed=SEED,
                                        include=("alg1", "diffpca"))
    conditions = {
        "alg1": projection_edit(subs["alg1"]),
        "diffpca": projection_edit(subs["diffpca"]),
        "leace": leace_edit(sl_train),
        "wiener": wiener_edit(sl_train),
        # matrix-completion cells: instance target under the better operators (screen-only)
        "wdiffpca": wdiffpca_edit(sl_train),
        "wiener_inst": wiener_edit(sl_train, sigma_g="instance"),
        "shrink": uniform_shrink_edit(sl_train),
    }
    if sensitivity:
        for s in (0.03, 0.3):
            conditions[f"leace_s{s}"] = leace_edit(sl_train, shrink=s)

    # ---- P0: massive loadings + pivot convergence (trough, test rows)
    X_t, lang_t, prob_t = pooled_long_form(sl)
    X = X_t.numpy().astype(np.float64)
    lang_idx, prob_idx = lang_t.numpy(), prob_t.numpy()
    te_mask = np.isin(prob_idx, test_p)
    med = np.median(np.abs(X), axis=0)
    top = np.argsort(med)[::-1][:5]
    d = X.shape[1]
    mrows = [dict(condition=name, top_coords=str(top.tolist()),
                  ratio_to_median=float(med[top].max() / np.median(med)),
                  loading=massive_loading(edit, top, d))
             for name, edit in conditions.items()]
    pd.DataFrame(mrows).to_csv(RESULTS / f"E6_phase0_massive_{tag}.csv", index=False)

    en = langs.index("en")
    def pivot_stat(Xa):
        spread = np.sqrt(((Xa - Xa.mean(axis=0)) ** 2).sum(axis=1).mean())
        ds = [np.sqrt(((Xa[(lang_idx == l) & te_mask] - Xa[(lang_idx == en) & te_mask]) ** 2
                       ).sum(axis=1)).mean() / spread
              for l in range(len(langs)) if l != en]
        return float(np.mean(ds))
    prows = [dict(condition="raw", dist_to_en=pivot_stat(X))]
    for name, edit in conditions.items():
        Xe = edit.apply(torch.tensor(X, dtype=torch.float32)).numpy().astype(np.float64)
        prows.append(dict(condition=name, dist_to_en=pivot_stat(Xe)))
    pd.DataFrame(prows).to_csv(RESULTS / f"E6_phase0_pivot_{tag}.csv", index=False)
    log(f"[P0 massive+pivot] done ({time.time()-t0:.0f}s)")

    # ---- P1: probe frontier at the trough — TEST problems only, leave-problems-out CV
    Xte = X[te_mask]
    yl, yc, gte = lang_idx[te_mask], types[prob_idx[te_mask]], prob_idx[te_mask]
    mu_train = X[~te_mask].mean(axis=0)
    base_energy = ((Xte - mu_train) ** 2).sum()
    by_lang_before = {l: Xte[yl == i] for i, l in enumerate(langs)}

    frows = []
    la, ls = cv_probe(Xte, yl, gte)
    ca, cs = cv_probe(Xte, yc, gte)
    frows.append(dict(condition="raw", lam=0.0, lang_acc=la, lang_sd=ls, content_acc=ca,
                      content_sd=cs, edit_size=0.0, mean_removal=0.0))
    log(f"[P1] raw: lang {la:.3f} content {ca:.3f} ({time.time()-t0:.0f}s)")
    for name, edit in conditions.items():
        Xe = edit.apply(torch.tensor(Xte, dtype=torch.float32)).numpy().astype(np.float64)
        la, ls = cv_probe(Xe, yl, gte)
        ca, cs = cv_probe(Xe, yc, gte)
        by_lang_after = {l: Xe[yl == i] for i, l in enumerate(langs)}
        frows.append(dict(condition=name, lam=1.0, lang_acc=la, lang_sd=ls, content_acc=ca,
                          content_sd=cs,
                          edit_size=float(((Xe - Xte) ** 2).sum() / base_energy),
                          mean_removal=mean_removal(by_lang_before, by_lang_after)))
        log(f"[P1] {name}: lang {la:.3f} content {ca:.3f} "
            f"edit {frows[-1]['edit_size']:.4f} ({time.time()-t0:.0f}s)")
    floor = shuffled_floor(Xte, yl, gte)
    frows.append(dict(condition="floor", lam=float("nan"), lang_acc=floor, lang_sd=float("nan"),
                      content_acc=float("nan"), content_sd=float("nan"),
                      edit_size=float("nan"), mean_removal=float("nan")))
    df = pd.DataFrame(frows)
    df.insert(0, "layer", trough)
    df.to_csv(RESULTS / f"E6_phase1_frontier_{tag}.csv", index=False)
    log(f"[P1 frontier] written ({time.time()-t0:.0f}s)\n{df.to_string(index=False)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=list(MODELS))
    ap.add_argument("--band-half", type=int, default=4, help="SNR band half-width around trough")
    ap.add_argument("--sensitivity", action="store_true",
                    help="add leace shrink-sensitivity conditions (P1)")
    args = ap.parse_args()
    set_seeds(SEED)
    for m in args.models:
        run_model(m, band_half=args.band_half, sensitivity=args.sensitivity)
