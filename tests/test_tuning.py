"""Unit tests for the lever-2 λ-schedule search (pure/stubbed; no model, no data)."""
import pandas as pd
import torch

from tuning import (
    coordinate_search,
    make_schedule,
    paper_fixed_schedule,
    place_bands,
    rank_sweep,
    trough_layer,
)


def _orthonormal(d, r, seed=0):
    g = torch.Generator().manual_seed(seed)
    Q, _ = torch.linalg.qr(torch.randn(d, r, generator=g))
    return Q[:, :r]


# --- make_schedule -----------------------------------------------------------------------------

def test_make_schedule_signs_and_coverage():
    sched = make_schedule(mid_start=4, mid_end=8, lam_mid=0.3,
                          high_end=12, lam_high=-0.2, n_layers=16)
    assert set(range(4, 8)) <= set(sched) and all(sched[l] == 0.3 for l in range(4, 8))
    assert set(range(8, 12)) <= set(sched) and all(sched[l] == -0.2 for l in range(8, 12))
    assert all(l not in sched for l in range(0, 4))       # below the mid band: untouched
    assert all(l not in sched for l in range(12, 16))     # above the high band: untouched


def test_make_schedule_ablate_only_drops_high_band():
    sched = make_schedule(4, 8, 0.3, 12, 0.0, n_layers=16)  # lam_high=0
    assert set(sched) == set(range(4, 8))                   # only the mid band survives


def test_make_schedule_clamps_to_layer_range():
    sched = make_schedule(-3, 4, 0.5, 40, -0.1, n_layers=8)
    assert min(sched) >= 0 and max(sched) < 8


# --- place_bands / trough_layer ----------------------------------------------------------------

def test_place_bands_centered_on_trough_and_in_range():
    n_layers = 28
    trough = 18
    mid_start, mid_end, high_end = place_bands(trough, n_layers)
    assert 0 <= mid_start < trough < mid_end <= high_end == n_layers
    # the trough sits inside the ablate band
    assert mid_start <= trough < mid_end


def test_place_bands_half_width_override():
    mid_start, mid_end, high_end = place_bands(10, 20, half_width=3)
    assert (mid_start, mid_end, high_end) == (7, 13, 20)


def test_trough_layer_known_and_fallback():
    assert trough_layer("Qwen2.5-1.5B-Instruct", 28) == 16
    assert trough_layer("Unlisted-Model", 30) == round(0.6 * 30)


# --- paper_fixed_schedule ----------------------------------------------------------------------

def test_paper_fixed_schedule_two_signed_bands():
    sched = paper_fixed_schedule(28)
    assert any(v > 0 for v in sched.values()) and any(v < 0 for v in sched.values())
    assert all(0 <= l < 28 for l in sched)
    # on the reference depth the bands land on the paper's layers
    assert sched[15] == 0.3 and sched[25] == -0.3


# --- coordinate_search (stubbed run_eval; toy scorer) ------------------------------------------

def _recover_lam(hook_fn, M):
    """Recover the λ a hook applies: ablate((1-... )) on the first basis vector row of M."""
    d = M.shape[0]
    h = M[:, 0].view(1, 1, d).expand(1, 2, d).contiguous()   # seq=2 -> prefill branch
    out = hook_fn(h)
    return 1.0 - float(out[0, 0] @ M[:, 0])                   # out row = (1-λ)·M[:,0]


def _toy_eval_factory(subspaces, target_mid, target_high):
    """A stub `run_eval`: accuracy is a tent peaked at (target_mid, target_high), read back from
    the λ the hooks actually apply — so the search's argmax is fully determined and checkable."""
    def stub(model, tok, items, *, hooks=None, mask_holder=None, device=None,
             model_name=None, **kw):
        lams = {l: _recover_lam(fn, subspaces[l]) for l, fn in hooks.items()}
        pos = [v for v in lams.values() if v > 1e-9]
        neg = [v for v in lams.values() if v < -1e-9]
        lam_mid = max(pos) if pos else 0.0
        lam_high = min(neg) if neg else 0.0
        acc = 1.0 - 0.5 * abs(lam_mid - target_mid) - 0.5 * abs(lam_high - target_high)
        return pd.DataFrame([{"model": "stub", "task": "mgsm", "lang": "en", "correct": acc}])
    return stub


def test_coordinate_search_picks_argmax_on_toy_scorer():
    d, r, n_layers = 16, 4, 28
    subspaces = {l: _orthonormal(d, r, seed=l) for l in range(n_layers)}
    target_mid, target_high = 0.4, -0.2            # both inside the default grids
    stub = _toy_eval_factory(subspaces, target_mid, target_high)

    spec, log = coordinate_search(
        model=None, tok=None, dev_items=[object()], subspaces=subspaces, n_layers=n_layers,
        model_tag="Qwen2.5-7B-Instruct", eval_fn=stub,
    )
    # frozen spec's mid band is +0.4, high band is -0.2 (the toy targets)
    mid_vals = {v for v in spec.lam.values() if v > 0}
    high_vals = {v for v in spec.lam.values() if v < 0}
    assert mid_vals == {0.4}
    assert high_vals == {-0.2}
    # log has both sweep phases and its argmax rows match
    assert set(log["step"]) == {"lam_mid", "lam_high"}
    best_mid_row = log[log["step"] == "lam_mid"].sort_values("acc").iloc[-1]
    assert best_mid_row["lam_mid"] == 0.4


def test_coordinate_search_ablate_only_when_reinject_never_helps():
    """If negative λ_high only ever hurts, the search keeps λ_high = 0 (ablate-only)."""
    d, r, n_layers = 16, 4, 28
    subspaces = {l: _orthonormal(d, r, seed=l) for l in range(n_layers)}
    stub = _toy_eval_factory(subspaces, target_mid=0.3, target_high=0.0)
    spec, _ = coordinate_search(
        model=None, tok=None, dev_items=[object()], subspaces=subspaces, n_layers=n_layers,
        model_tag="Qwen2.5-7B-Instruct", eval_fn=stub,
    )
    assert all(v > 0 for v in spec.lam.values())    # no re-injection band


# --- rank_sweep (stubbed run_eval; toy build_fn) -----------------------------------------------

def test_rank_sweep_argmax_full_curve_and_frozen_lam():
    d, n_layers = 16, 28
    ranks = (10, 15, 20, 30)
    target_rank = 20
    lam = make_schedule(6, 10, 0.3, n_layers, -0.2, n_layers=n_layers)

    # `current` publishes the rank being scored + its subspaces so the stub can read them back
    current: dict = {}

    def build_fn(r):
        subs = {l: _orthonormal(d, r, seed=1000 * r + l) for l in range(n_layers)}
        current["rank"], current["subspaces"] = r, subs
        return subs

    seen_lams = []

    def stub(model, tok, items, *, hooks=None, mask_holder=None, device=None,
             model_name=None, **kw):
        lams = {l: _recover_lam(fn, current["subspaces"][l]) for l, fn in hooks.items()}
        seen_lams.append(lams)
        acc = 1.0 - 0.01 * abs(current["rank"] - target_rank)   # tent peaked at target_rank
        return pd.DataFrame([{"model": "stub", "task": "mgsm", "lang": "en",
                              "correct": acc, "output_lang": "en"}])

    best_rank, curve = rank_sweep(
        model=None, tok=None, dev_items=[object()], build_fn=build_fn, lam=lam,
        n_layers=n_layers, ranks=ranks, eval_fn=stub,
    )
    assert best_rank == target_rank
    assert list(curve["rank"]) == list(ranks)            # full curve kept, never collapsed
    assert set(curve.columns) >= {"rank", "acc", "fidelity"}
    # λ was frozen across every rank (same schedule recovered each call)
    for lams in seen_lams:
        pos = {round(v, 6) for v in lams.values() if v > 1e-9}
        neg = {round(v, 6) for v in lams.values() if v < -1e-9}
        assert pos == {0.3} and neg == {-0.2}
