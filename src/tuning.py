"""E5 lever-2 search: the per-layer λ schedule, geometry-seeded and dev-tuned.

Implements [hyperparameter_search.md](../docs/experiments/hyperparameter_search.md) lever 2 — the
two-band, four-number λ schedule (mid-ablate `λ>0`, high-reinject `λ≤0`) and a coordinate/greedy
search over it on the **dev** split only (the data-role discipline of E5 §2). Everything here is
subspace-agnostic: it takes a `{layer -> M_s}` dict, so P3 reuses it unchanged for DiffPCA.

Band *placement* is seeded from each model's E3 mid-network ρ trough (`TROUGH_LAYER`), not guessed
— turning the paper's fixed layer indices into a per-model, geometry-informed choice. The paper's
own fixed schedule is exposed as `paper_fixed_schedule` so "our geometry-placed schedule beats the
fixed one" (H4) is a measurable claim.
"""
from __future__ import annotations

import pandas as pd

from intervene import InterventionSpec, MaskHolder, build_layer_hooks

# E3 mid-network ρ troughs (docs/experiments/E3_results.md, H2): the layer where language and
# content are maximally entangled — the ablate band is centered here. Models not listed fall back
# to ~0.6·n_layers (the ~60–70% relative depth the trough sits at across the ladder).
TROUGH_LAYER: dict[str, int] = {
    "Qwen2.5-1.5B-Instruct": 16,
    "Qwen2.5-3B-Instruct": 25,
    "Qwen2.5-7B-Instruct": 18,
}

# Strength grids (hyperparameter_search.md lever 2, paper-adjacent). λ_mid>0 ablates; λ_high≤0
# re-injects (λ_high=0 is the ablate-only ablation of the re-injection idea itself).
LAM_MID_GRID: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5)
LAM_HIGH_GRID: tuple[float, ...] = (0.0, -0.1, -0.2, -0.3)

# Rank grid for lever 1 / H5 (hyperparameter_search.md): the accuracy-vs-rank curve is swept over
# these ranks at a frozen λ schedule. r=10 (=cfg.rank, the Alg1/`none` structural cap) is the
# rank-matched head-to-head operating point; larger ranks probe whether DiffPCA's extra dimensions
# buy accuracy (the E5 §7 rank-parity control keeps the full curve, never just r*).
RANK_GRID: tuple[int, ...] = (10, 15, 20, 30, 50, 100)

# The paper's `r1-7b_mgsm.sh` reference schedule on a 28-layer model: ablate layers 10–19 @0.3,
# re-inject layers 20–27 @−0.3. `paper_fixed_schedule` scales these fractions to any depth.
_PAPER_REF_LAYERS = 28
_PAPER_MID = (10, 20)          # [start, end) -> layers 10..19 ablate
_PAPER_HIGH_START = 20         # [20, n_layers) -> reinject to the head
_PAPER_LAM_MID = 0.3
_PAPER_LAM_HIGH = -0.3


def trough_layer(model_tag: str, n_layers: int) -> int:
    """This model's E3 ρ trough (band seed); ~0.6·n_layers fallback for unlisted models."""
    return TROUGH_LAYER.get(model_tag, round(0.6 * n_layers))


def make_schedule(
    mid_start: int, mid_end: int, lam_mid: float, high_end: int, lam_high: float, n_layers: int
) -> dict[int, float]:
    """Two-band per-layer λ map: `lam_mid` on `[mid_start, mid_end)`, `lam_high` on
    `[mid_end, high_end)`.

    The four-number parameterization of hyperparameter_search.md lever 2 (the high band starts
    where the mid band ends). Layers are clamped to `[0, n_layers)`; entries whose λ is exactly 0
    are dropped, so an ablate-only sweep (`lam_high=0`) yields a mid-band-only schedule.
    """
    sched: dict[int, float] = {}
    for layer in range(max(0, mid_start), min(n_layers, mid_end)):
        if lam_mid != 0.0:
            sched[layer] = lam_mid
    for layer in range(max(0, mid_end), min(n_layers, high_end)):
        if lam_high != 0.0:
            sched[layer] = lam_high
    return sched


def place_bands(trough: int, n_layers: int, *, half_width: int | None = None) -> tuple[int, int, int]:
    """`(mid_start, mid_end, high_end)`: an ablate band centered on `trough`, re-inject above it
    to `L_max`.

    `half_width` defaults to ~0.15·n_layers (≈4 layers for a 28-layer model), matching the paper's
    ~10-layer ablate band. All three edges are clamped to `[0, n_layers]`.
    """
    if half_width is None:
        half_width = max(2, round(0.15 * n_layers))
    mid_start = max(0, trough - half_width)
    mid_end = min(n_layers, trough + half_width)
    high_end = n_layers
    return mid_start, mid_end, high_end


def paper_fixed_schedule(n_layers: int) -> dict[int, float]:
    """The paper's fixed `r1-7b_mgsm.sh` λ schedule, scaled by fraction to `n_layers` (H4 baseline).

    Ablate ~layers 10–19 @+0.3, re-inject ~20–27 @−0.3 on the 28-layer reference; the layer
    fractions are rescaled so the labeled baseline is comparable across the model ladder.
    """
    f = n_layers / _PAPER_REF_LAYERS
    mid_start = round(_PAPER_MID[0] * f)
    mid_end = round(_PAPER_MID[1] * f)
    high_end = n_layers
    return make_schedule(mid_start, mid_end, _PAPER_LAM_MID, high_end, _PAPER_LAM_HIGH, n_layers)


def _fidelity(df: pd.DataFrame) -> float:
    """Fraction of generative rows whose detected output language matches the item language.

    The E5 §7 fidelity guardrail: a good λ_high keeps accuracy *and* output language, so the search
    doesn't buy accuracy by collapsing output language. NaN when there are no generative rows
    (likelihood-only dev sets have empty `output_lang`).
    """
    if "output_lang" not in df.columns:
        return float("nan")
    gen = df[df["output_lang"].astype(str) != ""]
    if len(gen) == 0:
        return float("nan")
    return float((gen["output_lang"] == gen["lang"]).mean())


def _score_schedule(eval_fn, model, tok, dev_items, subspaces, lam, *, scope, device,
                    model_name) -> tuple[InterventionSpec, float, float]:
    spec = InterventionSpec(subspaces=subspaces, lam=lam, scope=scope)
    mh = MaskHolder(scope=scope)
    hooks = build_layer_hooks(spec, mask_holder=mh)
    df = eval_fn(model, tok, dev_items, hooks=hooks, mask_holder=mh,
                 device=device, model_name=model_name)
    acc = float(df["correct"].astype(float).mean())
    return spec, acc, _fidelity(df)


def coordinate_search(
    model, tok, dev_items, subspaces: dict[int, "object"], n_layers: int, *,
    model_tag: str, grids: dict | None = None, scope: str = "prompt_only",
    device=None, model_name: str | None = None, half_width: int | None = None, eval_fn=None,
) -> tuple[InterventionSpec, pd.DataFrame]:
    """Coordinate/greedy λ search on the **dev** split; returns `(frozen spec*, per-step log)`.

    Two passes (hyperparameter_search.md lever 2): (i) fix bands from this model's ρ trough and
    sweep `λ_mid` ablate-only (`λ_high=0`); (ii) fix the best `λ_mid` and sweep `λ_high`. Each
    candidate is scored by mean dev accuracy via `run_eval`; output-language fidelity is logged
    alongside so accuracy isn't bought by output-language collapse (E5 §7). Touches dev only —
    `subspaces` is built on parallel MATH (E5 §2 data roles).

    `eval_fn` defaults to `evaluate.run_eval` (injectable for tests). `grids` may override
    `{"lam_mid": [...], "lam_high": [...]}`.
    """
    if eval_fn is None:
        from evaluate import run_eval as eval_fn  # local import: keep tuning import-light + stubbable
    grids = grids or {}
    lam_mid_grid = tuple(grids.get("lam_mid", LAM_MID_GRID))
    lam_high_grid = tuple(grids.get("lam_high", LAM_HIGH_GRID))

    trough = trough_layer(model_tag, n_layers)
    mid_start, mid_end, high_end = place_bands(trough, n_layers, half_width=half_width)
    log: list[dict] = []

    def _eval(lam):
        return _score_schedule(eval_fn, model, tok, dev_items, subspaces, lam,
                               scope=scope, device=device, model_name=model_name)

    # (i) ablate-only λ_mid sweep
    best_mid, best_mid_acc = lam_mid_grid[0], float("-inf")
    for lam_mid in lam_mid_grid:
        lam = make_schedule(mid_start, mid_end, lam_mid, high_end, 0.0, n_layers)
        _, acc, fid = _eval(lam)
        log.append({"step": "lam_mid", "lam_mid": lam_mid, "lam_high": 0.0,
                    "acc": acc, "fidelity": fid})
        if acc > best_mid_acc:
            best_mid_acc, best_mid = acc, lam_mid

    # (ii) λ_high (re-injection) sweep at the best λ_mid
    best_high, best_high_acc = 0.0, float("-inf")
    for lam_high in lam_high_grid:
        lam = make_schedule(mid_start, mid_end, best_mid, high_end, lam_high, n_layers)
        _, acc, fid = _eval(lam)
        log.append({"step": "lam_high", "lam_mid": best_mid, "lam_high": lam_high,
                    "acc": acc, "fidelity": fid})
        if acc > best_high_acc:
            best_high_acc, best_high = acc, lam_high

    final_lam = make_schedule(mid_start, mid_end, best_mid, high_end, best_high, n_layers)
    spec = InterventionSpec(subspaces=subspaces, lam=final_lam, scope=scope)
    log_df = pd.DataFrame(log)
    log_df.attrs["bands"] = {"trough": trough, "mid_start": mid_start, "mid_end": mid_end,
                             "high_end": high_end, "lam_mid": best_mid, "lam_high": best_high}
    return spec, log_df


def rank_sweep(
    model, tok, dev_items, build_fn, lam: dict[int, float], n_layers: int, *,
    ranks=RANK_GRID, scope: str = "prompt_only", device=None,
    model_name: str | None = None, eval_fn=None,
) -> tuple[int, pd.DataFrame]:
    """Accuracy-vs-rank curve on the **dev** split at a frozen λ schedule; returns
    `(best_rank, curve_df)`.

    Lever 1 / H5 (hyperparameter_search.md): the λ schedule is layer-based and subspace-agnostic,
    so a single frozen `lam` (the r=10 λ\\*) is reused across every rank and the sweep is a clean
    `argmax_dev acc(rank | λ*)`. `build_fn(rank) -> {layer: M_s}` is injected (the notebook passes a
    `build_layer_subspaces(...)` closure), keeping this import-light and stubbable; `eval_fn`
    defaults to `evaluate.run_eval`.

    For each `r`: score `InterventionSpec(build_fn(r), lam, scope)` on dev via the same
    `_score_schedule` path as `coordinate_search`, logging `{rank, acc, fidelity}`. The **full**
    curve is always returned (never collapsed to just `best_rank`), per the E5 §7 rank-parity
    control.
    """
    if eval_fn is None:
        from evaluate import run_eval as eval_fn  # local import: keep tuning import-light + stubbable
    curve: list[dict] = []
    best_rank, best_acc = None, float("-inf")
    for r in ranks:
        subspaces = build_fn(r)
        _, acc, fid = _score_schedule(eval_fn, model, tok, dev_items, subspaces, lam,
                                      scope=scope, device=device, model_name=model_name)
        curve.append({"rank": int(r), "acc": acc, "fidelity": fid})
        if acc > best_acc:
            best_acc, best_rank = acc, int(r)
    return best_rank, pd.DataFrame(curve)
