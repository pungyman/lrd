# E9 · The fidelity–accuracy trade-off grid

**Written 2026-08-21.** Run spec. Why any of it is this way:
[`E9_design_rationale.md`](E9_design_rationale.md). Paper framing:
[`../workshop_paper_thoughts.md`](../workshop_paper_thoughts.md).

Output: per model, per language, a dot plot in (response fidelity, accuracy).

## The dot plot

- **Reference dot** — no intervention, all 250 MGSM problems, same decode path.
- **Six families** = {Alg1, DiffPCA} × {orthogonal projection, LEACE, Wiener}; one colour+marker each.
- **Dots within a family** = the grid below.
- Dashed crosshair at the reference dot. Extends `fig_tradeoff()` in
  [`paper/workshop/figures/make_figs_e8.py`](../../paper/workshop/figures/make_figs_e8.py).

## Grid

Centre = Zhao's schedule: rank 10 (= L − 1), their bands, their published global λ. Vary one
axis, hold the other at centre.

| axis | values | cells (Alg1 / DiffPCA) |
|---|---|---|
| rank | 1, 4, **10** — DiffPCA only: + 32 | 3 / 4 |
| λ, dose-matched per language | 0.5, **1.0**, 1.5, 2.0 × centre dose | 4 / 4 |
| layer band | Zhao's, fixed — *not swept* | 1 / 1 |

- Alg1 rank caps at L − 1 = 10; `r=32` exists for DiffPCA only.
- **6 cells per Alg1 family, 7 per DiffPCA family = 39 arms** + clean.
- Rank and band are global; λ is solved per language (see calib below).
- Factorial variant, if the cluster allows: 12 + 16 per family = **84 arms**. Decide before launch.

Per cell, record: `lambda`, `dose_target`, `dose_measured`,
`lambda_source = "dose_calibrated_from_zhao_global"`. Where an E6 per-language dev selection
exists for an arm, plot it as an extra annotated dot ("our tuned point"), not as the centre.

### One panel, worked

DiffPCA + orthogonal projection, one model, one language: **7 dots.**

| dots | cells |
|---|---|
| 1 | centre — rank 10, λ at 1.0× dose |
| 3 | rank axis — rank 1, 4, 32, at centre λ |
| 3 | λ axis — 0.5×, 1.5×, 2.0× dose, at rank 10 |

Alg1 family on the same panel: **6** (no rank-32 cell). Whole panel: 39 family dots + reference
+ any annotated tuned points. Facet into six mini-panels per language if that is too dense.

## Sizing

39 arms × **all 11 languages** (bn, de, en, es, fr, ja, ru, sw, te, th, zh) × 250 items
≈ **107k generations** + 2.75k clean. On **Qwen2.5-7B**: vLLM ≈ 17–28 GPU-h, hooked HF ≈
140–220 GPU-h. One model only. Factorial variant ≈ 231k generations, 36–58 GPU-h on vLLM.

`te` is **in** here, unlike the E8 tables that dropped it — so E9 is also the check on whether that
exclusion was a truncated-context artifact (open.md Q1). Keep `max_model_len` ≥ 8192 and watch its
truncation rate; if te is floored for real, drop it at analysis time, not at generation time.

**Cut order:**

| step | languages / arms | generations |
|---|---|---|
| full | 11 langs × 39 arms | 107k |
| −5 high-resource (keep en, de, ru, bn, sw, th) | 6 × 39 | 58.5k |
| −de, ru (keep en, bn, sw, th) | 4 × 39 | 39k |
| −λ=1.5 rung | 4 × 33 | 33k |
| −rank 32 | 4 × 30 | 30k |

Never cut items. **Stage order:** 6 centre points → λ axis → rank axis, all languages at each
stage, so every stage is a complete figure.

## Runs

| id | what | model(s) | status |
|---|---|---|---|
| C3 | prompt control — clean / en-CoT / en-translated, no intervention | Qwen2.5-3B | **running on Prajna** |
| C3 | same | Qwen2.5-7B + 2 more non-thinking | queued after 3B lands |
| extract | rebuild the `n=7500` cache + bases on Prajna | Qwen2.5-7B | prerequisite for E9 |
| calib | per-language dose→λ solve off the cache (CPU, no generation) | Qwen2.5-7B | prerequisite for E9 |
| E9 | the grid above | Qwen2.5-7B | to write |
| A1 | tuned-point dots (already generated, n=125) | all 6 | on disk |

Extra models are **non-thinking only**. Candidates for "2 more": gemma-2-2b (the mirror case) and
Llama-3.1-8B or Mistral-7B (both already have A1 arms).

## To write

- `scripts/e9_tradeoff_grid.py` — the sweep; reuses `build_layer_subspaces` and the three
  operators; emits per-item CSVs shaped like `results/E8/items/<model>__<arm>.csv`.
- `scripts/e9_dose_calibrate.py` — the dose→λ solve, CPU, off the cache.
- Per-language faceting in `fig_tradeoff()` (currently pools languages per panel).
- `engine` column on all new artifacts (open.md Q1).
