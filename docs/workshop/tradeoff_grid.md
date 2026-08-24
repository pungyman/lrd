# The fidelity–accuracy trade-off grid

**Written 2026-08-21.** Run spec. Why any of it is this way:
[`design_rationale.md`](design_rationale.md). Paper framing:
[`paper_thoughts.md`](paper_thoughts.md).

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
| --- | --- | --- |
| rank | 1, 4, **10** — DiffPCA only: + 32 | 3 / 4 |
| λ, dose-matched per language | 0.5, **1.0**, 1.5, 2.0 × centre dose | 4 / 4 |
| layer band | Zhao's, fixed — *not swept* | 1 / 1 |

- Alg1 rank caps at L − 1 = 10; `r=32` exists for DiffPCA only.
- **Alg1 × Wiener has no rank axis at all.** `operators.wiener_edit(sigma_g="means")` never reads
  its `rank` argument: the gain is `Σ_g = FFᵀ` with `F = Δ/√L`, and `Δ` is `(d, L)` by construction,
  so the edit is pinned at rank L − 1. Its `r=1` / `r=4` cells would be byte-identical
  re-generations of that family's centre, plotted as a rank plateau that is really one point
  measured three times. `operators.family_cell_absent` refuses them.
- **6 cells for Alg1 × {proj, LEACE}, 4 for Alg1 × Wiener, 7 per DiffPCA family — 37 arms plus
  clean.** (The spec first estimated 39; the two dropped cells are the Alg1 × Wiener rank cells.)
- Rank and band are global; λ is solved per language (see calib below).
- Factorial variant, if the cluster allows: 12 + 16 per family = **84 arms**. Decided: **cross**.

**The dose solve, settled.** This doc and `design_rationale.md` wanted two things that cannot both
hold at the centre — an untouched published anchor, and rungs meaning the same *absolute* edit size
in bn as in de — because `dose(αλ) = α²·dose(λ)` makes a per-language-relative solve collapse to
`α = √k`, i.e. one λ everywhere. Resolution (**hybrid anchored centre**):

- **Centre rung** = Zhao's global λ verbatim in every language. `lambda_source =
  "zhao_global_fixed"`. Its dose still differs per language; that difference is the motivation.
- **Rungs 0.5 / 1.5 / 2.0** target one absolute dose each — the rung multiple of the cross-language
  anchor (geometric mean over the 11 languages of the centre dose at rank L−1). λ genuinely varies
  per language there. `lambda_source = "dose_calibrated_from_zhao_global"`.
- A cell whose `α` hits the `[0.3, 3.0]` clamp did **not** reach its target: it is recorded as
  `..._clamped` and ringed in the figure. On the n=512 pilot only `diffpca × wiener` on `bn`
  clamped — that family's centre dose spans **13.7×** across languages, against 1.4–2.4× for every
  other family.

State in the caption, do not bury: the centre deliberately sits off its own rungs' absolute dose
scale.

Per cell, record: `lambda_mid`, `lambda_high`, `alpha`, `dose_target`, `dose_measured`,
`dose_centre`, `clamped`, `lambda_source`. Where an E6 per-language dev selection
exists for an arm, plot it as an extra annotated dot ("our tuned point"), not as the centre.

### One panel, worked

DiffPCA + orthogonal projection, one model, one language: **7 dots.**

| dots | cells |
| --- | --- |
| 1 | centre — rank 10, λ at 1.0× dose |
| 3 | rank axis — rank 1, 4, 32, at centre λ |
| 3 | λ axis — 0.5×, 1.5×, 2.0× dose, at rank 10 |

Alg1 × projection and Alg1 × LEACE on the same panel: **6** each (no rank-32 cell).
Alg1 × Wiener: **4** (no rank axis at all — see above). Whole panel: 37 family dots +
reference + any annotated tuned points. `fig_tradeoff_grid()` facets **per language**, one panel
per language, with marker size encoding the dose rung.

## Sizing

37 arms × **all 11 languages** (bn, de, en, es, fr, ja, ru, sw, te, th, zh) × 250 items
= **101.75k generations** + 2.75k clean = 418 shards. On **Qwen2.5-7B**: vLLM ≈ 17–28 GPU-h,
hooked HF ≈ 140–220 GPU-h. One model only, on vLLM (open.md Q1's "yes for new/independent runs" —
E9 carries its own clean reference on 250 and shares no evaluation set with the A1 arms).

`te` is **in** here, unlike the E8 tables that dropped it — so E9 is also the check on whether that
exclusion was a truncated-context artifact (open.md Q1). Keep `max_model_len` ≥ 8192 and watch its
truncation rate; if te is floored for real, drop it at analysis time, not at generation time.

**Cut order:**

| step | languages / arms | generations |
| --- | --- | --- |
| full | 11 langs × 37 arms | 101.75k |
| −5 high-resource (keep en, de, ru, bn, sw, th) | 6 × 37 | 55.5k |
| −de, ru (keep en, bn, sw, th) | 4 × 37 | 37k |
| −λ=1.5 rung | 4 × 31 | 31k |
| −rank 32 | 4 × 28 | 28k |

Never cut items. **Stage order:** 6 centre points → λ axis → rank axis, all languages at each
stage, so every stage is a complete figure.

## Runs

| id | what | model(s) | status |
| --- | --- | --- | --- |
| C3 | prompt control — clean / en-CoT / en-translated, no intervention | Qwen2.5-3B | **never landed** — see below |
| C3 | same | Qwen2.5-7B | code fixed + on vLLM; `e8_prajna.sbatch c3` — **to run** |
| C3 | same | 2 more non-thinking | not started |
| extract | rebuild the `n=7500` cache on Prajna | Qwen2.5-7B | `e9_prajna.sbatch extract` — **to run** |
| calib | per-language dose→λ solve off the cache (CPU, no generation) | Qwen2.5-7B | `e9_prajna.sbatch calib` — **to run** |
| smoke | one language, 3 conds, **both engines** — the HF/vLLM gate + the dose solve | Qwen2.5-7B | `e9_prajna.sbatch smoke` — **to run** |
| E9 | the grid above | Qwen2.5-7B | code landed; `e9_prajna.sbatch grid` — **to run** |
| A1 | tuned-point dots (already generated, n=125) | all 6 | on disk |

Extra models are **non-thinking only**. Candidates for "2 more": gemma-2-2b (the mirror case) and
Llama-3.1-8B or Mistral-7B (both already have A1 arms).

**The 3B C3 row was wrong (corrected 2026-08-24).** `scripts/e8_prompt_control.py` called
`load_model_and_tokenizer(cfg)` against a `(cfg, device)` signature — the only one of 12 call sites
in the repo missing `device` — so it raised `TypeError` at model load, after building its items and
before a single generation. No `promptctl_*` artifact exists anywhere. Two further defects sat
downstream of it, both only reachable once that one was fixed: `agg["accuracy"]` against a column
`aggregate` names `acc` (crashed *after* the CSVs were written, so the job still exited non-zero),
and the two `paired_delta` blocks concatenated with nothing naming which contrast a row belonged to.
All three fixed; C3 now runs on **vLLM** by default (all three arms are unhooked, so `run_eval`'s
hooks-without-spec guard is moot). The 3B run is *not* re-queued here — this pass is 7B-only.

**`en_question` is one number, not a per-language curve.** `split_dev_test` keys on `meta["id"]` =
`mgsm-{lang}-{i}`; within a language that prefix is constant, so the id-sort plus the seed-0
permutation select the **same 125 indices** in every language. `en_question`'s prompt at index `i` is
built from `en_rows[i]` + English exemplars, independent of `lang` — so it is the same 125 English
prompts decoded 10 times, and its per-language accuracies are identical up to engine
nondeterminism. Report it as a single translate-everything ceiling, not a per-language series. The
duplication is 1125 of 3750 generations (~5 min on vLLM) and is deliberately kept: the per-language
copies are what let `paired_delta` pair within `(model, task, lang)`.

## Code

All landed. Machinery detail: [`implementation.md`](implementation.md).

| what | where |
| --- | --- |
| the arm set — ONE definition, shared by both scripts | `src/e9_grid.py` (37 arms, 19 edit-sets) |
| the (basis × operator) join + the two absent cells | `operators.build_family_edits` / `family_cell_absent` |
| per-layer covariance reuse (rank/basis-independent) | `operators.layer_whitener` |
| the dose scale and the closed-form solve | `src/dose.py` |
| the dose→λ solve, CPU, off the cache | `scripts/e9_dose_calibrate.py` |
| the sweep, shard-resumable, engine-agnostic | `scripts/e9_tradeoff_grid.py` |
| the HF-vs-vLLM smoke gate (+ no-op detection) | `scripts/e9_smoke_compare.py` |
| per-language faceting, six families | `fig_tradeoff_grid()` in `make_figs_e8.py` |
| the SLURM chain | `scripts/prajna/e9_prajna.sbatch`, `submit_e9.sh` |

Two notes for whoever reads the artifacts:

- **The arm lives in the `cond` column, not the filename.** `results/E8/items/<model>__<shard>.csv`'s
  suffix is a *language shard* (`all` / `s1` / `s2` / `s3`), not an arm — an earlier draft of this
  doc said otherwise. Every consumer globs `<model>__*.csv` and concatenates.
- Every new per-item row carries an `engine` column, stamped at the source in both
  `evaluate.run_eval` and `vllm_backend.run_eval_vllm` (open.md Q1).
