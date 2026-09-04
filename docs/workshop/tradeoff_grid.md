# The fidelity–accuracy trade-off grid

**Written 2026-08-21.** Run spec. Why any of it is this way:
[`design_rationale.md`](design_rationale.md). Paper framing:
[`paper_thoughts.md`](paper_thoughts.md).

Output: per model, per language, a dot plot in (response fidelity, accuracy). **Generated**
2026-08-25 for Qwen2.5-7B: `paper/workshop/figures/fig_tradeoff_grid_Qwen2.5-7B.{pdf,png}`.

> **The name is now a misnomer, and the finding is why (2026-08-25).** This grid was specced
> expecting a frontier — spend fidelity, buy accuracy. It found no such thing. Regressing
> Δaccuracy on Δfidelity across all 407 cells gives slope **+0.080 (r = +0.168)**: *positive*, so
> the two axes fall **together**, where a trade-off requires them to move in opposition. At the arm
> level **17 of 37 spend fidelity for no accuracy at all**, 13 lose both, 5 are no-ops, and only
> **2 land in the trade quadrant** — `alg1_proj` rank 10 at rungs 0.5 and 1.0, which is Zhao's
> published recipe and its half-dose neighbour. More than half the cells (53.8%) never move
> fidelity at all, with a median accuracy change of −0.004.
>
> A scatter cannot show the absence of a frontier, because absence has no shape. That is what
> `fig_dose_response` is for — see the Code table. The file keeps its name so links do not rot;
> the claim it was built to test is restated in [`paper_thoughts.md`](paper_thoughts.md).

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
  other family. **On the real 250-problem run nothing clamped**: all 418 cells came back
  `clamped=False`, so the ringed-marker convention never fires in the published figure. The ring is
  kept in the code because the mechanism is live, not because it is exercised.

State in the caption, do not bury: the centre deliberately sits off its own rungs' absolute dose
scale.

Per cell, record: `lambda_mid`, `lambda_high`, `alpha`, `dose_target`, `dose_measured`,
`dose_centre`, `clamped`, `lambda_source`.

**The "our tuned point" overlay was dropped (2026-08-25).** This spec originally said to plot any E6
per-language dev selection as an extra annotated dot. `fig_tradeoff_grid()` deliberately does not:
the A1 tuned dots are n=125 on the frozen test half and E9's are n=250 on all problems, so the two
share no evaluation set and putting them on one axis is exactly the hazard `CLAUDE.md` Corrections
#5 describes. Measured, for the record: clean accuracy is 0.634 on the 125-problem half against
0.604 on all 250 over the same ten languages — the frozen half is ~3 points easier. If the tuned
points are ever wanted on this figure they need their own reference dot, not the E9 star.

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

**Answered, and the answer is "both" (2026-08-25).** Clean `te` scores **0.136 at fidelity 1.000**,
against the A1-era 0.000 at truncation 1.000 — so the old floor really was the `max_model_len=4096`
pipeline bug and te is not a dead language. But its truncation is still **0.788**, at a mean 490
generated tokens against a 512 cap, and `bn` is 0.368 at 424. Both are confounded *at baseline*,
before any intervention, so their panels in the figure are mostly hollow. Do not drop te — raise the
cap. Repo-wide, this is the counterexample to `CLAUDE.md` Corrections #7's "512 is the repo default;
err high": for `te` and `bn` on this model, 512 is not high.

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
| C3 | same | Qwen2.5-7B | ✅ **done** 2026-08-24, job 294096, rc=0, 17:54 |
| C3 | same | 2 more non-thinking | not started |
| extract | rebuild the `n=7500` cache on Prajna | Qwen2.5-7B | ✅ **done** |
| calib | per-language dose→λ solve off the cache (CPU, no generation) | Qwen2.5-7B | ✅ **done**, job 293923, rc=0, 14:01 — 407 rows, 19 edit-sets frozen |
| smoke | one language, 3 conds, **both engines** — the HF/vLLM gate + the dose solve | Qwen2.5-7B | ⚠️ job 293924 returned rc=1, but the **gate** was wrong, not the pipeline — rewritten to McNemar, re-run VERDICT PASS (`campaign_status.md`) |
| E9 | the grid above | Qwen2.5-7B | ✅ **done** 2026-08-24, job 293992, rc=0, 5h11m — 418/418 shards, 104,500 generations, engine `vllm` |
| calib → smoke → grid | the chain, on a reasoning model | R1-Distill-7B | 🔄 **in flight** 2026-09-04 — 302603 → 302604 → 302605, `l40`, chained `afterok` |
| calib → smoke → grid | same | Qwen3-8B | ⏸ **held** — see the V1 note below |
| A1 | tuned-point dots (already generated, n=125) | all 6 | on disk — **not** overlaid on this figure, see above |

Artifacts live in the HF dataset repo `MO-AI-Research/LRD-E7-prajna`; the per-cell summaries
(`E9_grid_{agg,dots}`, `E9_calib`, `promptctl_{agg,paired}`) and the derived joint tables are
committed under `results/E9/` and `results/E8/`. The 100 MB+ per-item dumps are gitignored.

~~Extra models are **non-thinking only**.~~ **Superseded 2026-09-04:** the grid is being run on the
two *reasoning* models, R1-Distill-7B and Qwen3-8B. The original restriction was about the C3
prompt control, where a thinking model needs a 16k cap and sampling; both of those are now handled
by the registry rather than by avoiding the models. Candidates for a further non-thinking pair
remain gemma-2-2b (the mirror case) and Llama-3.1-8B or Mistral-7B (both already have A1 arms).

## Running it on a reasoning model (2026-09-04)

Nothing in `e9_tradeoff_grid.py` had to change, which is worth stating because it is easy to assume
otherwise. The script passes no `gen`, no `enable_thinking` and no `max_new_tokens`, and
`evaluate.run_eval` resolves all three from the registry (`evaluate.py:287-289`): thinking follows
`spec.is_reasoning`, decode follows `spec.gen`, the cap follows `spec.max_new_tokens`. So the
reasoning models get thinking-ON at a **16384** cap with **t=0.6, top_p=0.95** — plus **top_k=20**
on Qwen3, which is its model card and not R1-Distill's — while Qwen2.5-7B keeps greedy-at-512 and
the published grid stays reproducible. The intervention is `scope="prompt_only"` on both the
`AffineSpec` and the `MaskHolder`, hardcoded at lines 224 and 260, and the run passes `hooks` *and*
`intervention_spec` so `run_eval`'s guard rejects a silently-clean "intervened" row.

**Do not put the three models' absolute accuracies on one axis.** The Qwen2.5-7B grid is greedy at
512; these two are sampled at 16384. That is the same hazard as Corrections #5, one level up. The
comparable quantity is each model's Δ against **its own** clean reference dot, which is what the
figure plots anyway.

**Cost, and why it arrives in pieces.** The 7B grid was 104,500 generations in 5 h 19 m at a
512-token greedy cap. Scaling from the C3 `think` arm — 17,750 generations at 16384 in 4 h 07 m —
puts a reasoning model at roughly **24–40 GPU-h**, the upper end because an ablated arm rambles
(Corrections #7). `grid` is the one phase that resumes mid-flight, skipping existing `(lang, arm)`
shards, so this is 2–4 resubmissions of the same 12 h command rather than one long job. Stage it
with the positional `E9_STAGES=` if a complete figure is wanted at each step.

**Qwen3-8B is held behind the V1 gate.** R1-Distill's tag routes to the `vllm-lrd` env (vLLM 0.7.3,
V0) — the path every validated intervention run to date has used. Qwen3 routes to `vllm-lrd-qwen3`
(0.8.5, V1), where chunked prefill is forced on and prefix caching defaults on; both were fixed on
2026-09-04 (`open.md` Q3) but the fix has not yet met a real engine. Job 302578, the first-token
gate, is what clears it. Until then a Qwen3 grid would be the first intervention workload on that
path, and a dropped edit reads as a weak one.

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
| the dose-response — both axes vs. rung, per family | `fig_dose_response()` in `make_figs_e8.py` |
| the cell/arm loader both figures share (dots CSV, item dump fallback) | `_e9_cells()` in `make_figs_e8.py` |
| the SLURM chain | `scripts/prajna/e9_prajna.sbatch`, `submit_e9.sh` |

Two notes for whoever reads the artifacts:

- **The arm lives in the `cond` column, not the filename.** `results/E8/items/<model>__<shard>.csv`'s
  suffix is a *language shard* (`all` / `s1` / `s2` / `s3`), not an arm — an earlier draft of this
  doc said otherwise. Every consumer globs `<model>__*.csv` and concatenates.
- Every new per-item row carries an `engine` column, stamped at the source in both
  `evaluate.run_eval` and `vllm_backend.run_eval_vllm` (open.md Q1).
