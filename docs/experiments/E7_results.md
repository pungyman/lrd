# E7 — Results: DiffPCA × operator cross (empty ledger)

Companion to the spec [E7_diffpca_x_operator.md](E7_diffpca_x_operator.md), mirroring
[E6_results.md](E6_results.md) / [E5_results.md](E5_results.md). Runners:
[`scripts/smoke_model.py`](../../scripts/smoke_model.py) (P0),
[`notebooks/04_E3_residuals.ipynb`](../../notebooks/04_E3_residuals.ipynb) +
[`scripts/extract_trough.py`](../../scripts/extract_trough.py) (P1),
[`scripts/e6_phase01_operators.py`](../../scripts/e6_phase01_operators.py) (P2, cache-only CPU — **opt-in `--with-screen`, off in the canonical E7 chain**),
[`notebooks/08_E5_diffpca_headtohead.ipynb`](../../notebooks/08_E5_diffpca_headtohead.ipynb) (P3),
[`scripts/e6_phase2_behavioral.py`](../../scripts/e6_phase2_behavioral.py) (P4, model on GPU). All
artifacts model-stamped (`<tag>` = `name.split("/")[-1]`), chained per model by
[`scripts/e5_scaleout.py`](../../scripts/e5_scaleout.py) `--tier non-thinking|reasoning|all`.

**Status — ONE PARTIAL TIER-1 RUN; NO PRISTINE RUNS.** The pre-registered skeleton below is filled
after the AWS SageMaker / cluster runs off the banked `n=7500` thinking-OFF caches
(`s3://echome-tts-project/LRD/h100-2026-07-11/activations/`). Tier 1 (7 non-thinking) lands first,
then Tier 2 (6 reasoning). One run exists so far — **L40S 2026-07-16, Qwen2.5-1.5B only, trimmed
budget, terminated mid-P3** (see [Run log](#run-log)); its numbers are **exploratory** and live in
`results/partial_l40s-2026-07-16-e7-tier1/`, never at canonical `<tag>` paths. Everything else is a
**placeholder** (`—` / `pending`) — do not cite until a row is dated and its artifact path resolves,
and never pool a `partial_*` artifact with a pristine row.

## Artifacts (per model; `<tag>` = e.g. `Qwen2.5-7B-Instruct`)

| File | Phase | Contents | Status |
|---|---|---|---|
| stdout preflight — **no CSV** (`smoke_model.py`) | P0 | arch/hook-path assert / template + `<think>` boundary dump / clean-MGSM G0 floor / EOS-before-cap check — all stdout | stdout only (no artifact) |
| `results/shared/trough_<tag>.json` | P1 | measured E3 ρ trough (seeds λ bands) + capture-ρ curve | pending |
| `results/E6/<tag>/E6_phase0_{anova,snr,massive}_<tag>.csv` | P2 — opt-in `--with-screen` | D-battery: ANOVA split / SNR spectra / massive loadings. **Off in the canonical chain** (sole writer `e6_phase01_operators.py`; `e5_scaleout` runs it only under `--with-screen`) | n/a (screen off by design — [flow §9](E7_execution_flow.md)) |
| `results/E6/<tag>/E6_phase1_frontier_<tag>.csv` | P2 — opt-in `--with-screen` | probe frontier @ λ=1 for {alg1,diffpca,leace,wiener,shrink,wdiffpca,wiener_inst} (G1). **Off in the canonical chain** (same screen script) | n/a (screen off by design) |
| `results/E5/<tag>/E5_phase3_diffpca_agg_<tag>.csv` | P3 | clean / alg1_tuned / diffpca_tuned (+none/pooled/random) per (task,lang) | pending |
| `results/E5/<tag>/E5_phase3_diffpca_paired_<tag>.csv` | P3 | paired DiffPCA−Alg1 per-lang deltas + CIs (H2) | pending |
| `results/E5/<tag>/E5_phase3_diffpca_rankcurve_<tag>.csv` | P3 | acc-vs-rank (mean/lang) + `dose` + `acc_random` floor (H3, #4) | pending |
| `results/E5/<tag>/E5_phase3_diffpca_searchlog_<tag>.csv` | P3 | dev λ-sweep log (acc + both fidelities per candidate) | pending |
| `results/E5/<tag>/E5_strength_sweep_<tag>.csv` | P3 | signed-λ sweep −0.4..+0.4 — Zhao Fig-3 axis | pending |
| `results/E5/<tag>/E5_layer_sweep_<tag>.csv` | P3 | band-start-vs-depth sweep — Zhao Fig-4 axis | pending |
| `results/E6/<tag>/E6_phase2_items_<tag>.csv` | P4 | per-item rows, all 8 arms | pending |
| `results/E6/<tag>/E6_phase2_agg_<tag>.csv` | P4 | per (task,lang,cond) acc + CI + **dose** | pending |
| `results/E6/<tag>/E6_phase2_paired_<tag>.csv` | P4 | crosses − each parent, and − clean (H5/G4) | pending |
| `results/E6/<tag>/E6_phase2_searchlog_<tag>.csv` | P4 | dev λ-sweep per arm, dose-annotated (selection diagnostic) | pending |
| `results/E6/<tag>/E6_phase2_doseladder_<tag>.csv` | P4 | **test-side** matched-dose frontier: acc + dose_mid/high per (arm,rung) (#1) | pending |
| `results/E6/<tag>/E6_phase2_ladderpaired_<tag>.csv` | P4 | paired operator−alg1 / cross−parent deltas at each matched dose | pending |
| `results/E6/<tag>/E6_phase2_crossverdict_<tag>.csv` | P4 | IUT G4 verdict per cross (rung −1 dev-argmax, ≥0 matched dose) | pending |
| `results/E5/<tag>/E5_phase3_diffpca_rankfloor_perlang_<tag>.csv` | P3 | random-r-dim floor per lang, same λ\* (H3 direction control, #4) | pending |
| `results/E6/<tag>/E6_phase2_agg_<tag>.csv` + `E6_phase2_crossverdict_<tag>.csv` | P4 | north-star: **test-side** accuracy-vs-dose evidence (agg carries acc + `dose` + fidelity; crossverdict carries the IUT compounds/redundant/interferes decision). **No figure is auto-generated** — `figs/E7.1_acc_vs_dose_<tag>.png` was aspirational (no writer in the repo); reconstruct from these CSVs if a plot is wanted | pending |

## Hypothesis ledger

| H | Claim | Read from | Verdict |
|---|---|---|---|
| **H1** | DiffPCA capture ≥ Alg1 at band layers; ρ trough legible & seeds the band | `trough_<tag>.json` (P1); capture-ρ curve | pending |
| **H2** | `diffpca_tuned` ≥ `alg1_tuned` @ r=10, edge in low-resource (bn/sw/te/th) | `E5_phase3_diffpca_paired_<tag>.csv` (P3) | pending *(1.5B partial: predicted fail-branch, exploratory — [Run log](#run-log))* |
| **H3** | DiffPCA acc climbs past r=10 (interaction dims) **or** clean plateau | `E5_phase3_diffpca_rankcurve_<tag>.csv` (P3) | pending *(1.5B sweep killed — NO data; the committed 1.5B rankcurve CSV is E5-era)* |
| **H4** | a whitened operator reaches Alg1 acc at lower dose (or higher acc at matched dose) | `E6_phase2_{searchlog,agg}_<tag>.csv` (P4) | pending |
| **H5** | a cross beats **both** parents on the acc-vs-dose frontier (else redundant / interfering) | `E6_phase2_paired_<tag>.csv` + `E6_phase2_crossverdict_<tag>.csv` (P4; the IUT verdict is the read — no E7.1 figure is generated) | pending |

## Decision-gate ledger

| gate | condition | filled from | status |
|---|---|---|---|
| **G0** | clean hi-resource MGSM mean ≥ 0.4 | P0 preflight | pending *(1.5B: **pass 0.51**, checked post-hoc 07-17 from the partial run's clean agg)* |
| **G1** | operator ties-or-beats alg1 removal at lower edit energy on the P2 frontier | `E6_phase1_frontier_<tag>.csv` (opt-in `--with-screen` only) | n/a in the canonical chain (screen off by design — the H4/H5 behavioral reads supersede it) |
| **G2** | massive ratio ≥ ~1000× ⇒ `angular="forced"` | **registry** (pre-pinned in `src/models.py`); the `E6_phase0_massive_<tag>.csv` confirmation is opt-in `--with-screen` only | decided by registry (Qwen2.5-7B / Qwen3-8B / R1-7B / R1-14B `forced`); no runtime CSV in the canonical chain |
| **G3** | accuracy not bought by output-language collapse (`response_fidelity` held) | P3/P4 agg + `pareto_front` | pending *(1.5B partial flag: alg1_tuned landed at **0.684** test resp-fidelity vs diffpca 0.991 — [Run log](#run-log))* |
| **G4** | cross compounds only if it beats **both** parents on the frontier at ≥ fidelity | `E6_phase2_paired_<tag>.csv` | pending |

## Per-model status

Tier 1 (non-thinking, greedy) first — the primary correctness bar; then Tier 2 (reasoning,
thinking-ON + sampling). One row per `LADDER_13` model; each phase cell is `—` until run.

### Tier 1 — non-thinking (7)

| model | P0 (G0/G2) | P1 trough | P2 (G1) | P3 (H2/H3) | P4 (H4/H5/G4) |
|---|---|---|---|---|---|
| Qwen2.5-1.5B-Instruct | G0 **pass** 0.51 (post-hoc 07-17); G2 default (registry) | **07-16**: L16, ρ=0.4781, n=7500 | off (by design) | **07-16 PARTIAL, trimmed** — H2 fail-branch as predicted; H3 sweep killed, no artifact ([Run log](#run-log)) | — (killed before P4) |
| Qwen2.5-3B-Instruct | — | — | — | — | — |
| Qwen2.5-7B-Instruct | — | — | — | — | — |
| Llama-3.1-8B-Instruct | — | — | — | — | — |
| Mistral-7B-Instruct-v0.3 | — | — | — | — | — |
| Phi-3.5-mini-instruct | — | — | — | — | — |
| gemma-2-2b-it | — | — | — | — | — |

### Tier 2 — reasoning (6, thinking-ON)

| model | P0 (G0/G2) | P1 trough | P2 (G1) | P3 (H2/H3) | P4 (H4/H5/G4) |
|---|---|---|---|---|---|
| Qwen3-1.7B | — | — | — | — | — |
| Qwen3-4B | — | — | — | — | — |
| Qwen3-8B | — | — | — | — | — |
| GLM-Z1-9B-0414 | — | — | — | — | — |
| DeepSeek-R1-Distill-Qwen-7B | — | — | — | — | — |
| DeepSeek-R1-Distill-Qwen-14B | — | — | — | — | — |

## Run log

### 2026-07-16→17 — Tier-1 run 1, L40S single card (g6e.4xlarge): PARTIAL, terminated early

**Qwen2.5-1.5B-Instruct only; killed 01:47 UTC on user instruction (cost/schedule) mid rank-sweep;
models 2–7 never started — tier paused pending the time-vs-methodology decision.** Run under a
**trimmed, user-approved budget** (`E5_TASKS=mgsm`, `--n-dev-gen 50` vs 125, `--n-trials 20` vs 40,
`E7_RANK_GRID=5,10,15,30` self-flagged `grid_reduced`), so λ\* is noisier than the pre-registered
protocol: **every number below is exploratory — do not pool with pristine rows or cite in Table 1.**
The data-role discipline itself was intact (benchmark-disjoint construction; frozen 125-item test,
report-only; the unused 75 dev items stay dev — recorded decision, do not promote).

- **Artifacts:** [`results/partial_l40s-2026-07-16-e7-tier1/`](../../results/partial_l40s-2026-07-16-e7-tier1/)
  — `RUN_NOTES.md` there is the authoritative account (settings, wall-clock table, ops gotchas,
  resume recipe); full bundle incl. figs at `s3://echome-tts-project/LRD/l40s-2026-07-16-e7-tier1/`.
  Canonical updates from this run (deterministic cache geometry, no tuning involved, so exempt from
  the partial quarantine): `trough_Qwen2.5-1.5B-Instruct.json` (n=64 → **n=7500**; same layer 16,
  ρ=0.4781) + the E3 `_n7500` CSVs/figs.
- **H2 (exploratory):** the spec's own predicted 1.5B fail-branch — paired diffpca−alg1 **−0.020**
  overall (11 langs), low-resource pool **0.000** (bn +0.008, sw +0.016, te +0.032, th −0.056).
  Per-lang CIs excluding 0: te **+0.032** [+0.008, +0.064] pro-DiffPCA (pre-Holm); de **−0.104**
  [−0.176, −0.024] pro-alg1. An expected null at this scale ("deferred to the 7B+ operating point").
- **Fidelity (G3-relevant, the run's most interesting read):** at near-equal tuned accuracy
  (alg1 0.365 / diffpca 0.345 / clean 0.359 mean), alg1_tuned test response_fidelity is **0.684**
  (th collapses to 0.008, ru 0.256, bn 0.520) vs diffpca_tuned **0.991** — alg1's tuned accuracy is
  partly bought by output-language collapse on ~⅓ of responses; DiffPCA's is not.
- **Angular-vs-raw @1.5B** (new `_angular_vs_raw` artifact): raw beats angular on en (−0.088) and
  zh (−0.144), both CIs excluding 0; means 0.356 vs 0.345 — consistent with angular being the
  guardrail for massive-activation models, not a universal win.
- **H3: NO DATA.** The rank sweep finished bn (131 min) / de / en / es and was killed 27 min into
  fr (5/11); per-lang results lived in kernel memory and **nothing was written**. The committed
  `results/E5/Qwen2.5-1.5B-Instruct/E5_phase3_diffpca_rankcurve_Qwen2.5-1.5B-Instruct.csv` is the **old E5-era artifact**
  (grid 10–100) — not from this run. nb08 §4a–5, nb09, and P4 never ran.
- **Dev-side flag (recorded by design):** `mgsm/ru: alg1 argmax at dose ceiling {lam_high: True}`.
- **Cost calibration (why it was killed):** tuned arm×lang 10–60 min (floored langs generate to the
  512 cap); rank sweep ≈11–12 h/model; model total ≈27–30 h trimmed (60–75 h untrimmed projection)
  → tier-of-7 ≈10–13 days on one L40S. ~180k generations/model is the structural driver. Options
  tabled (none applied): multi-box sharding; `E7_RANK_GRID=10` off-designated models;
  `E6_POOL_DEV=lowhigh` for P4; deeper dev cuts. See `RUN_NOTES.md` §Options.

## Table 1 scaffold (per model, filled at P3/P4)

Zhao Table-1 clone: per-lang MGSM accuracy with parenthetical **response fidelity**, before → after,
+ **AVG** over the 11 langs. `reasoning_fidelity` appears **only** for reasoning models with a
`</think>` trace (null for the 7 non-thinking models — matching Zhao). Filled from
`E5_phase3_diffpca_paired_*` / `E6_phase2_paired_*` + `aggregate` / `low_resource_summary`.

| lang (tier) | clean acc (resp-fid) | intervened acc (resp-fid) | Δ |
|---|---|---|---|
| en (High) | — | — | — |
| de es fr ru zh ja (High/Mid) | — | — | — |
| bn sw te th (Low) | — | — | — |
| **AVG (11)** | — | — | — |

## Notes for the run

- Add each model's measured trough to seed bands via `E5_TROUGH_JSON` (P1); the `n=512`
  `tuning.TROUGH_LAYER` dict / 0.6·depth is the fallback only.
- Fill each phase cell with the run date + a one-line read (e.g. "2026-07-XX: G1 pass, leace ties
  alg1 at Nx smaller edit"), mirroring the [E6_results.md](E6_results.md) prose style.
- Record nulls explicitly — an H5 "redundant" (cross ≈ best parent) or "interfering" (cross < a
  parent) is the headline result if that is what the frontier shows.

---

## Methodology audit (Fable, 2026-07-13) — analysis-plan corrections before the H100 run

A Fable-model adversarial audit (8 dimensions, every finding independently verified) confirmed the
**design is sound** — crossed factorial, paired within-model contrasts, benchmark-disjoint
construction, dev/test hygiene for λ selection — with **nothing reported yet contaminated** (this
ledger is empty; the 1.5B pilot is do-not-cite). But it found analysis-plan defects that each bias a
headline gate *toward* the hypotheses. Status below; fixed items shipped in commits f15d6f8 /
29e1e13 / 6b89162.

### Corrected analysis rules (use these when filling the ledger)

- **G4 / H4 / H5 are CI-based, not point dominance (#2, FIXED).** Decide each cross cell with
  `evaluate.iut_cross_verdict` on the paired-bootstrap CIs in `E6_phase2_paired_*`:
  *compounds* = both (cross−parent) CIs > 0; *interferes* = either CI < 0; *redundant* = both within
  ±MDE; else *indeterminate*. `evaluate.classify_crosses` applies it per (model,task,lang).
  Multiplicity across the 26 cross cells is handled by **Holm**, or "compounding" is claimed only if
  the IUT passes on **≥ k pre-named models** (name them before scoring).
- **H2 / H3 low-resource CIs are problem-cluster bootstrapped (#3/#6, FIXED).**
  `low_resource_summary` now groups by **(task, low_resource)** and resamples **problems** (MGSM is
  parallel — a problem's L translations are one cluster), reporting the naive iid CI as `*_iid` so
  the design effect is visible. Read the clustered CI for the gate.
- **The H4/G4 dose frontier is reported on TEST (#1, WIRED — cluster-only to run).** `e6_phase2`
  now freezes each arm's dev-tuned schedule and scales it by `α=sqrt(D/dose_tuned)` onto a common
  target-dose grid (`E6_LADDER_K` rungs; `dose(α·λ)=α²·dose(λ)` preserves the ablate/re-inject band
  ratio), re-evaluates each on TEST, and decides H4 (operator−alg1) / G4 (`classify_crosses` IUT) at
  **matched dose** with paired-bootstrap CIs. Artifacts: `E6_phase2_doseladder_*` (acc + dose_mid/high
  per arm×rung), `E6_phase2_ladderpaired_*`, `E6_phase2_crossverdict_*` (rung −1 = the dev-argmax
  point, ≥0 = a matched-dose rung). The dev-searchlog frontier is now a *selection diagnostic*; the
  test-side ladder is the verdict source. Set `E6_MDE` from the power analysis (#7) — defaults to 0
  (strict CI-based). Validated locally on Qwen2.5-1.5B (tail + integration smoke).
- **The rank curve (Fig E5.3) is read against dose, over a random-at-r floor (#4, WIRED — cluster-only
  to run).** nb08 §4 now (a) passes `dose_fn` so each rank logs dose `Σλ²e_l` — verified **monotone in
  rank** on real 1.5B acts (0.046 → 0.32 @ r=10 → 0.65 @ r=40, so rank⟂dose is collinear) — and (b)
  runs a second sweep on a **Haar-random r-dim subspace at the SAME λ\*** as the floor. H3 "climbs past
  r=10" holds only if accuracy clears the random floor **and** the extra dose is modest. The random
  floor is direction- but NOT dose-matched (removes ~r/d energy, ~50-70× less than diffPCA on real
  acts — the energy-matched control is the E6 `shrink` arm). Floor + dose columns flow to the published
  Fig E5.3 (nb09); artifacts gain `acc_random`, `dose`, and `E5_phase3_diffpca_rankfloor_perlang_*`.
- **Fidelity denominator excludes '?' + carries CIs (#5/#17, FIXED).** `detlang` is script-aware and
  LaTeX-stripped, restricted to the 11 eval langs; `aggregate` reports `response/reasoning_fidelity`
  with `_lo/_hi` and an `undetectable_rate`. G3 / G4-fidelity clauses are CI-based.
- **Differential truncation is gated, not assumed (#8, FIXED).** `aggregate` reports
  `truncation_rate`; require paired arms' truncation-rate delta `< ε` per language before trusting a
  delta, and read `max_new_tokens` (stamped per row) from the artifacts.

### Deferred (judgment calls — decide before the run)

- **#7 confirmatory family + MDE.** Pre-name the H2 confirmatory models (e.g. Qwen2.5-7B, Qwen3-8B,
  R1-7B, R1-14B), Holm-correct, label all other cells exploratory; add an MDE table at n≈125/lang
  (with the cluster design effect); report H2 fails as "not significant at MDE=x", never "no effect".
- **#12 construction-corpus control (FLORES + transfer probe).** The "language, not math-register"
  causal claim needs `M_s` rebuilt on FLORES-200 (deltas correlate across corpora) + a benchmark-
  activation transfer probe. Not yet in any executable path — add as a gate row before Table-1 causal
  framing.
- **#13 H4 placement/λ decomposition.** "Geometry placement beats paper" confounds band placement
  with dev-tuned λ; add a `alg1_paperbands_tuned` arm and attribute placement vs tuning separately.
- **#10 realized dose / #16 shrink dose range.** Log realized ‖δ(h)‖²/‖h‖² in the eval hooks (the
  ladder reports *modeled* dose Σλ²e_l only); extend the shrink control's dose range to cover
  diffPCA's operating doses before any specificity claim. (**#11 dose_mid vs dose_high — DONE**: the
  test-side ladder's `E6_phase2_doseladder_*` now carries `dose_mid`/`dose_high` per point, so a
  matched *total* dose that hides different ablate/re-inject compositions is visible.)
- **#14 tier bridge / #15 wiener-cross caveat.** Scale/ladder trend claims are within-tier only
  (greedy non-reasoning vs sampled reasoning is a decode-regime confound); the `diffpca⊕wiener` cross
  changes the Wiener estimator family, so a G4 loss there is operator+estimator, not pure span×operator.
