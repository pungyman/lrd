# E7 — Results: DiffPCA × operator cross (empty ledger)

Companion to the spec [E7_diffpca_x_operator.md](E7_diffpca_x_operator.md), mirroring
[E6_results.md](E6_results.md) / [E5_results.md](E5_results.md). Runners:
[`scripts/smoke_model.py`](../../scripts/smoke_model.py) (P0),
[`notebooks/04_E3_residuals.ipynb`](../../notebooks/04_E3_residuals.ipynb) +
[`scripts/extract_trough.py`](../../scripts/extract_trough.py) (P1),
[`scripts/e6_phase01_operators.py`](../../scripts/e6_phase01_operators.py) (P2, cache-only CPU),
[`notebooks/08_E5_diffpca_headtohead.ipynb`](../../notebooks/08_E5_diffpca_headtohead.ipynb) (P3),
[`scripts/e6_phase2_behavioral.py`](../../scripts/e6_phase2_behavioral.py) (P4, model on GPU). All
artifacts model-stamped (`<tag>` = `name.split("/")[-1]`), chained per model by
[`scripts/e5_scaleout.py`](../../scripts/e5_scaleout.py) `--tier non-thinking|reasoning|all`.

**Status — NO RUNS EXECUTED.** This is the pre-registered results skeleton: hypotheses, gates, and
per-model status all read `pending`. It is filled after the AWS SageMaker / cluster runs off the
banked `n=7500` thinking-OFF caches (`s3://echome-tts-project/LRD/h100-2026-07-11/activations/`).
Tier 1 (7 non-thinking) lands first, then Tier 2 (6 reasoning). Numbers below are **placeholders**
(`—` / `pending`), not results — do not cite until a row is dated and its artifact path resolves.

## Artifacts (per model; `<tag>` = e.g. `Qwen2.5-7B-Instruct`)

| File | Phase | Contents | Status |
|---|---|---|---|
| stdout preflight + `results/E6_phase0_massive_<tag>.csv` | P0 | arch assert / template dump / massive loadings / G0 floor / EOS check | pending |
| `results/trough_<tag>.json` | P1 | measured E3 ρ trough (seeds λ bands) + capture-ρ curve | pending |
| `results/E6_phase0_{anova,snr,massive}_<tag>.csv` | P2 | D-battery: ANOVA split / SNR spectra / massive loadings | pending |
| `results/E6_phase1_frontier_<tag>.csv` | P2 | probe frontier @ λ=1 for {alg1,diffpca,leace,wiener,shrink,wdiffpca,wiener_inst} (G1) | pending |
| `results/E5_phase3_diffpca_agg_<tag>.csv` | P3 | clean / alg1_tuned / diffpca_tuned (+none/pooled/random) per (task,lang) | pending |
| `results/E5_phase3_diffpca_paired_<tag>.csv` | P3 | paired DiffPCA−Alg1 per-lang deltas + CIs (H2) | pending |
| `results/E5_phase3_diffpca_rankcurve_<tag>.csv` | P3 | acc-vs-rank {10..100} + rank_below10 low-resource (H3) | pending |
| `results/E5_phase3_diffpca_searchlog_<tag>.csv` | P3 | dev λ-sweep log (acc + both fidelities per candidate) | pending |
| `results/E5_strength_sweep_<tag>.csv` | P3 | signed-λ sweep −0.4..+0.4 — Zhao Fig-3 axis | pending |
| `results/E5_layer_sweep_<tag>.csv` | P3 | band-start-vs-depth sweep — Zhao Fig-4 axis | pending |
| `results/E6_phase2_items_<tag>.csv` | P4 | per-item rows, all 8 arms | pending |
| `results/E6_phase2_agg_<tag>.csv` | P4 | per (task,lang,cond) acc + CI + **dose** | pending |
| `results/E6_phase2_paired_<tag>.csv` | P4 | crosses − each parent, and − clean (H5/G4) | pending |
| `results/E6_phase2_searchlog_<tag>.csv` | P4 | dev λ-sweep per arm, dose-annotated | pending |
| `figs/E7.1_acc_vs_dose_<tag>.png` | P4 | north-star: accuracy-vs-dose frontier (fidelity 2nd axis) | pending |

## Hypothesis ledger

| H | Claim | Read from | Verdict |
|---|---|---|---|
| **H1** | DiffPCA capture ≥ Alg1 at band layers; ρ trough legible & seeds the band | `trough_<tag>.json` (P1); capture-ρ curve | pending |
| **H2** | `diffpca_tuned` ≥ `alg1_tuned` @ r=10, edge in low-resource (bn/sw/te/th) | `E5_phase3_diffpca_paired_<tag>.csv` (P3) | pending |
| **H3** | DiffPCA acc climbs past r=10 (interaction dims) **or** clean plateau | `E5_phase3_diffpca_rankcurve_<tag>.csv` (P3) | pending |
| **H4** | a whitened operator reaches Alg1 acc at lower dose (or higher acc at matched dose) | `E6_phase2_{searchlog,agg}_<tag>.csv` (P4) | pending |
| **H5** | a cross beats **both** parents on the acc-vs-dose frontier (else redundant / interfering) | `E6_phase2_paired_<tag>.csv` + `figs/E7.1_*` (P4) | pending |

## Decision-gate ledger

| gate | condition | filled from | status |
|---|---|---|---|
| **G0** | clean hi-resource MGSM mean ≥ 0.4 | P0 preflight | pending |
| **G1** | operator ties-or-beats alg1 removal at lower edit energy on the P2 frontier | `E6_phase1_frontier_<tag>.csv` | pending |
| **G2** | massive ratio ≥ ~1000× ⇒ `angular="forced"` (per-model screen) | `E6_phase0_massive_<tag>.csv` | pending (registry pre-marks Qwen2.5-7B / Qwen3-8B / R1-7B / R1-14B `forced`) |
| **G3** | accuracy not bought by output-language collapse (`response_fidelity` held) | P3/P4 agg + `pareto_front` | pending |
| **G4** | cross compounds only if it beats **both** parents on the frontier at ≥ fidelity | `E6_phase2_paired_<tag>.csv` | pending |

## Per-model status

Tier 1 (non-thinking, greedy) first — the primary correctness bar; then Tier 2 (reasoning,
thinking-ON + sampling). One row per `LADDER_13` model; each phase cell is `—` until run.

### Tier 1 — non-thinking (7)

| model | P0 (G0/G2) | P1 trough | P2 (G1) | P3 (H2/H3) | P4 (H4/H5/G4) |
|---|---|---|---|---|---|
| Qwen2.5-1.5B-Instruct | — | — | — | — | — |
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
