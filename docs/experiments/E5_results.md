# E5 — Results: multi-benchmark intervention (clean → Alg1 → DiffPCA)

Companion to the spec [E5_multibench_intervention.md](E5_multibench_intervention.md), mirroring the
structure of [E4_results.md](E4_results.md) / [E3_results.md](E3_results.md). This records the
executed E5 runs and an honest read of them. Re-running
[`notebooks/06`](../../notebooks/06_E5_benchmarks.ipynb) →
[`07`](../../notebooks/07_E5_replication.ipynb) →
[`08`](../../notebooks/08_E5_diffpca_headtohead.ipynb) →
[`09`](../../notebooks/09_E5_figures.ipynb) reproduces everything here. Artifacts are
**model-stamped** (`..._<model>.csv/.png`) so scaling out is a `Config(model_name=...)` change.

**Status — local validation pass, not the headline run.** This is a deliberately **under-powered
local pass** on `Qwen2.5-1.5B-Instruct` (Apple-silicon / MPS), run to (i) de-risk the whole P1→P4
pipeline end-to-end and (ii) take a preliminary look. It is **not** the evidence base for the E5
hypotheses — the E5 spec itself predicts the Alg1 replication and any DiffPCA edge are clear only at
**7B with the full budget** (E5 §1 "load-bearing tension"; E3's Alg1→DiffPCA gap of **+0.100 at 7B**
vs +0.027 at 1.5B/3B). The load-bearing numbers come from the **H100 scale-out** (all languages,
`n=7500` M_s, the 7B operating point). Read the 1.5B numbers below as a **plumbing + smoke** result.

## Run configuration (local pass)

| | |
|---|---|
| model | `Qwen/Qwen2.5-1.5B-Instruct` (28 layers, \(d = 1536\)) |
| device | Apple silicon **MPS**, 24 GB unified memory |
| M_s construction corpus | parallel MATH, `n = 512` **stratified** (seed 0) — the E3/E4 cache; M_s built on **all 11** languages, per layer, rank \(r = 10 = L-1\) |
| massive-activation screen | run at P3 §1 (angular DiffPCA fit is the guardrail; 1.5B is clean) |
| **eval languages (fast subset)** | P1/P2: `en zh sw te` (2 high- + 2 low-resource); **P3: `en sw`** (minimal head-to-head). Full sets (MGSM 11 / M-MMLU 10 / XWinograd 5) are the H100 re-run — `M_s` is already on all 11, so only the eval loop is subset. |
| scope | `prompt_only` (prefill edit only), held identical across all conditions |
| layer bands | mid-ablate / high-reinject, ablate band centered on the E3 ρ trough (`tuning.TROUGH_LAYER["Qwen2.5-1.5B-Instruct"] = 16`) |
| λ search | `coordinate` (greedy λ_mid then λ_high), **dev-only**; coarse local grid `λ_mid∈{0.2,0.4}`, `λ_high∈{0,−0.2}` → 4 evals (vs the default 9) |
| budgets | MGSM test `N_GEN=30` (→ 15 after dev/test split), likelihood `N_LIK=150` (→ 75); tuning dev `N_DEV_GEN=8` (MGSM), `N_DEV_LIK=30` (likelihood); dev/test 50/50 seeded on item id |
| data-role discipline | M_s on parallel MATH only; λ tuned on **dev** only; every reported number from **test** only (E5 §2) |

> **Memory fix applied this run.** The MPS shape-keyed allocator ratcheted to ~44 GB across the many
> `run_eval` calls a λ-search makes, because the likelihood path never released the cache. Fix
> ([`src/evaluate.py`](../../src/evaluate.py)): `_mps_empty_cache()` at the end of every `run_eval`
> and every 16 items in the likelihood loop — resident memory now holds flat at ~3.4 GB. (Harmless on
> CUDA; good hygiene for the H100 runs.)

### Artifacts (model-stamped; `<model>` = `Qwen2.5-1.5B-Instruct`)

| File | Contents |
|---|---|
| [`results/E5/<model>/E5_phase1_clean_agg_<model>.csv`](../../results/E5/Qwen2.5-1.5B-Instruct/E5_phase1_clean_agg_Qwen2.5-1.5B-Instruct.csv) | P1 — clean per-(task,lang) accuracy + bootstrap CI |
| [`results/E5/<model>/E5_phase2_alg1_agg_<model>.csv`](../../results/E5/Qwen2.5-1.5B-Instruct/E5_phase2_alg1_agg_Qwen2.5-1.5B-Instruct.csv) | P2 — clean / alg1_tuned / alg1_paperfixed per (task,lang) |
| `results/E5/<model>/E5_phase2_alg1_searchlog_<model>.csv` | P2 — the dev λ-sweep log (acc + fidelity per candidate) |
| [`results/E5/<model>/E5_phase3_diffpca_agg_<model>.csv`](../../results/E5/Qwen2.5-1.5B-Instruct/E5_phase3_diffpca_agg_Qwen2.5-1.5B-Instruct.csv) | P3 — clean / alg1_tuned / diffpca_tuned per (task,lang) |
| `results/E5/<model>/E5_phase3_diffpca_paired_<model>.csv` | P3 — paired DiffPCA−Alg1 per-language deltas + CIs (H2/H3) |
| `results/E5/<model>/E5_phase3_diffpca_rankcurve_<model>.csv` | P3 — DiffPCA accuracy-vs-rank on MGSM dev (H5) |
| `figs/E5.1_figure1_clone_<model>.png` | Fig E5.1 — benchmark × condition grouped bars, Δ% vs clean |
| `figs/E5.2_low_resource_<model>.png` | Fig E5.2 — per-language paired Δ (DiffPCA−Alg1; each vs clean), low-resource highlighted |
| `figs/E5.3_rank_curve_<model>.png` / `E5.4_lambda_frontier_<model>.png` | Fig E5.3 rank curve (H5), Fig E5.4 accuracy/fidelity λ frontier (H4) |
| [`results/E5/<model>/E5_tableA_<model>.csv`](../../results/E5/Qwen2.5-1.5B-Instruct/E5_tableA_Qwen2.5-1.5B-Instruct.csv) | Table E5.A — beat-the-paper scaffold (paper columns fill on 7B scale-out) |

## P1 — clean baselines (scorer gate)

Clean, no-intervention accuracy on the fast-subset languages. **Purpose: catch scoring bugs** (the
P1 risk) before any subspace. All cells fell inside the coarse expected-accuracy bands — **no flags**
— so numeric extraction (incl. non-Latin `sw/te`), MC log-likelihood, and cloze scoring are sound.

| Task | en | zh | sw | te |
|---|---|---|---|---|
| **MGSM** (n=30, native few-shot) | 0.600 | 0.700 | 0.067 | 0.033 |
| **M-MMLU** (n=150, 4-way MC) | 0.627 | 0.500 | 0.240 | 0.300 |
| **XWinograd** (n=150, 2-way cloze) | 0.653 | 0.773 | — | — |

Read: high-resource strong; low-resource MGSM **near the floor** (the 1.5B model effectively cannot
do Swahili/Telugu grade-school math); MC near/above the 0.25 chance floor; cloze well above 0.50.

## P2 — Algorithm-1 replication (H1)

Per (task, lang) on the **test** split: `clean` (P1 baseline), `alg1_tuned` (our ρ-trough-placed
schedule, λ from `coordinate_search` on dev), `alg1_paperfixed` (the paper's fixed `r1-7b_mgsm.sh`
schedule scaled to depth). Scope `prompt_only` throughout.

| Task | lang | clean | alg1_tuned | alg1_paperfixed | Δ tuned | Δ paperfixed |
|---|---|---|---|---|---|---|
| MGSM | en | 0.467 | 0.667 | 0.667 | **+0.200** | **+0.200** |
| MGSM | zh | 0.733 | 0.533 | 0.800 | −0.200 | +0.067 |
| MGSM | sw | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| MGSM | te | 0.067 | 0.067 | 0.067 | 0.000 | 0.000 |
| M-MMLU | en | 0.653 | 0.640 | 0.627 | −0.013 | −0.027 |
| M-MMLU | zh | 0.507 | 0.467 | 0.453 | −0.040 | −0.053 |
| M-MMLU | sw | 0.253 | 0.280 | 0.253 | +0.027 | 0.000 |
| M-MMLU | te | 0.280 | 0.293 | 0.280 | +0.013 | 0.000 |
| XWinograd | en | 0.720 | 0.720 | 0.720 | 0.000 | 0.000 |
| XWinograd | zh | 0.747 | 0.747 | 0.747 | 0.000 | 0.000 |

**H1 read — weak / inconclusive at 1.5B (as predicted).** Overall mean Δ ≈ 0. But a **positive
replication signal is present** in the right place: the paper's *fixed* schedule lifts MGSM
high-resource (**+0.13 mean**, en +0.20). The picture is dominated by three under-powering effects,
not a scorer bug (interventions clearly *do* move accuracy):
1. **Tiny N** — MGSM test is 15 items (each = 6.7 pp); en +0.20 / zh −0.20 are a handful of problems.
2. **Noisy tuning** — λ picked from 8 dev items overfits noise (why `alg1_tuned` < `alg1_paperfixed` on zh).
3. **Low-resource floor** — `sw/te` clean ≈ 0, so there is no headroom for the edit to recover.

This is exactly the E5 §1 prior: replication is expected to sharpen at **7B + full budget**.

## P3 — DiffPCA head-to-head (H2 / H3 / H5)

Minimal 2-language pass (`en` high-resource, `sw` low-resource). Both geometries tuned separately on
the **same** dev subsample (paired), rank-matched at \(r=10\), reported on **test** under one shared
`prompt_only` scope.

| task | lang | clean | alg1_tuned | diffpca_tuned | **DiffPCA − Alg1** (95% CI) | low-res |
|---|---|---|---|---|---|---|
| MGSM | en | 0.467 | 0.667 | 0.600 | **−0.067** (−0.333, +0.133) | |
| MGSM | sw | 0.000 | 0.000 | 0.000 | 0.000 (floored) | ✓ |
| M-MMLU | en | 0.653 | 0.640 | 0.600 | −0.040 (−0.093, +0.013) | |
| M-MMLU | sw | 0.253 | 0.280 | 0.253 | −0.027 (−0.107, +0.040) | ✓ |
| XWinograd | en | 0.720 | 0.720 | 0.720 | 0.000 | |

**H2 read — DiffPCA does *not* beat Alg1 at 1.5B (null-to-slightly-negative).** The paired
`DiffPCA − Alg1` delta is ≤ 0 on every cell (−0.067, 0, −0.040, −0.027, 0), and every CI includes 0
— so no significant separation, with the point estimates favouring **Alg1**. This directly matches
E4 (DiffPCA disentangles *worse* than Alg1 at 1.5B, H3 refuted there) and E3 (the Alg1→DiffPCA gap
is +0.100 only at 7B). The head-to-head machinery is validated; the verdict is "come back at 7B."

**H3 read — no low-resource edge (and limited power to see one).** The single low-resource cell with
any headroom (M-MMLU `sw`) shows DiffPCA −0.027 vs Alg1; MGSM `sw` is floored at 0 for all
conditions. So H3 cannot be tested at 1.5B — the low-resource thesis needs a model with non-trivial
low-resource clean accuracy.

**H5 read — uninformative here (floored operating point).** The rank sweep auto-selects a
low-resource MGSM language for the headline and got `sw`, which is at the floor: dev accuracy bounces
in the noise band (0.000–0.125) across ranks 10→100, so no climb-vs-plateau verdict is possible.
Output-language **fidelity** does rise with rank (0.75 → 1.00), the one legible signal. The rank
curve is a **plumbing artifact** at 1.5B; the real H5 test is 7B on a non-floored language.

## Findings against the pre-registered hypotheses (E5 §6)

| H | Claim | 1.5B local read | Verdict |
|---|---|---|---|
| **H1** | Alg1 improves over clean on all three benchmarks | weak/mixed; paper-fixed lifts MGSM high-res (+0.13), rest ≈ 0 or floored | **inconclusive (under-powered)** — defer to 7B |
| **H2** | DiffPCA ≥ Alg1 overall at matched rank | paired DiffPCA−Alg1 ≤ 0 on every cell (−0.067 … 0), all CIs include 0 | **negative/null at 1.5B** (favours Alg1) — matches E4/E3; defer to 7B |
| **H3** | DiffPCA edge concentrates in low-resource | MGSM `sw` floored (0); M-MMLU `sw` DiffPCA −0.027 | **untestable at 1.5B** (no low-resource headroom) |
| **H4** | Two-band schedule beats single fixed λ | tuned ≈ paper-fixed at this budget (tuning too noisy to separate them); paper-fixed actually best on MGSM | **inconclusive** |
| **H5** | Accuracy vs DiffPCA rank past 10 | rank sweep landed on floored `sw`; acc 0.000–0.125 noise, fidelity rises 0.75→1.00 with rank | **uninformative** (floored) — re-run 7B, non-floored lang |

## Pitfalls / caveats specific to this run

- **Under-powered by design.** 2–4 languages, N=15–75 test items, 8–30 dev tuning items, a coarse
  4-point λ grid. CIs are wide; single-item swings dominate MGSM. Do **not** cite these as evidence
  for or against H2/H3.
- **Low-resource floor.** MGSM `sw/te` clean ≈ 0 removes the very headroom H3 needs — the low-resource
  thesis can only be tested where the clean model has non-trivial accuracy (→ 7B).
- **XWinograd carries no low-resource language** and, at 1.5B, the prompt-only edit barely moves the
  cloze margin (Δ ≈ 0). Never fold it into an H3 claim.
- **1.5B is the wrong operating point for DiffPCA.** E3/E4 put the Alg1→DiffPCA gap at 7B (massive
  activations), not small clean models.
- **Fig E5.1 / Table E5.A have uneven language coverage across conditions.** To keep the conditions
  on identical test items, the figure notebook draws `clean` / `alg1_tuned` / `diffpca_tuned` from the
  P3 phase (the shared test split, `en sw`) and only `alg1_paperfixed` from P2 (`en zh sw te`) — so
  the paper-fixed bar averages more languages than the other three. It is *not* a like-for-like
  language average. The paired per-language deltas (P3 table above, Fig E5.2) are the honest
  comparison; the H100 re-run — every condition over every language — makes the pooled figure
  like-for-like too. (An earlier version pooled `clean` across all three phases, which mixed the P1
  full set with the P2/P3 test split and silently broke Fig E5.2's right panel; nb09 now takes each
  condition from a single consistent source.)

## What this hands to the H100 scale-out

The pipeline is **validated end-to-end**: loaders + scorers (P1 gate passed), the per-layer
Alg1/DiffPCA intervention machinery, the dev-only λ search, the paired-delta / low-resource / rank
statistics, and the P4 figure + Table E5.A generators all run and produce model-stamped artifacts.
Scale-out is a re-run, not a rewrite:

- `Config(model_name=..., n_samples=7500)`; drop `LANG_SUBSET` (restores MGSM 11 / M-MMLU 10 /
  XWinograd 5); restore the finer default λ grids (drop `SEARCH_GRIDS`) and raise `N_GEN` / `N_DEV_*`.
- Sweep Qwen2.5 {3B, **7B**} + Qwen3 {1.7B, 4B, 8B}; **7B is the priority** operating point (H2/H3/H5).
- Add each model's E3 ρ trough to `tuning.TROUGH_LAYER`; heed the massive-activation screen (angular
  DiffPCA is mandatory at 7B).
- Fill the `PAPER` constants in `09_E5_figures.ipynb` for the overlapping models to complete Table E5.A.
