# E7 — DiffPCA × operator: crossing the span and the edit on the 13-model ladder

**One line.** E5 varies the *subspace*, E6 varies the *operator*; **E7 crosses them on a
13-model ladder and asks whether span-quality and operator-quality compound** — i.e. whether the
best span (angular DiffPCA) run through the best edit (whitened-oblique / soft-shrinkage) beats
both parents, or whether the two knobs are redundant.

Prereqs: [shared_methods.md](shared_methods.md) (the population×centering factorial and notation
this reuses), [E5](E5_multibench_intervention.md) + [hyperparameter_search.md](hyperparameter_search.md)
(the three levers + dev/test discipline), [E6](E6_planb_operators.md) (the operators + the
target×operator matrix this completes). Implementation: [`src/candidates.py`](../../src/candidates.py)
(`diffpca_subspace`, `build_layer_subspaces`), [`src/operators.py`](../../src/operators.py)
(`leace_edit`/`wiener_edit` take a `basis=` param — the cross, incl. the raw crosses),
[`src/tuning.py`](../../src/tuning.py) (`coordinate_search`/**`rank_sweep_retuned`**/`layer_sweep`/
`strength_sweep`),
[`src/evaluate.py`](../../src/evaluate.py) (`aggregate` now emits `response_fidelity`/
`reasoning_fidelity`), [`src/models.py`](../../src/models.py) (`LADDER_13` + per-model decode/
loading spec). Executed results in [E7_results.md](E7_results.md).

## 1. The design matrix (target × operator)

[shared_methods §4.4](shared_methods.md#44-synthesis-the-candidates-are-one-pca-indexed-by-population--centering)
casts every span as one PCA indexed by **(population × centering)**; E6 adds a second axis, the
**operator** that consumes the span. E7 is the outer product of those two axes at matched rank
\(r = 10\): two *targets* (which span) × three *operators* (which edit). The native cells were run
in isolation by E5/E6; the two **cross** cells are new — the exact angular DiffPCA basis
*injected* into the whitened operators (`leace_edit(basis=M_s)` / `wiener_edit(basis=M_s)`), so the
span is held fixed and only the edit changes.

| target ↓ / operator → | **hard-projection** \(h-\lambda P h\) | **oblique-whitened** (LEACE) \(h-\lambda\,\Sigma^{1/2}P_{\Sigma^{-1/2}M}\Sigma^{-1/2}(h-\mu)\) | **soft-shrinkage** (Wiener) \(h-\lambda K(h-\mu)\) |
|---|---|---|---|
| **mean-span** \(M_s^{\text{mean}}\) (Alg1 Δ span) | `alg1` — native, **headline** | `leace` — native, **headline** | `wiener` — native, **headline** |
| **DiffPCA-residual-span** \(M_s^{\text{diff}}\) (angular, \(r=10\)) | `diffpca` — native, **headline** | `diffpca⊕oblique` — **NEW cross, headline** | `diffpca⊕wiener` — **NEW cross, headline** |
| **raw DiffPCA-span** \(M_s^{\text{diff-raw}}\) (non-angular, \(r=10\); non-forced only) | `diffpca_raw` — native, headline | `diffpca_raw⊕oblique` — **NEW raw cross (change #4)** | `diffpca_raw⊕wiener` — **NEW raw cross (change #4)** |
| **control** (direction-free) | `shrink` — \(h(1-\lambda\varepsilon)\), \(\varepsilon\) energy-matched to `alg1`; **reported, not headline** | | |

- **Headline arms (7 core, every model):** `clean`, `alg1`, `diffpca`, `leace`, `wiener`,
  `diffpca⊕oblique`, `diffpca⊕wiener`. The two angular crosses are `leace_edit`/`wiener_edit` with
  `basis=M_s^{diff}` (the *same* angular DiffPCA basis the `diffpca` projection arm uses) — so H5's
  compounding question is asked with the span held exactly fixed across `diffpca` →
  `diffpca⊕{oblique,wiener}`.
- **Raw-DiffPCA crosses (change #4):** `diffpca_raw⊕oblique` / `diffpca_raw⊕wiener` inject the *raw*
  (non-angular) DiffPCA basis into LEACE/Wiener — the raw-span analogue of the angular crosses, span
  held fixed against the `diffpca_raw` projection arm. Present only on the **9 non-forced models**
  (gated with `diffpca_raw` on `not angular_forced`; on the 4 massive-activation models raw DiffPCA
  collapses — the finding, not a gap).
- **Control arm:** `shrink` (the E6 §5 nonspecific control — "does removing *that much energy* help,
  or removing *language*?"). Reported alongside, never counted as a headline win.
- **Screen-only cross cells** (`wdiffpca` = whitened-*re-estimated* DiffPCA span × oblique;
  `wiener_inst` = instance-target × soft) live in the P2 cache screen only — they re-estimate a
  span rather than inject the exact one, and lost to the mean-span cells at every scale in E6
  ([E6_results P1 addendum](E6_results.md#p1-addendum--the-target--operator-matrix-completed-all-three-models)).
  **They are therefore not evaluated in E7 at all**, since P2 is off (§5 P2) — which costs nothing:
  they were never headline cells, and E6 already settled them.

## 2. Data-role discipline

> **The one rule that protects publication (three data roles + the thinking split).**
> - **Construction = parallel-MATH corpus (benchmark-disjoint).** Every span and every operator —
>   `M_s^{mean}`, the injected `M_s^{diff}`, \(\Sigma\), the ANOVA scatters — is fit on the parallel
>   MATH corpus, which is **disjoint from every benchmark** (MGSM / M-MMLU / XWinograd) — that
>   disjointness, not a MATH-internal split, is what guards the reported deltas, and all arms share
>   the same fit so paired contrasts stay fair. *(Correction, methodology audit #9: the P3/P4
>   behavioral estimators are fit on the **full** MATH corpus, not a train half; the earlier
>   "train-half" wording was aspirational. The E6-P1 probe screen fits on `n/2` while P3/P4 evaluate
>   the `n`-fit object — a screen-vs-eval asymmetry, not a leak.)*
> - **Dev = benchmark _dev_ split.** The \(\lambda\) schedule (and rank/operator selection) is
>   tuned here and **frozen** before test — the E5 §2 discipline, unchanged. Every arm tunes on
>   the *same seeded dev subsample* so the comparison is paired.
> - **Test = report only.** No lever ever sees it.
> - **Extraction is thinking-OFF; eval is thinking-ON.** The banked `n=7500` activation caches
>   were extracted with a single thinking-OFF forward pass (Zhao 2505.15257 — do **not** re-extract);
>   MGSM eval runs thinking-**ON** for the 6 reasoning models. The intervention is **prompt-only**
>   (`scope="prompt_only"`, already the code default in [`intervene.py`](../../src/intervene.py)):
>   it edits the prefill and passes the reasoning trace + answer through untouched.

This is the factorial of [shared_methods §7](shared_methods.md#7-statistical-protocol) with one
added axis; nothing about the target×operator cross relaxes it — the injected `M_s^{diff}` is fit
on the same **full parallel-MATH corpus** as the `diffpca` projection arm (audit #9), so the cross
carries no extra leakage.

## 3. Levers

The three E5 levers are **unchanged** and specified in
[hyperparameter_search.md](hyperparameter_search.md) — do not restate them here:

1. **rank \(r\)** ([lever 1](hyperparameter_search.md#lever-1--rank)) — DiffPCA-only free variable;
   the rank-matched \(r=10\) head-to-head plus the curve past 10.
2. **\(\lambda\) schedule** ([lever 2](hyperparameter_search.md#lever-2--the-per-layer-lambda-schedule-the-hard-one))
   — the two-band, four-number ablate/re-inject schedule, geometry-seeded from the E3 ρ trough.
3. **angular vs raw** ([lever 3](hyperparameter_search.md#lever-3--angular-vs-raw-diffpca)) —
   DiffPCA's PCA objective; angular is mandatory on massive-activation models.

**The NEW cross lever — operator ∈ {projection, oblique, soft} within a fixed span.** Where E5
holds the operator fixed (hard orthogonal projection) and sweeps the span, and E6 holds the span
fixed (language means) and sweeps the operator, E7 makes both free and, crucially, evaluates the
**diagonal**: the angular DiffPCA span *injected* into each operator. The mechanism is
`operators.leace_edit(basis=M_s)` / `wiener_edit(basis=M_s)` — the agnostic operators replace their
internally-estimated span with the injected `(d, 10)` DiffPCA basis (`leace` erases those exact
directions obliquely in the whitened metric; `wiener` applies per-direction \(\text{snr}/(1+\text{snr})\)
shrinkage to them). Each cell is a single per-layer `AffineEdit`, so it rides the *identical*
`tuning.coordinate_search` / band schedule / `prompt_only` scope as every other arm.

## 4. Hypotheses & gates

### Hypotheses (H1–H5)

- **H1 — capture / trough guide.** DiffPCA captures the most cross-language translation variance at
  every layer (E3), and the mid-network ρ **trough** marks maximal language↔content entanglement.
  *Read:* the per-layer diffPCA-vs-alg1 capture-ρ curve (P1) is monotone in DiffPCA's favour and the
  measured trough seeds the ablate band. *Pass:* trough measured, bands placed from it; DiffPCA
  capture ≥ Alg1 at the band layers. *Fail:* no legible trough → fall back to 0.6·depth (band
  seeding degrades, experiment still valid).
- **H2 — DiffPCA ≥ Alg1 @ \(r=10\) (low-resource edge).** At rank-matched \(r=10\), `diffpca_tuned`
  ties-or-beats `alg1_tuned` on MGSM test accuracy, with the margin concentrated in the four
  low-resource languages (bn/sw/te/th). *Pass:* paired \(\Delta(\text{diffpca}-\text{alg1}) \ge 0\)
  overall and \(>0\) on the low-resource pool with a CI excluding 0. *Fail:* \(\Delta \le 0\) (the
  1.5B/3B result — deferred to the 7B+ operating point).
- **H3 — rank curve.** DiffPCA's accuracy climbs past \(r=10\) ⇒ language identity uses \(>L-1\)
  dims (content×language interaction Alg1 cannot reach); a plateau ⇒ the structural \(L-1\) cap is
  right and Alg1 is the correct cheap default. *Read:* `tuning.rank_sweep_retuned` over the two-sided
  grid {1,2,3,5,8,10,15,20,30,50,100} with **λ re-tuned per rank** (equal footing) on **all eval
  languages**, reported on test; plus the dev-side 1-SE r\* selection (`select_rank_1se`) as the honest
  rank headline. The random-r floor is re-tuned per rank alongside. *Pass:* either a monotone climb
  **or** a clean plateau — both are informative; noise-band bounce on a floored language is
  *uninformative*, not a fail.
- **H4 — operator beats projection (dose-matched or not).** A whitened operator (`leace`/`wiener`)
  reaches **higher MGSM accuracy** than the hard projection (`alg1`) at each arm's own best λ, under
  the G3 response-fidelity guard. *Pass:* the best-λ paired delta `operator − alg1` has a CI
  excluding 0 (favourable). *Supplement (opt-in, `E6_LADDER_K=4`):* the accuracy-vs-**dose** frontier
  (dose \(= \sum_\ell \lambda_\ell^2 e_\ell\)) — a gentle operator's frontier point dominating
  `alg1`'s (≥ acc at ≤ dose) is a stronger *equal-dose* statement, logged but **not required** for the
  E7 headline (the point is more accuracy, dose-matched or not).
- **H5 — the cross compounds (or a clean null).** `diffpca⊕oblique` / `diffpca⊕wiener` (and the raw
  crosses) beat **both** parents — the DiffPCA projection (same span, worse operator) **and** the
  native `leace`/`wiener` (better operator, worse span) — on the **best-λ raw-accuracy** read.
  *Pass:* a cross cell beats both parents (gate G4, CI-based IUT at the rung −1 best-λ point).
  *Fail (a real result):* the cross ≈ max(parents) ⇒ span-quality and operator-quality are
  **redundant**, not compounding; \(<\) either parent ⇒ they *interfere*. (Dose stays logged so the
  equal-dose version remains available.)

### Gates (G0–G4)

> **The G4/H4/H5 pass rules below are CI-based, not point-estimate dominance, and the H2/H3
> low-resource CIs are problem-cluster bootstrapped — see [E7_results §Methodology audit](E7_results.md#methodology-audit-fable-2026-07-13--analysis-plan-corrections-before-the-h100-run)
> for the exact decision rules (`evaluate.iut_cross_verdict` / `classify_crosses`), the test-side
> dose frontier, the rank dose+random-floor read, and the deferred confirmatory-family / FLORES
> controls. Do not fill a verdict from a dev-searchlog frontier.**
>
> **E7 default read-out (change #5).** G4/H4/H5 are read at the **best-λ (rung −1)** verdict — each
> operator/cross vs the hard-projection incumbent at each arm's own best λ, CI-based IUT under the G3
> fidelity guard — because the point is that LEACE/Wiener (+ crosses) reach higher accuracy,
> *dose-matched or not*. The matched-dose ladder is **off by default** (`E6_LADDER_K=1`); dose is
> still logged on `agg`/`searchlog`. Set `E6_LADDER_K=4` to re-enable the ladder as the equal-dose
> supplement.

| gate | condition | pass / fail |
|---|---|---|
| **G0 — sanity floor** | clean hi-resource MGSM (en/de/es/fr) mean ≥ **0.4** on this model | **fail ⇒ stop the model.** A floored clean baseline is a template/parse mismatch, not a result (the silent-floor bug — [cluster_runplan §8](cluster_runplan.md)). **Automated in-chain (2026-07-17):** `e5_scaleout.py` runs `smoke_model.py --n-shot 8` per model before P1 and a FAIL stops that model (`--no-smoke` restores the manual behavior). |
| **G1 — cache-screen promotion** | on the P2 λ=1 probe frontier, an operator ties-or-beats `alg1` language-removal at lower edit energy | operators failing here would be dropped before GPU eval. **NOT produced by default** — P2 is opt-in and off (§5 P2), so E7 evaluates the full arm set unscreened. This costs GPU time, not validity: G1 is an economiser, and no reported arm depends on it. |
| **G2 — angular guardrail** | massive-activation ratio ≥ ~**1000×** ⇒ `angular="forced"`; screen every model with `extract.print_massive_activation_report` | forced models eval **only** angular DiffPCA; a raw fit on a flagged model is invalid (DiffPCA collapses below Alg1). Transports **failed** this class of guardrail at 1.5B and are dropped. |
| **G3 — fidelity (no collapse)** | accuracy is **not** bought by output-language collapse — `tuning._fidelity` / `pareto_front` keep response fidelity as the Pareto second axis | an arm that lifts accuracy while driving `response_fidelity` down is **not** a win; re-anchor (\(\lambda_{\text{high}}\)) or reject. |
| **G4 — cross compounds** | a cross cell counts as a win **only if** it beats **both** parents at the **best-λ (rung −1)** point at equal-or-better fidelity (CI-based IUT; matched-dose ladder is the opt-in supplement, `E6_LADDER_K=4`) | otherwise it is reported as *redundant* (≈ best parent) or *interfering* (< a parent) — H5's null branch. |

## 5. Phases (P0–P4 as designed; **P1/P3/P4 executed**)

The 5-stage per-model DOE front-loads cheap cache-only screens so GPU budget hits only survivors.

> **What the driver actually chains (2026-07-16).** [`scripts/e5_scaleout.py`](../../scripts/e5_scaleout.py)
> (`--tier non-thinking|reasoning|all`) runs **P0 → P1 → P3 → P4** and *only* those:
> `smoke_model.py` (G0 gate; FAIL stops the model, `--no-smoke` skips) → nb04 + `extract_trough.py`
> → nb06/07/08/09 → `e6_phase2_behavioral.py`. **P2 is opt-in and off** (`--with-screen`). The phase specs below are the
> design; the notes on P0/P2 say what is executed. Every artifact is model-stamped
> (`<tag>` = `name.split("/")[-1]`).

### P0 — Setup / angular guardrail (S0, no eval)
- **Runner:** [`scripts/smoke_model.py`](../../scripts/smoke_model.py) `--model <id>` +
  `extract.print_massive_activation_report`.
- **Does:** architecture assertion (`model.model.layers` — catches GLM-Z1/internlm arch);
  template dump (thinking `<think>` boundary); massive-coordinate report → **G2** angular decision
  *without* eval; a tiny clean hi-resource MGSM → **G0** floor; EOS-before-cap check.
- **Artifacts:** stdout preflight. **Gate: G0, G2.**
- > **CHAINED (2026-07-17).** `e5_scaleout.py --smoke` (the default) runs `smoke_model.py
  > --n-shot 8` per model before P1; rc≠0 (arch assert or a floored G0) **stops that model's
  > chain**. `--no-smoke` restores the manual behavior; the post-hoc check (clean hi-resource
  > en/de/es/fr mean in `results/E5/<tag>/E5_phase1_clean_agg_<tag>.csv` ≥ 0.4) remains valid either way. **G2 does not
  > depend on it** — `angular="forced"` is already pinned per model in
  > [`src/models.py`](../../src/models.py)'s registry, not decided at runtime.

### P1 — Trough / ρ (S1)
- **Runner:** [`notebooks/04_E3_residuals.ipynb`](../../notebooks/04_E3_residuals.ipynb) →
  [`scripts/extract_trough.py`](../../scripts/extract_trough.py).
- **Does:** measures the E3 mid-network ρ trough at the run's \(n\); writes it so band placement
  seeds from the *measurement* (`E5_TROUGH_JSON`) rather than the `n=512` `TROUGH_LAYER` dict /
  0.6·depth fallback. Also yields the diffPCA-vs-alg1 capture-ρ curve (**H1**).
- **Artifacts:** `results/shared/trough_<tag>.json`. **Feeds:** every downstream λ band.

### P2 — Cache-only screen (S2, no GPU) — **OPT-IN, OFF BY DEFAULT**
- **Runner:** [`scripts/e6_phase01_operators.py`](../../scripts/e6_phase01_operators.py) `--models <id>`,
  only with `e5_scaleout.py --with-screen`.
- **Does:** the D-battery (ANOVA split, SNR spectra, massive loadings, pivot convergence) + the
  E4-P2 probe frontier for {`alg1`,`diffpca`,`leace`,`wiener`,`shrink`,`wdiffpca`,`wiener_inst`} at
  λ=1, plus a rank pre-screen.
- **Artifacts:** `results/E6/<tag>/E6_phase0_{anova,snr,massive,pivot}_<tag>.csv`,
  `results/E6/<tag>/E6_phase1_frontier_<tag>.csv`. **Gate: G1.**
- > **Dropped from the E7 chain (2026-07-16), for three independent reasons.** (1) **It gated
  > nothing:** it was chained *after* `e6_phase2_behavioral.py`, so its "prune before eval" verdict
  > arrived after the eval it would prune. (2) **Nothing reads it:** no code in the repo consumes any
  > of its five artifacts — only prose in `docs/` cites them. (3) **It cannot run as banked:** it
  > hardcodes `n_samples=512` (deliberate — the cheap screen; §2's "screen-vs-eval asymmetry, not a
  > leak"), i.e. a *different* cache from the n=7500 the drivers pull, and **no n=512 caches are
  > banked** — on a miss `load_or_extract_acts(device="cpu")` falls through to a **CPU re-extraction**
  > (a hang) despite `--skip-extract`. Re-enable only with n=512 caches staged; do **not** "fix" the
  > 512 to `E5_N_SAMPLES` (that would silently change what G1 measures and make the screen cost more
  > than the eval). **No reported arm or headline depends on P2.**

### P3 — DiffPCA behavioral (S3)
- **Runner:** [`notebooks/08_E5_diffpca_headtohead.ipynb`](../../notebooks/08_E5_diffpca_headtohead.ipynb).
- **Does:** clean + {`alg1`,`diffpca`,`none`,`pooled`,`random`}, each λ-tuned on dev
  (`coordinate_search`), paired on test MGSM; the **unified** `rank_sweep_retuned` (**H3**) — λ
  **re-tuned per rank** over the two-sided grid {1,2,3,5,8,10,15,20,30,50,100} on **all eval
  languages**, reported on test, plus the dev 1-SE r\* selection (folded in — no separate manual
  below-10 script) **and the §4a′ rank-invest pass** (2026-07-17: full optuna re-tunes, search-
  matched to the §2 incumbents, spent only at ranks whose *dev* curve beats r=10 —
  `E7_RANK_INVEST{,_TOPK}`). Also the two Fig-clone sweeps:
  `tuning.strength_sweep` (signed λ, `LAM_SWEEP_SYMMETRIC` −0.4..+0.4 — the Fig-3 axis) and
  `tuning.layer_sweep` (band-start over depth — the Fig-4 axis). All nb08 searches run λ windows
  range-aligned with P4's projection ranges + **boundary-triggered escalation** (a dose-ceiling-
  pinned argmax widens its window one side at a time, ≤`E7_ESCALATE` passes; projection λ_mid is
  hard-capped at the λ=1 reflection wall — see the execution-flow doc §4/Q5).
- **Artifacts:** `results/E5/<tag>/E5_phase3_diffpca_{agg,paired,searchlog,rankcurve}_<tag>.csv`,
  `results/E5/<tag>/E5_phase3_rankinvest{,_paired}_<tag>.csv` (conditional — absent when no rank beats r=10
  on dev), `results/E5/<tag>/E5_layer_sweep_<tag>.csv`, `results/E5/<tag>/E5_strength_sweep_<tag>.csv`. **Gate: G3.**

### P4 — Operators × DiffPCA full matrix + north-star (S4)
- **Runner:** [`scripts/e6_phase2_behavioral.py`](../../scripts/e6_phase2_behavioral.py) (extended
  `geoms`/`GRIDS_BY_ARM` with the angular **and** raw cross arms).
- **Does:** the full §1 target×operator matrix — `clean`, `alg1`, `diffpca`, `leace`, `wiener`,
  `diffpca⊕oblique`, `diffpca⊕wiener`, `shrink`, **plus the two raw crosses** `diffpca_raw⊕oblique`
  / `diffpca_raw⊕wiener` (non-forced models only) — every arm **dose-annotated**
  (\(\sum_\ell \lambda_\ell^2 e_\ell\), `operators.edit_energy`), per-arm λ grids **with per-arm
  escalation caps** (`CAPS_BY_ARM`: projection λ_mid capped at the 1.0 reflection wall, gentle arms
  may escalate to 2.25; `E6_ESCALATE=0` disables), paired deltas
  vs both parents + clean on test. **Headline read-out = the best-λ raw-accuracy verdict** (each
  operator/cross − the hard-projection incumbent, at each arm's own best λ) under the G3 response-
  fidelity guard — **dose-matched or not** (`E6_LADDER_K=1` disables the matched-dose ladder;
  `tuning.pareto_front` is the acc-vs-**fidelity** guard, not dose). Dose stays a logged column for
  post-hoc unpacking, but does **not** gate a win.
- **Artifacts:** `results/E6/<tag>/E6_phase2_{items,agg,paired,searchlog,crossverdict}_<tag>.csv` (agg +
  searchlog carry `dose`). **Gate: G4 (H5) — read at the best-λ (rung −1) verdict.**

## 6. The 13-model ladder + thinking protocol

From [`src/models.py`](../../src/models.py) (`LADDER_13 = NON_THINKING_7 + REASONING_6`). Tier 1
(non-thinking, greedy) lands + validates the pipeline cheaply; Tier 2 (reasoning) adds thinking-ON
eval + sampling.

| model | family | reasoning? | layers×\(d\) | massive ratio | angular | max-new-tokens | decode |
|---|---|---|---|---|---|---|---|
| Qwen2.5-1.5B-Instruct | Qwen2.5 | no | 28×1536 | — | default | 512 | greedy |
| Qwen2.5-3B-Instruct | Qwen2.5 | no | 36×2048 | — | default | 512 | greedy |
| Qwen2.5-7B-Instruct | Qwen2.5 | no | 28×3584 | ~1000× | **forced** | 512 | greedy |
| Llama-3.1-8B-Instruct | Llama | no | 32×4096 | 86× | default | 512 | greedy |
| Mistral-7B-Instruct-v0.3 | Mistral | no | 32×4096 | — | default | 512 | greedy |
| Phi-3.5-mini-instruct | Phi | no | 32×3072 | — | default | 512 | greedy |
| gemma-2-2b-it | Gemma | no | 26×2304 | — | default | 512 | greedy |
| Qwen3-1.7B | Qwen3 | **yes** | 28×2048 | — | default | 16384 | samp 0.6/0.95/k20 |
| Qwen3-4B | Qwen3 | **yes** | 36×2560 | — | default | 16384 | samp 0.6/0.95/k20 |
| Qwen3-8B | Qwen3 | **yes** | 36×4096 | ~1000× | **forced** | 16384 | samp 0.6/0.95/k20 |
| GLM-Z1-9B-0414 | GLM | **yes** | 40×4096 | 345× | default | 16384 | samp 0.6/0.95 |
| DeepSeek-R1-Distill-Qwen-7B | R1-distill | **yes** | 28×3584 | ~1000× | **forced** | 16384 | samp 0.6/0.95 |
| DeepSeek-R1-Distill-Qwen-14B | R1-distill | **yes** | 48×5120 | ~1000× | **forced** | 16384 (`fit=quant4bit`) | samp 0.6/0.95 |

**Thinking-mode protocol (Zhao et al. 2505.15257 — confirmed against their code).**
- **Extraction = thinking-OFF** single forward pass (banked; do not re-extract). Reasoning models
  whose template can't disable thinking (GLM-Z1, R1) end at `<think>` — still a valid single pass.
- **MGSM eval = thinking-ON** for the 6 reasoning models, **prompt-only** intervention. Non-reasoning
  models eval direct-answer.
- **Decoding.** Non-reasoning: **greedy** (`do_sample=False`) — Zhao's `main_generate_steering_task.py`
  default (`temperature=0` = argmax), max power for paired deltas. Reasoning: **sampling, single
  sample + fixed seed** (`GEN_SEED=0`; Zhao's `r1-7b_mgsm.sh` override) — Qwen3 `temp 0.6 / top_p 0.95
  / top_k 20`; R1 · GLM-Z1 `temp 0.6 / top_p 0.95`.
- **Token cap.** Non-reasoning ≥512 (never 256 — differential-truncation risk); reasoning `16384`
  ceiling + EOS early-stop (trimmable via `E5_REASON_MAX_NEW_TOKENS`).
- **Answer parse.** `scoring.strip_reasoning` drops everything up to the last `</think>` before
  `extract_mgsm_answer`, so a number from the reasoning trace is never scored; a truncated
  (unclosed) trace scores nothing.

## 7. Reproduction map — Zhao Table 1 / Fig 3 / Fig 4

Verified against Zhao's own code; this is the intent-preserving map from their artifacts to ours,
plus the (small, additive) code additions that close the gaps.

| Zhao artifact | What it is | Our source (artifact → columns) | Status |
|---|---|---|---|
| **Table 1** | per-lang MGSM acc (11 langs; High/Mid/Low) + **AVG** + parenthetical **response fidelity**, before/after | `E5_phase3_diffpca_paired_*` / `E6_phase2_paired_*` per-lang `correct`; `evaluate.aggregate` (`acc`, `response_fidelity`) + `low_resource_summary`; AVG = mean over the 11 langs (`bn de en es fr ja ru sw te th zh`; Zhao "Jp" = ja) | ✅ **reproducible** — all 11 langs present, AVG computable |
| **Fig 3** | acc + **reasoning fidelity** + **response fidelity** vs **ablation strength** (signed λ, −0.4..+0.4) | `E5_strength_sweep_*` via `tuning.strength_sweep` on `LAM_SWEEP_SYMMETRIC` (single signed ablate band; strength 0 = clean); three curves from `acc` / `reasoning_fidelity` / `fidelity` | ⚠️ closed by additions 1 + 3 |
| **Fig 4** | same three curves vs **starting layer index** | `E5_layer_sweep_*` via `tuning.layer_sweep` (band-start sweep at frozen λ) | ⚠️ closed by additions 1 + 2 |

**Additions required to close the gaps (all shipped, all additive):**
1. **Two-fidelity logging.** `evaluate._run_generative` splits each decode at `</think>` into
   `(trace, answer)`, computes `response_lang = detlang(answer)` **and** `reasoning_lang =
   detlang(trace)` before discarding the trace (stores the two ISO codes, not the GB-scale trace);
   `evaluate.aggregate` emits `response_fidelity` (Zhao `rep_fidelity`) and `reasoning_fidelity`
   (Zhao `rea_fidelity`). **Response fidelity stays the tuning objective** (`tuning._fidelity`,
   matching Zhao's guardrail and E5 §7).
2. **`tuning.layer_sweep`** (Fig 4) — mirrors `rank_sweep`: sweeps the ablate band's start layer at
   the frozen λ\* + fixed width, scoring acc + both fidelities; returns the full curve.
3. **`tuning.strength_sweep` + `LAM_SWEEP_SYMMETRIC`** (Fig 3) — one signed λ on a single band across
   {−0.4..+0.4}, so the Fig-3 x-axis ("proportion removed (+) / injected (−)") matches Zhao exactly
   rather than stitching the coordinate search's asymmetric two-band grid.

> **Data role — all three sensitivity curves report on TEST.** The rank (Fig E5.3), strength
> (Fig 3), and layer (Fig 4) curves are *reported results*, so — exactly like the head-to-head — they
> are evaluated on the **held-out test split** at the **dev-tuned frozen λ\*** (tune-on-dev /
> report-on-test; `hyperparameter_search.md`). A dev curve would be optimistically biased (dev is
> where λ\* was tuned). There is **no test peeking**: the headline is the rank-matched **r=10** point,
> never a rank/strength/layer chosen off these curves — any argmax is *descriptive only*. The dev
> **search logs** (`E5_*_searchlog`, which drive the λ-frontier Fig E5.4) stay dev: that is the
> *selection* surface, correctly kept distinct from the reported curves. (All three are wired this
> way: the rank curve in nb08 §4, and — since 2026-07-17 — `strength_sweep`/`layer_sweep` in
> **nb08 §6**, evaluated on the test split at the frozen dev-tuned λ\*, both geometries,
> `E7_SWEEP_LANGS`-trimmable.)

> **`reasoning_fidelity` is emitted _iff_ `spec.is_reasoning` and a `</think>` trace was present.**
> Non-reasoning models have no trace ⇒ `reasoning_fidelity` is null (**not** computed). This matches
> Zhao exactly: their Fig-3 **Qwen2.5-7B-Instruct panel has no reasoning-fidelity (green) line** — the
> green curve appears only for reasoning models (R1-Distill, QwQ). So the two-fidelity plot carries
> both curves for the 6 reasoning models and only the response curve for the 7 non-reasoning ones.

## 8. Pitfalls & controls

- **Dose is logged, not gated (E7 read-out).** At equal λ the operators' edit energies differ
  **10–40×**, and λ=1 is the gentle operators' *designed* operating point while it is destructive for
  the hard projection. **Policy:** per-arm λ grids (`alg1`/`shrink` keep the paper-adjacent grid;
  `leace`/`wiener`/crosses search λ ≥ 1), and every searchlog row + frozen spec carries its **dose**
  \(\sum_\ell \lambda_\ell^2 e_\ell\) (`operators.edit_energy`) for post-hoc unpacking. The headline
  is the **best-λ raw-accuracy** comparison (each operator/cross vs the hard-projection incumbent, at
  each arm's own best λ) under the G3 response-fidelity guard — the point is that LEACE/Wiener/crosses
  reach higher MGSM accuracy, **dose-matched or not** (`E6_LADDER_K=1` turns off the matched-dose
  ladder; dose remains available in the CSVs to slice later).
- **dev/test leakage.** \(M_s\), the injected \(M_s^{diff}\), Σ, and the scatters are all fit on the
  **full parallel-MATH corpus** (benchmark-disjoint); λ/rank/operator selection touches dev only; test
  is report-only. The cross injects a *MATH-fit* basis — no extra leakage vs the `diffpca` projection arm.
- **Thinking-mode eval variance.** A high token cap (16384) avoids **differential truncation** (an
  aggressive ablation rambles longer → clipped before the answer more often than a gentle edit,
  which would bias the paired delta toward the gentle arm); `strip_reasoning` removes the trace
  before scoring; a **fixed generation seed** makes the single-sample paired delta reproducible.
- **Massive-activation angular guardrail (per model).** Screen every model
  (`print_massive_activation_report`); ratio ≥ ~1000× ⇒ `angular="forced"` (Qwen2.5-7B, Qwen3-8B,
  R1-7B/14B). Eval keeps `diffpca_subspace(angular=True)` **everywhere** for cross-model comparability.
- **Exclusivity is not violated.** Each cross cell is a *single* per-layer `AffineEdit` (not chained
  hooks), so it satisfies `tuning._is_affine`/`_final_spec`'s one-edit-per-layer constraint exactly
  like every other arm.
- **Rank fairness.** Each cross injects its DiffPCA basis at **\(r=10\)** — the same rank as the
  `diffpca` projection arm and the \(L-1\) mean-span rank — so the H5 comparison turns *only* the
  operator, never the rank. (The raw crosses inject the **raw** \(r=10\) DiffPCA basis, matched to the
  `diffpca_raw` projection arm.)
- **Controls (reported, not headline):** `shrink` (energy-matched nonspecific), `random`/`pooled`
  span floors, `paper_fixed_schedule` (the labeled fixed-λ baseline for H4). **Dropped / opt-in:**
  transports (failed the G2-class guardrail at 1.5B — `e5_scaleout.py --with-transports` re-enables),
  `all_steps` scope (a separate labeled follow-up, not the E7 default).

## 9. Status / roadmap

The **executed** chain is P0 → P1 → P3 → P4 (P0 chained 2026-07-17; `--no-smoke` opts out). P2 is
opt-in/off (§5), outside the critical path.

- [ ] **P1** — trough measured per model (`trough_<tag>.json`); diffPCA-vs-alg1 capture-ρ curve (H1).
- [ ] **P3** — DiffPCA behavioral (nb08): paired diffpca−alg1 (H2), the unified retuned rank curve
  (λ re-tuned per rank, both sides of 10, all langs; H3), Fig-3 strength sweep + Fig-4 layer sweep.
- [ ] **P4** — operators×DiffPCA full matrix incl. the two raw crosses (`e6_phase2_behavioral.py`);
  best-λ raw-accuracy G4 verdict on the crosses at equal-or-better fidelity (H5), dose logged.
- [ ] **G0 (chained)** — `e5_scaleout.py` runs `smoke_model.py --n-shot 8` per model (FAIL stops the
  model; `--no-smoke` opts out). Post-hoc cross-check: clean en/de/es/fr MGSM mean in
  `E5_phase1_clean_agg_<tag>.csv` ≥ 0.4.
- *(not run)* **P0** as a chained phase, **P2 / G1** (`--with-screen`, off — §5 P2).
- **Tier 1 (7 non-thinking)** lands + validates Parts A–E cheaply (greedy, no thinking variance) —
  the primary correctness bar; **Tier 2 (6 reasoning)** adds thinking-ON eval (Qwen3 redo +
  GLM-Z1/R1 first runs; the 14B loads native bf16 on a ≥48 GB card — no 4-bit needed. The reasoning
  tier does **not** fit the 4×24 GB g5/g6 box used for tier 1).

**Done when** P1/P3/P4 exist for all 13 models with the **G0 floor gated in-chain (or checked manually under --no-smoke)** and the G2
angular decision honoured (it is pinned in the `models.py` registry, not measured at runtime); P3
gives paired diffpca−alg1 deltas + the unified retuned rank curve (all 13 models); P4 gives the full
target×operator matrix (incl. the two raw crosses) with the **best-λ raw-accuracy** G4 verdict on
whether each cross compounds, is redundant, or interferes — dose logged for later unpacking,
**nulls are results, record them.** G1 is **not** a done-criterion: it was an economiser that gated
nothing, and no reported arm depends on it.

## Related
- [shared_methods.md](shared_methods.md) — the population×centering factorial, notation, metrics,
  statistical protocol E7 reuses.
- [hyperparameter_search.md](hyperparameter_search.md) — the three levers (rank / λ-schedule /
  angular) and the dev/test discipline (do not restate).
- [E6_planb_operators.md](E6_planb_operators.md) — the operators (LEACE / Wiener / shrink) and the
  target×operator matrix E7 crosses; [E6_results.md](E6_results.md) for the screened cells.
- [cluster_runplan.md](cluster_runplan.md) — cache locations, g5.12xlarge sizing, thinking protocol,
  first-run sanity (G0).
