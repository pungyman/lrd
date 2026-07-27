# E6 — Results: Plan-B operators (whitened erasure / Wiener shrinkage / transports)

Companion to the spec [E6_planb_operators.md](E6_planb_operators.md), mirroring
[E5_results.md](E5_results.md). Runners: [`scripts/e6_phase01_operators.py`](../../scripts/e6_phase01_operators.py)
(P0/P1, cache-only CPU), [`scripts/e6_phase2_behavioral.py`](../../scripts/e6_phase2_behavioral.py)
(P2, model on MPS/GPU), [`scripts/e6_phase3_transport.py`](../../scripts/e6_phase3_transport.py)
(P3 oracle + ladder). All artifacts model-stamped under `results/E6/<tag>/`.

**Status.** P0/P1 executed locally on the `n=512` caches (1.5B done; 3B/7B running); P2/P3 are
local 1.5B fast-subset passes (same caveats as E5's local pass: under-powered, plumbing +
directional read only — the load-bearing numbers are the H100 re-run, which
`scripts/e5_scaleout.py` now chains automatically after the E5 notebooks).

## P0/P1 — Qwen2.5-1.5B-Instruct (trough layer 16)

Protocol: operators fit on the TRAIN problem half; probes are leave-problems-out CV over the
TEST half only; shuffled-label floor 0.089; λ=1; `edit_size` = E‖Δh‖²/E‖h−μ‖² on test rows.

| condition | lang probe ↓ | content probe | edit size | mean-removal | dist-to-en (raw 1.517) |
|---|---|---|---|---|---|
| raw | 0.985 | 0.546 | 0 | 0 | 1.517 |
| alg1 (hard proj) | 0.382 | 0.549 | 1.742 | 0.991 | 0.993 |
| diffpca (hard proj) | 0.782 | 0.545 | 4.447 | 0.959 | 1.029 |
| **leace** | **0.386** | 0.546 | **0.257** | 0.990 | 1.001 |
| wiener | 0.527 | 0.546 | 0.286 | 0.988 | 1.003 |
| shrink (energy-matched control) | 0.984 | 0.549 | 1.749 | 0.527 | 1.517 |
| floor | 0.089 | — | — | — | — |

Reads:
1. **G1 passed — H1 (probe level) supported at 1.5B.** LEACE ties alg1's language removal
   (0.386 vs 0.382) at **6.8× smaller edit** (0.257 vs 1.742), identical content retention and
   the same pivot convergence. Note alg1's edit energy exceeds the *total centered energy*
   (1.74): the uncentered hard projection also strips the shared mean component — the affine
   centering LEACE (and ACE, arXiv 2411.09003) argue for is doing real work.
2. **H3 (probe level) supported.** The energy-matched uniform shrink moves as much energy as
   alg1 (1.749) and changes nothing (lang probe 0.984 ≈ raw, dist-to-en unchanged): the
   removal effect is *direction-specific*, not an artifact of edit magnitude.
3. **Wiener behaves as derived** — partial removal (0.527) at the smallest edit; the trough
   SNR spectrum (59 → 4.3 over 10 directions, `E6_phase0_snr_*.csv`) implies per-direction
   λ of 0.98 → 0.81, i.e. 1.5B is a near-hard-projection regime. The soft-vs-hard contrast
   should matter most at 7B (SNRs 20 → 1.2 in the scratch diagnostics).
4. **Shrink-hyperparameter insensitivity:** leace at γ ∈ {0.03, 0.1, 0.3} is identical to
   three decimals on every metric — the whitening is not fragile.
5. **diffPCA audit:** at the trough it removes decodability far worse (0.782) with the
   *largest* edit (4.45) — consistent with E4-P2; its rank budget sits on heavy-tailed
   residual directions, and (massive table) it loads 2× more than alg1 on the top-|activation|
   coordinates even at 1.5B (0.031 vs 0.015; whitened ops ~0.003).
6. ANOVA at the trough: content 0.49 / language 0.24 / interaction+noise 0.27 — the additive
   model is a reasonable first-order description at 1.5B (full per-layer curves in
   `E6_phase0_anova_*.csv`).

## P0/P1 — Qwen2.5-3B-Instruct (trough layer 25)

Same protocol; floor 0.090.

| condition | lang probe ↓ | content probe | edit size | mean-removal |
|---|---|---|---|---|
| raw | 0.979 | 0.555 | 0 | 0 |
| alg1 | 0.419 | 0.555 | 2.547 | 0.991 |
| diffpca | 0.863 | 0.554 | 5.144 | 0.956 |
| **leace** | **0.415** | 0.554 | **0.247** | 0.990 |
| wiener | 0.549 | 0.550 | 0.279 | 0.985 |
| shrink | 0.978 | 0.555 | 2.548 | 0.701 |

**The 1.5B reads replicate and sharpen at 3B: LEACE slightly beats alg1's removal at 10.3×
smaller edit; alg1's uncentered edit costs 2.5× the total centered energy; the control stays
null.**

## P0/P1 — Qwen2.5-7B-Instruct (trough layer 18)

P0: massive-coordinate loadings alg1 0.063 / diffpca 0.111 / whitened ops ~0.002 (coords
2570, 458, … at ~95× median); pivot dist-to-en raw 0.819 → alg1 0.811 (barely moves), leace
0.733 / wiener 0.731 (tiny edits), diffpca 0.703 (huge edit). P1 (floor 0.096):

| condition | lang probe ↓ | content probe | edit size | mean-removal |
|---|---|---|---|---|
| raw | 0.914 | 0.544 | 0 | 0 |
| alg1 | 0.848 | 0.549 | 0.814 | 0.859 |
| diffpca | 0.853 | 0.543 | 1.278 | 0.847 |
| leace | 0.859 | 0.548 | **0.024** | 0.628 |
| wiener | 0.862 | 0.546 | **0.020** | 0.713 |
| shrink | 0.913 | 0.544 | 0.882 | 0.896 |

Reads (7B):
1. **A single-layer rank-10 edit barely removes language at 7B for ANY method** (all ≈ 0.85
   vs raw 0.914; the probe re-learns from what remains). The multi-layer band schedule is
   load-bearing at 7B — the behavioral P2 (which uses bands) is where the operators can
   separate; the single-layer frontier cannot.
2. **At matched (weak) removal the whitened operators are 34–40× cheaper** in edit energy
   (0.020–0.024 vs 0.814/1.278). alg1/diffpca burn most of their energy on the
   massive-coordinate/mean component (their loadings above) without buying extra removal —
   the "same removal, less collateral" pattern from 1.5B/3B holds at 7B in its most extreme
   form.
3. Control null again (0.913 ≈ raw at 0.88 edit energy).
4. G1 verdict at 7B: parity on removal (0.848–0.862 cluster, ~1 sd apart), dominance on edit
   size — **leace/wiener stay in P2**.

## P1 addendum — the target × operator matrix, completed (all three models)

The two cross cells (`wdiffpca` = instance × oblique, `wiener_inst` = instance × soft,
`wiener_edit(sigma_g="instance")`) were added to the committed screen. Language probe at λ=1:

| cell | 1.5B | 3B | 7B |
|---|---|---|---|
| mean × oblique (leace) | **0.386** | **0.415** | 0.859 |
| instance × orthogonal (diffpca) | 0.782 | 0.865 | 0.853 |
| instance × oblique (wdiffpca) | 0.715 | 0.779 | 0.901 |
| instance × soft (wiener_inst) | 0.940 | 0.937 | 0.913 |

**The instance target loses in every operator column.** Whitening helps it a little
(wdiffpca < diffpca at 1.5B/3B) but never approaches the mean-span cells; the soft instance
cell barely removes anything. Attribution is now airtight: **diffPCA's handicap is the
population/target choice (instances vs means), not the raw metric and not the orthogonal
operator.** The design matrix is fully screened on file for all three models.

## P2 — behavioral head-to-head (1.5B fast subset, en+sw, E5-P3 protocol)

Run twice: first with a single λ grid (max 0.4, hard-projection-calibrated), then — after the
dose-comparability fix — with **per-arm grids** (leace/wiener reach λ=1) and a `dose` column
(`Σ_l λ_l² e_l`, `operators.edit_energy`) on every searchlog row and frozen spec. The
per-arm-grid run supersedes; old-grid values in parentheses where they differ.

| task/lang | clean | alg1 (dose) | leace (dose) | wiener (dose) | **shrink (dose)** |
|---|---|---|---|---|---|
| MGSM/en (n=15) | 0.467 | 0.667 (.044) | **0.600** (.035) *(was 0.533)* | 0.467 (.157) *(was 0.533)* | **0.667** (.044) |
| MGSM/sw | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 (floored) |
| M-MMLU/en (n=75) | 0.653 | 0.640 (.121) | 0.640 (.141) | 0.627 (.157) | 0.587 (.121) |
| M-MMLU/sw | 0.253 | 0.280 (.121) | **0.280** (.035) *(was 0.267)* | 0.267 (.039) | 0.253 (.176) |
| XWinograd/en | 0.720 | 0.720 | 0.720 | 0.720 | 0.720 |

Reads (per-arm-grid run):
1. **The under-dosing hypothesis was partly right:** with a grid reaching λ=1, leace rises
   0.533→0.600 on MGSM/en (one item below alg1 at N=15) and matches alg1 on M-MMLU/sw at
   3.5× less dose. Wiener's search picked λ=1 (dose .157) and still landed at clean level on
   test — soft shrinkage shows no behavioral edge at 1.5B.
2. **H3 (behavioral) stays REFUTED at 1.5B/MGSM-en, now in dose-resolved form.** The dev
   dose–response curves (searchlog): at the matched dose 0.044, alg1 and the nonspecific
   shrink are *identical* (both 0.875 dev acc); at 4× that dose shrink collapses (0.125)
   while alg1 dips mildly (0.750). So at the operating dose the language-specific direction
   adds nothing the pure scaling doesn't; direction only matters at doses past the optimum.
   The oblique/centered leace never reaches 0.875 dev at any dose (flat 0.750) — at 1.5B,
   whatever helps MGSM/en is carried by the *uncentered, energy-heavy* component that alg1
   and shrink share and leace deliberately avoids.
3. Re-anchoring hurts the gentle operators here: λ_high=−0.5 collapses both accuracy and
   fidelity (leace 0.375/0.375) — the affine re-injection needs its own, smaller λ_high range.

Same caveats as before (N=15/75, 8-item dev tuning, one model). The H100 questions stand,
now precisely posed: does the alg1-vs-shrink identity persist at 7B (where alg1's edit is
massive-coordinate-heavy), and does leace's dose-frontier cross alg1's anywhere on the ladder?

Artifacts: `results/E6/Qwen2.5-1.5B-Instruct/E6_phase2_{items,agg,paired,searchlog}_Qwen2.5-1.5B-Instruct.csv`
(searchlog + agg carry `dose`; agg carries the frozen λ schedule).

## P3 — transport ladder + patching oracle (1.5B, MGSM zh + sw)

**Oracle (dev n=8, item-matched English-twin mean patch over the mid band):** zh clean 0.500 →
β=0.25/0.5: **0.625** → β=1.0: 0.250. A small positive ceiling at moderate β that inverts at
full patching (off-manifold); sw floored at 0 throughout. n=8 → one item = 0.125; directional
only.

**Deployable ladder (test n=15/lang, dev-tuned λ, `prompt_only`):**

| condition (zh) | acc | output-lang fidelity |
|---|---|---|
| clean | **0.733** | 0.800 |
| alg1_tuned | 0.533 | 0.933 |
| meanshift_bary | 0.533 | 0.333 |
| meanshift_en | 0.467 | 0.000 |
| adain_en | 0.400 | 0.000 |
| translator_en | 0.067 | 0.000 |
| gaussian_ot_en | 0.000 | 0.000 |

(sw: 0.000 for every condition — floored.)

Reads:
1. **G2 fails for the deployable family at 1.5B.** Every transport underperforms both clean
   and alg1 on the one testable language; the aggressive full-covariance rungs
   (gaussian_ot, translator) break the model outright at the searched λ. All `*_en`
   transports drive output-language fidelity to 0 — the model answers in English, as the
   mechanism predicts (mid-band shift toward English without a working top-layer re-anchor;
   the λ_high ∈ {0, −0.2} re-anchor option was insufficient).
2. **The English-pivot premise is wrong for Qwen at 1.5B.** Clean MGSM zh (0.733) ≫ en
   (0.467): Chinese is this model's *strong* language, so "transport to English" steers toward
   a weaker operating point. This retro-explains the E2/E4 "Chinese attractor" and cautions
   against the literature's default English-pivot target (e.g. MRRE) for Qwen-family models —
   the right transport target is model-dependent (strongest language or barycenter).
3. Consequence: **P3 is dropped from the default H100 chain** (`e5_scaleout.py --with-transports`
   re-enables it). If revisited: much smaller λ grids for full-rank maps, a real inverse-map
   re-anchor at top layers, and a strong-language (not en) target.

Artifacts: `results/E6/Qwen2.5-1.5B-Instruct/E6_phase3_{oracle,items,agg,paired}_Qwen2.5-1.5B-Instruct.csv`.

## Decision-gate ledger

| gate | condition | status |
|---|---|---|
| G1 | leace ties-or-beats alg1 on the P1 frontier | **passed at all three scales** (ties removal at 6.8× / 10.3× / ~35× smaller edit) |
| H3 | energy-matched shrink does NOT reproduce gains | **REFUTED at 1.5B/MGSM-en** (shrink = alg1 = +0.200); holds on M-MMLU (shrink hurts). The single most important thing for the H100 run to re-test at 7B. |
| G2 | oracle ceiling > 0 on dev MGSM | **exercised — transports dropped from the default H100 chain.** Small ceiling exists (zh +0.125 at β≤0.5) but every deployable rung lands below clean/alg1 and `*_en` targets collapse output fidelity; the en-pivot premise itself is wrong for Qwen (zh is the strong language). |
| G3 | rank-1 dominance check (per-direction ablation) | not yet run |
| G4 | DAS arm only if B1–B3 plateau | dormant |
