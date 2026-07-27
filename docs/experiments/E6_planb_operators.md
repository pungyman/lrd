# E6 — Plan-B operators: whitened erasure, derived-λ shrinkage, paired transport

**One line.** Alg1 and diffPCA vary *which subspace* to hard-project out; E6 varies the
**operator** instead — closed-form affine edits (LEACE-style oblique erasure, random-effects
Wiener shrinkage, a paired-transport ladder) derived from the same activation caches — and asks
whether the operator, not the subspace estimator, is where intervention quality was left on the
table.

Prereqs: [shared_methods.md](shared_methods.md), [E4](E4_diffpca_subspace.md) (the probe
frontier this extends), [E5](E5_multibench_intervention.md) (the behavioral protocol this
reuses). Implementation: [`src/operators.py`](../../src/operators.py) (estimators),
[`src/intervene.py`](../../src/intervene.py) (`AffineEdit` / `AffineSpec` /
`build_affine_hooks`), [`src/tuning.py`](../../src/tuning.py) (searches accept either spec).

## 1. Motivation (session diagnostics, July 2026)

Three facts, established on the existing `n=512` caches before this experiment was designed
(pre-registered here so the confirmatory runs are honest):

1. **The two shipped objectives diverge** (E4 P2): diffPCA captures the most translation
   variance at every layer (E3) yet removes 3.3× *less* language decodability than Alg1 at
   matched rank. Variance-optimal ≠ removal-optimal.
2. **The operator dominates the estimator under the whitened metric.** Hard *orthogonal*
   ablation of the Fisher-LDA span (the max-SNR discriminant directions) barely dents language
   decodability (0.97 vs Alg1's 0.14 at 1.5B/L16) — removal needs the *oblique* whitened
   projection of the full mean span, which is exactly LEACE (arXiv 2306.03819).
3. **7B is metric-broken.** At the 7B ρ trough, raw variance is 87% interaction+noise
   (one direction = 46%); even angular diffPCA puts 1.11/10 of its basis energy on the top-5
   massive coordinates (alg1 0.63; whitened selections ~0.02). Pre-validation on the caches:
   **LEACE matches Alg1's probe removal with a 25% (1.5B) / 22× (7B) smaller edit**
   (0.020 vs 0.432 of activation energy at 7B), and the language SNR spectrum at 7B
   (19.9 → 1.15 across the 10 mean-span directions) says the optimal per-direction attenuation
   is far from the binary profile a hard projection imposes.

## 2. The operators (all closed-form from the parallel-MATH cache, train half only)

Under the random-effects model `h_i^ℓ = μ + c_i + g_ℓ + q_iℓ + ε`, one Gaussian theory yields
three intervention flavours (hard rank-10 projection is the binary-spectrum special case):

| name | edit at strength λ | reads | targets |
|---|---|---|---|
| `leace` | `h − λ·Σ^{1/2} P_{Σ^{-1/2}Δ} Σ^{-1/2}(h−μ)` | Σ, language means Δ | minimal-MSE *erasure* (no linear probe beats chance at λ=1) |
| `wiener` | `h − λ·Σ_g(Σ_g+Σ_c+Σ_ε)^{-1}(h−μ)` | ANOVA scatters | posterior-mean *estimation* of content (per-direction snr/(1+snr) attenuation) |
| `meanshift` ⊂ `adain` ⊂ `gaussian_ot` ⊂ `translator` | `h + λ·(T_ℓ(h) − h)` | per-language moments; paired rows (translator) | *transport* onto the barycenter (ablate-analog) or a pivot/target language (swap-analog) |
| `shrink` | `h·(1 − λ·ε)`, ε energy-matched to alg1 | — | nonspecific control ("any big edit helps?") |

`projection_edit` wraps alg1/diffpca `M_s` so every condition runs the identical hook path.
λ keeps the E5 sign convention (mid-band λ>0 removes, high-band λ<0 re-injects); transports
re-inject via the exact inverse map. The paired `translator` is the uniquely-parallel rung:
it is fit on problem-matched (h_ℓ, h_en) pairs — supervision no unpaired steering method has —
and its correction is input-dependent.

## 3. Hypotheses

- **H1 (probe frontier).** At matched removal, LEACE's edit is smaller than Alg1's everywhere;
  at 7B the gap is an order of magnitude. On the E4-P2 frontier (language ↓ vs content ↑,
  leave-problems-out CV) LEACE ties-or-beats Alg1; Wiener sits on a strictly gentler segment.
- **H2 (behavior).** Under the E5 protocol, `leace_tuned` ≥ `alg1_tuned` on MGSM accuracy at
  equal-or-better output-language fidelity; the margin grows from 1.5B to 7B (where the edit-
  size gap is 22×).
- **H3 (specificity).** The energy-matched `shrink` control does NOT reproduce alg1/leace
  gains — the effect is language-specific, not "remove that much energy". (If refuted, the
  entire subspace story needs reframing — a result either way.)
- **H4 (transport ceiling).** The item-matched patching oracle (interpolation toward the
  English twin's activations) upper-bounds all transports; the closed-form ladder recovers a
  meaningful fraction of that ceiling, ordered meanshift ≤ adain ≤ gaussian_ot ≤ translator on
  dev. Gate: if the oracle ceiling ≈ 0, transports are dropped (G2).
- **H5 (derived λ).** Wiener at a *single* global λ matches or beats alg1's two-band grid
  search at 7B (its per-direction profile is what the grid approximates), reducing the tuning
  budget.

## 4. Phases

- **P0 — D-battery (cache-only, CPU).** Per model (1.5B / 3B / 7B), per layer: ANOVA variance
  split (content/language/interaction) raw + unit-rows; language SNR spectra (generalized
  eigenvalues, band layers); massive-coordinate loadings of every candidate; pivot-convergence
  under each edit at the trough. Repo protocol: train/test split by problem, floors where
  probes are involved. Artifacts: `results/E6/<model>/E6_phase0_anova_<model>.csv`,
  `E6_phase0_snr_<model>.csv`, `E6_phase0_massive_<model>.csv`.
- **P1 — probe frontier (cache-only, CPU).** E4-P2 clone at the trough layer: language +
  content decodability (leave-problems-out CV over held-out problems only; operators fit on the
  train half) plus edit size and mean-removal for {alg1, diffpca, leace, wiener, shrink} at
  λ=1 (the removal operating point — the λ-response curve is P2's job); shuffled-label floor.
  Artifact: `results/E6/<model>/E6_phase1_frontier_<model>.csv`. **Gate G1:** leace must tie-or-beat alg1
  here or it is dropped from P2. Runner: `scripts/e6_phase01_operators.py`.
- **P2 — behavioral head-to-head (1.5B local, then H100).** E5-P3 protocol verbatim (fast
  subset locally; dev-only λ search via the same `coordinate_search`, paired deltas + fidelity
  on test): conditions clean / alg1_tuned / leace_tuned / wiener_tuned / shrink_matched.
  Artifacts mirror E5 P3 (`results/E6/<model>/E6_phase2_*_<model>.csv`).
- **P3 — transport ladder + oracle (1.5B local).** Oracle first (G2), then
  meanshift/adain/gaussian_ot/translator to barycenter on the same subset, target-language
  transports for the swap story. Artifacts: `results/E6/<model>/E6_phase3_*_<model>.csv`.

## 5. Pitfalls & controls

- **Dose comparability (the λ grids are per-arm, deliberately).** At equal λ the operators'
  edit energies differ by 7–40×, and λ=1 is the gentle operators' *designed* operating point
  (full linear guardedness / full posterior removal) while it is destructive for the hard
  projection. A shared grid therefore under-doses leace/wiener and confounds the head-to-head.
  Policy: alg1 keeps the paper-adjacent grid; **shrink shares alg1's grid** (its ε is
  energy-matched to alg1 at every λ, so the control stays valid per dose); leace/wiener search
  λ up to ≥1. Comparability is restored on a common scale: every searchlog row and frozen spec
  carries its **dose** `Σ_l λ_l² e_l` (`operators.edit_energy` per layer on cached rows), and
  the headline readout is the **accuracy-vs-dose frontier** (fidelity as the Pareto second
  axis), not a raw-λ argmax.
- **The target × operator matrix is fully screened.** P1 carries the two cross cells —
  `wdiffpca` (instance target × oblique operator) and `wiener_inst` (instance target × soft
  operator, `wiener_edit(sigma_g="instance")`) — so a diffPCA loss can never be blamed on the
  raw metric or the orthogonal operator. They are screen-only unless they win there (gate G1
  applies to them too).
- **Fairness:** identical band schedule, scope (`prompt_only`), dev/test split, and data roles
  across every condition; all estimators fit on the train half of parallel MATH only.
- **Shrinkage:** full-covariance estimators use `shrink=0.1` toward the scaled identity by
  default; sensitivity-check at {0.03, 0.3} in P0 before freezing.
- **In-sample guardedness ≠ held-out:** LEACE's guarantee is exact on the fit distribution;
  P1 reports held-out problems (the honest number).
- **Language-conditional transports** rebuild hooks per eval language (the nb08 loop already
  iterates languages).
- **Prior art to cite:** LSAR (2401.05792) ≈ Alg1; LEACE (2306.03819); Representation
  Surgery/MiMiC (2402.09631); Apple AcT (2410.23054); MRRE (2511.23231); parallel language
  vectors (2602.02326); DALI cross-lingual patching (2504.09378).

## 6. Done when

P0/P1 exist for 1.5B/3B/7B with CIs and floors; P2 runs at 1.5B with paired deltas against
alg1 and clean; the oracle gate has a number; the surviving conditions are wired into
`scripts/e5_scaleout.py` for the H100 ladder. Nulls are results — record them.
