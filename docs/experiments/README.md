# Language Subspace Geometry — E3 & E4

This folder specifies two linked experiments that probe the geometry of the **language
subspace** `M_s` built by Algorithm 1 ([theory.md](../theory.md),
[subspace.py](../../src/subspace.py)) and propose an alternative way to construct it.

- **E3 — Steering-vector residuals.** Treat each cross-language *translation* of a fixed
  problem as a steering vector, and measure how much of it the language subspace `M_s`
  captures (vs. leaves as residual), sweeping across **languages × layers**.
- **E4 — DiffPCA subspace.** Build the rank-10 subspace that *maximizes* the variance E3
  measures, formalized as **PCA on problem-residualized activations** ("DiffPCA"). Ask
  whether this metric-optimal subspace also disentangles language from reasoning better than
  Algorithm 1 — and whether that improves multilingual reasoning accuracy.

## The one-sentence framing (the duality)

> **E3 defines an objective** — fraction of cross-language translation variance captured by a
> rank-\(r\) subspace — **and E4 builds the subspace that optimizes it.** The scientific
> question is whether the *reconstruction-optimal* subspace (E4/DiffPCA) is also the
> *intervention-optimal* subspace (best at clean ablation/swap), or whether the two objectives
> pull apart.

There is no a priori guarantee they coincide. A subspace that captures more translation
variance might be soaking up consistent content×language *interaction* directions that make
ablation too aggressive (destroying reasoning), or it might simply be a better-conditioned
estimate of the same language directions. That tension is the payoff of E4.

## Why this is worth doing

1. **Algorithm 1 estimates `M_s` from only 11 mean vectors** (the columns of `W`). DiffPCA
   estimates the same kind of subspace from *all instances* with content partialled out —
   far more samples, much better conditioning. If they disagree, that disagreement is a result.
2. The whole study reuses machinery you already have: `subspace`, `controls`, `probe`,
   `intervene`, `scoring`. The only genuinely new object (DiffPCA) reduces to
   `PCA(residualize_problem(X))` — see [E4](E4_diffpca_subspace.md).
3. It yields concrete, falsifiable, pre-registerable predictions and a clean baseline ladder.

## Reading order

1. [shared_methods.md](shared_methods.md) — notation, the five subspaces under comparison, the
   metrics, the baseline ladder, the statistical protocol, and the three key equivalences
   (mean-difference circularity; `none` = PCA-on-means; **DiffPCA ≡ residualized PCA**). Read
   this first; E3 and E4 lean on it.
2. [E3_steering_vector_residuals.md](E3_steering_vector_residuals.md) — full spec for the
   residual analysis (executed results in [E3_results.md](E3_results.md)).
3. [E4_diffpca_subspace.md](E4_diffpca_subspace.md) — full spec for the DiffPCA subspace and
   its downstream evaluation.
4. [E5_multibench_intervention.md](E5_multibench_intervention.md) — the behavioral payoff: apply
   the subspace during **MGSM / M-MMLU / XWinograd** evaluation to reproduce and **beat** Zhao et
   al.'s before/after result (the north-star figure). Design companions:
   [../modules/benchmarks.md](../modules/benchmarks.md) (loaders, scoring, eval harness, modular
   intervention machinery) and [hyperparameter_search.md](hyperparameter_search.md) (the
   rank / \(\lambda\)-schedule / angular tuning protocol and its dev/test discipline).
5. [E6_planb_operators.md](E6_planb_operators.md) — the Plan-B **operator** axis: hold the
   λ-schedule machinery fixed and swap the edit itself — LEACE-style whitened oblique erasure,
   random-effects Wiener shrinkage, and a paired-transport ladder (all closed-form from the
   same caches), plus the energy-matched nonspecific control. Executed results in
   [E6_results.md](E6_results.md).
6. [E7_diffpca_x_operator.md](E7_diffpca_x_operator.md) — the **cross**: E5 varies the subspace,
   E6 varies the operator; E7 crosses them on the 13-model ladder (thinking-ON reasoning eval per
   Zhao et al.) and asks whether span-quality and operator-quality compound. Executed results in
   [E7_results.md](E7_results.md).
7. The workshop paper's **frontier** run — sweep rank and λ (band held at Zhao's) across all six
   {Alg1, DiffPCA} × {projection, LEACE, Wiener} families and plot every arm in (response
   fidelity, accuracy) against the untouched model — now lives with the other workshop docs:
   [../workshop/tradeoff_grid.md](../workshop/tradeoff_grid.md), with
   [design_rationale.md](../workshop/design_rationale.md),
   [implementation.md](../workshop/implementation.md) and
   [paper_thoughts.md](../workshop/paper_thoughts.md). Executed results in
   [E9_results.md](E9_results.md) — no dot dominates the untouched model, but the frontier the grid
   was built to find is absent, and partly by its own construction: the dose ladder only ever
   samples the −1:1 diagonal, which is why the `lamgrid` sweep exists.
8. **The C3 prompt control**, one table per model — the deflationary baseline the intervention
   has to beat: can you get the gain by *asking*, with no residual-stream edit? Seven arms — a
   native baseline, a 2×2 of English/Chinese exemplars against whether the answer cue moves with
   them, and two translate-test ceilings — read per language.
   [E8_promptctl_table_Qwen2.5-7B-Instruct.md](E8_promptctl_table_Qwen2.5-7B-Instruct.md) is the
   greedy 1024-cap run;
   [E8_promptctl_table_DeepSeek-R1-Distill-Qwen-7B.md](E8_promptctl_table_DeepSeek-R1-Distill-Qwen-7B.md)
   is the reasoning-model replication at a 16384 cap with sampling. **Read either one's own
   truncation and noise-floor notes before quoting it, and do not put the two on a shared axis** —
   they differ in both cap and decode. Both are generated from their run bundles by
   [`scripts/e8_promptctl_table.py`](../../scripts/e8_promptctl_table.py) (`--tag`);
   the surrounding argument is in [../workshop/paper_outline.md](../workshop/paper_outline.md) § 5
   and the campaign ledger's `c3` section.
9. [decisions.md](decisions.md) — resolved study-design choices (sample size `n`, models,
   dataset, train/test split, sampling/diversity) with rationale and open action items.

## Glossary

| Symbol | Meaning |
|--------|---------|
| \(L = 11\) | number of languages (`bn, de, en, es, fr, ja, ru, sw, te, th, zh`) |
| \(n\) | number of parallel problems (samples) |
| \(d = 1536\) | residual-stream width for `Qwen/Qwen2.5-1.5B-Instruct` (28 layers) |
| \(h_i^\ell \in \mathbb{R}^d\) | final-token activation for problem \(i\) in language \(\ell\) at a fixed layer |
| \(m_\ell = \tfrac1n \sum_i h_i^\ell\) | per-language mean = column \(\ell\) of \(W\) (`language_means`) |
| \(W \in \mathbb{R}^{d\times L}\) | mean matrix \([m_1\mid\dots\mid m_L]\) |
| \(M_s \in \mathbb{R}^{d\times r}\) | language subspace basis, default rank \(r = L-1 = 10\) |
| \(P = M_s M_s^\top\) | orthogonal projector onto `span(M_s)` |
| \(v_i^{s\to t} = h_i^t - h_i^s\) | **per-prompt** steering / translation vector |
| \(\bar v^{s\to t} = m_t - m_s\) | **mean** steering vector |
| \(r_i^\ell = h_i^\ell - \tfrac1L\sum_k h_i^k\) | within-problem (content-residualized) activation |
| \(\rho(v) = \lVert P v\rVert^2 / \lVert v\rVert^2\) | captured-variance fraction of vector \(v\) |

## The five subspaces compared throughout

All are rank \(r = 10\), built at the same layer from the same activations, so they are
directly comparable via `projector` distance and downstream interventions.

| Name | Construction | Role |
|------|--------------|------|
| **Alg1** | `build_language_subspace(W, 10)` — two-step SVD, refined anchor | the incumbent |
| **none** | `build_subspace_variant(W, 10, mode="none")` — PCA of centered means | = PCA-on-means; Alg1 without anchor refinement |
| **DiffPCA** | top-10 PCs of `residualize_problem(X)` | **E4 proposal** (metric-optimal) |
| **pooled-PCA** | `pooled_pca_subspace(acts, 10)` — top variance, content directions | control (variance ≠ language) |
| **random** | `random_orthonormal_subspace(d, 10, seed)` | control (dimension floor) |

**These are not five algorithms — four of them are one PCA.** Because PCA *is* the SVD of a
centered matrix, every candidate except `random` is the top-\(r\) principal directions of a
centered activation matrix, and they differ along just two axes: the **population** they
decompose (the \(L\) language means vs all \(nL\) instances) and the **center** they subtract
first (uniform centroid, learned anchor \(w_c'\), or per-problem content mean). On that grid,
`none` and **Alg1** are the *same* PCA over the means differing only in center, and
**pooled-PCA** and **DiffPCA** are the *same* PCA over the instances differing only in center —
so the DiffPCA-vs-Alg1 question is really "which of those two knobs buys clean intervention?"
Full derivation in [theory.md → *Algorithm 1 is PCA, twice over*](../theory.md#algorithm-1-is-pca-twice-over)
and the synthesis in [shared_methods §4.4](shared_methods.md#44-synthesis-the-candidates-are-one-pca-indexed-by-population--centering).

## Does the (population × centering) view make E3/E4 redundant?

No — it *sharpens* them. The unification is a statement about **construction**; the
load-bearing hypotheses of E3/E4 (H3 disentanglement, H4 accuracy) are about **behavior under
intervention**, and no construction fact implies them (`H2 ⇏ H3`). Concretely:

- **What it deflates (be honest).** (i) The *mean*-difference half of E3 is now provably a
  near-tautology — keep it only as the anchor-refinement sanity check
  ([E3 §2](E3_steering_vector_residuals.md#2-constructions)). (ii) "DiffPCA is a new method" is
  retired: DiffPCA *is* PCA; the honest novelty is the (instances × per-problem centering)
  cell, not a new algorithm.
- **What it sharpens.** Alg1 and `none` fit a 10-dim subspace from **11 mean vectors** —
  centered \(W\) is rank \(\le L-1=10\), so the subspace is *exactly determined, with no
  denoising*. DiffPCA fits the same 10 dims to \(nL\) instances — overdetermined, genuinely
  denoised. So the ladder is a clean **factorial design**: `none`↔Alg1 isolates *centering*
  (the anchor), `none`↔DiffPCA isolates *population / conditioning*, and DiffPCA↔Alg1 turns
  both knobs at once. The unification is what licenses reading the ladder this way.
- **Rank becomes a free variable — but only for DiffPCA.** Alg1 and `none` are *structurally*
  pinned to \(r \le L-1 = 10\): you cannot extract an 11th direction from 11 means. DiffPCA has
  no such ceiling — `residualize_problem(X)` has rank up to \(\min(n(L-1),\,d)\) — so the
  rank-10 cap is a **comparability choice**, not a limitation. That makes the rank itself a
  testable hypothesis ("language identity is \(L-1\)-dimensional"): under a strict additive
  model there are only \(L\) languages → 10 contrasts, so 10 is the natural rank, but if DiffPCA
  disentangles/steers *better* at rank \(>10\), language lives partly in **content×language
  interaction** directions that Alg1 cannot represent. DiffPCA is the only construction in the
  ladder equipped to probe this — see [E4 §2](E4_diffpca_subspace.md#2-construction-diffpca) and
  [E4 §6](E4_diffpca_subspace.md#6-spin-off-findings-worth-capturing).
- **Is DiffPCA just something the authors tried and rejected? No — they never built it.** In
  Zhao et al. (2025), \(M_s\) is constructed *only* from the \(L\) language means (their Eq. 1–2;
  the two-step SVD is their Algorithm 1, App. C), with a rank-1 anchor and \(r<L\) as the sole
  hyperparameter; PCA appears in the paper purely as a *visualization* of the effect (Fig. 2),
  never as a construction. Tellingly, they remark that \(M_s\) "typically requires higher
  dimensionality to capture the rich diversity of language-specific features" — yet their
  means-only construction structurally caps it at \(L-1\). The instance-level,
  content-residualized construction (DiffPCA) is therefore *unexplored*, not rejected, and it
  directly attacks a limitation the authors themselves name.

## Status / roadmap

- [ ] **Phase 0 — geometry pre-flight (cheap, no generation).** Build all five subspaces per
  layer; compute pairwise principal angles / `‖P₁−P₂‖_F`; scree plots. Decides whether E4 can
  *possibly* move downstream metrics before spending GPU time. See [E4 §Pre-flight](E4_diffpca_subspace.md#pre-flight-geometry-only).
- [x] **Phase 1 — E3 residual sweep** (languages × layers, mean + per-prompt). Spec [E3](E3_steering_vector_residuals.md); results [E3_results](E3_results.md) (Qwen2.5-1.5B, n=512).
- [ ] **Phase 2 — E4 disentanglement** (probe Pareto frontier, ablation). See [E4](E4_diffpca_subspace.md).
- [ ] **Phase 3 — E4 behavior** (swap/ablate during generation, MATH accuracy by language). See [E4](E4_diffpca_subspace.md).
- [ ] **Phase 4 — E4 DiffPCA rank sweep (\(r>10\))** — the experiment Alg1/`none` *cannot* run:
  re-run disentanglement + behavior at ranks north of 10 to test whether language identity
  exceeds \(L-1\) dimensions (H5). See [E4 §Phase 4](E4_diffpca_subspace.md#phase-4--diffpca-rank-sweep-north-of-10).
- [ ] **E5 — multi-benchmark intervention (the north-star figure).** Apply the parallel-MATH
  `M_s` (Alg1 and DiffPCA) during MGSM / M-MMLU / XWinograd evaluation, tune the three levers on a
  dev split, and report clean-vs-intervention accuracy (with a focus on low-resource languages) to
  beat Zhao et al. **Design stage** — see [E5_multibench_intervention.md](E5_multibench_intervention.md).

Notebooks land as `notebooks/04_E3_residuals.ipynb`, `notebooks/05_E4_diffpca.ipynb`, and
(planned) `notebooks/06_E5_multibench.ipynb` (uncommitted WIP per [workflow.md](../workflow.md)).
