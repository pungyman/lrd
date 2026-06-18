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
   residual analysis.
3. [E4_diffpca_subspace.md](E4_diffpca_subspace.md) — full spec for the DiffPCA subspace and
   its downstream evaluation.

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

## Status / roadmap

- [ ] **Phase 0 — geometry pre-flight (cheap, no generation).** Build all five subspaces per
  layer; compute pairwise principal angles / `‖P₁−P₂‖_F`; scree plots. Decides whether E4 can
  *possibly* move downstream metrics before spending GPU time. See [E4 §Pre-flight](E4_diffpca_subspace.md#pre-flight-geometry-only).
- [ ] **Phase 1 — E3 residual sweep** (languages × layers, mean + per-prompt). See [E3](E3_steering_vector_residuals.md).
- [ ] **Phase 2 — E4 disentanglement** (probe Pareto frontier, ablation). See [E4](E4_diffpca_subspace.md).
- [ ] **Phase 3 — E4 behavior** (swap/ablate during generation, MATH accuracy by language). See [E4](E4_diffpca_subspace.md).

Notebooks land as `notebooks/04_E3_residuals.ipynb` and `notebooks/05_E4_diffpca.ipynb`
(uncommitted WIP per [workflow.md](../workflow.md)).
