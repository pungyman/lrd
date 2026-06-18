# E4 — DiffPCA: a translation-optimal language subspace

**One line.** Build the rank-10 subspace that *maximizes* the per-prompt translation variance
E3 measures (formalized as **PCA on problem-residualized activations**), then test whether this
metric-optimal subspace disentangles language from reasoning — and improves multilingual
accuracy — better than Algorithm 1.

Prereqs: [shared_methods.md](shared_methods.md), and [E3](E3_steering_vector_residuals.md) for
the metric DiffPCA optimizes.

## 1. Question and hypotheses

Algorithm 1 estimates `M_s` from \(L = 11\) mean vectors. DiffPCA estimates a language subspace
from *all* \(nL\) instances with content partialled out. They target the same thing under an
additive model \(h_i^\ell \approx c_i + g_\ell + \varepsilon\), but diverge under
content×language interaction or noise — and DiffPCA has far more samples per estimated
direction.

- **H1 (geometry).** DiffPCA and Alg1 are *similar but not identical* — small but nonzero
  principal angles; both far from pooled-PCA/random.
- **H2 (capture).** DiffPCA captures more per-prompt translation variance than Alg1 (true by
  construction; quantify the margin — if it's tiny, H3/H4 will be null).
- **H3 (disentanglement).** Ablating DiffPCA's `M_s` drives the language probe to the chance
  floor **at least as well** as Alg1, while preserving content/reasoning **at least as well**
  — i.e. DiffPCA dominates or matches Alg1 on the language-removal vs reasoning-retention
  Pareto frontier.
- **H4 (performance).** Under swap/ablation during generation, DiffPCA yields equal-or-higher
  MATH accuracy than Alg1, especially for low-resource languages.

**The central tension (what makes H3/H4 non-trivial).** Capturing *more* translation variance
(H2) need not mean *better intervention*. DiffPCA may absorb consistent content×language
interaction directions; ablating them could remove reasoning content (hurting H3/H4), or
DiffPCA may simply be a cleaner estimate that helps. Both outcomes are interesting and
publishable; H2 ⇏ H3.

## 2. Construction (DiffPCA)

From [§4.3](shared_methods.md#43-diffpca--pca-on-problem-residualized-activations-the-e2-object):

> **DiffPCA `M_s` = top-10 right singular vectors of `residualize_problem(X)`**, where \(X\) is
> the pooled `(nL, d)` activation matrix at the layer and `problem_idx` tags each row's problem.

```python
from sklearn.decomposition import PCA
from probe import residualize_problem
R = residualize_problem(X_train, problem_idx_train)        # within-problem content removed
M_s_diff = torch.tensor(PCA(n_components=10).fit(R).components_.T, dtype=torch.float32)  # (d, 10)
```

Fit on **train** problems only. Optionally inspect the scree (`PCA.explained_variance_ratio_`)
to ask whether the intrinsic dimensionality of language is really \(L-1=10\) or more/less (a
standalone finding — see §6).

## 3. Phases

### Pre-flight (geometry only)
*No generation; minutes, not hours. Gates everything downstream.*

Build all five subspaces per layer on train problems and compute:

- pairwise **principal angles** and **`‖P_a − P_b‖_F`** (Alg1↔DiffPCA, Alg1↔none,
  DiffPCA↔none, vs pooled/random);
- DiffPCA **scree** per layer.

> **Decision gate.** If Alg1 and DiffPCA are nearly collinear (all principal angles ≈ 0,
> `‖P−P‖_F ≈ 0`) at the intervention layer, downstream differences will be negligible — record
> that as the result and stop, rather than burning GPU on Phase 2/3.

**Fig E4.0** — heatmap of `‖P_a − P_b‖_F` across the five subspaces; principal-angle spectra
Alg1-vs-DiffPCA across layers; DiffPCA scree.

### Phase 2 — disentanglement (probes, no generation)

For each subspace \(\in\) {Alg1, DiffPCA, none, pooled, random}:

1. **Language removal.** Ablate with `intervene.ablate(h, M_s)` on held-out activations; run
   `probe.leave_problems_out_probe` for language ID before vs after. Compare the post-ablation
   accuracy to `probe.shuffled_label_floor`.
2. **Reasoning retention.** Run a *content* probe (predict answer bucket / problem family /
   operation type) before vs after the same ablation; it should be **preserved**.
3. **Frontier.** Plot each subspace as a point in (language-accuracy-after-ablation ↓,
   content-accuracy-after-ablation ↑). The bottom-right is ideal: language gone, content kept.

**Fig E4.1** — the disentanglement Pareto frontier (5 subspaces). **Table E4.A** — language &
content probe accuracy, raw vs ablated, with the chance floor, per subspace.

### Phase 3 — behavior (generation)

Generate under `intervene.interventions` with the per-subspace `M_s` and per-language means
`mu[ℓ]`:

- **Swap** \(s\to t\) (`intervene.swap`, sweep \(\alpha\)): does output language flip to \(t\)
  (`scoring.detlang` / `coherent_english`) while the answer stays correct
  (`scoring.is_correct`)?
- **Ablate**: does the model fall back to a default/shared language while preserving accuracy?

Score per language (emphasize low-resource `sw, te, th, bn`), Alg1 vs DiffPCA head-to-head on
identical prompts (paired).

**Fig E4.2** — language-flip rate vs \(\alpha\), Alg1 vs DiffPCA. **Fig E4.3** — MATH accuracy
by language, clean vs Alg1-swap vs DiffPCA-swap. **Table E4.B** — paired accuracy deltas with
CIs.

## 4. Success criteria

- **H1/H2**: principal angles and the \(\rho\) margin reported with the E3 ceiling.
- **H3**: DiffPCA is on or below/right-of Alg1 on the Phase-2 frontier (paired, with CIs). A
  clean negative (DiffPCA captures more variance yet disentangles *worse*) is an equally
  valid, interesting result — it would show the reconstruction and intervention objectives
  diverge.
- **H4**: signed, paired accuracy deltas per language with CIs; called out for low-resource
  languages.

## 5. Pitfalls & controls

- **Rank parity.** All subspaces rank 10, same layer, same \(\alpha\), same prompts — otherwise
  the comparison is confounded.
- **Overfitting.** DiffPCA has many more effective parameters than Alg1; *all* evaluation is on
  held-out problems (§[7](shared_methods.md#7-statistical-protocol)).
- **`none` confusion.** Keep `none` (PCA-on-means) in the ladder so any DiffPCA gain is
  attributed to *instance-level estimation*, not merely "PCA instead of Algorithm 1"
  (§[4.2](shared_methods.md#42-none-centered-means-pca--pca-on-the-means)).
- **H2 ⇏ H3 discipline.** Do not let a large H2 margin tempt a premature "DiffPCA is better"
  claim; H3/H4 are the load-bearing tests.
- **Means for swap.** `swap` needs per-language means `mu_s, mu_t`; compute these on train and
  keep them fixed across subspaces so only `M_s` varies.

## 6. Spin-off findings worth capturing

- **Intrinsic dimensionality of language.** DiffPCA scree across layers: is rank 10 an artifact
  of \(L-1\), or does the elbow sit elsewhere? Re-run interventions at the data-driven rank.
- **Layer of maximal disentanglement.** Combine E3's \(\rho\)-vs-layer with E4's frontier to
  locate the best intervention layer — may differ from the default `n_layers // 2`.
- **What lives in DiffPCA \ Alg1.** Inspect the directions DiffPCA adds that Alg1 lacks (high
  principal-angle components): are they content×language interaction? Decode them with the
  probe.

## 7. Done when

Pre-flight geometry, the disentanglement frontier, and the behavioral head-to-head all exist
with held-out evaluation, baseline ladder, and paired CIs — yielding a clear verdict on whether
the translation-optimal subspace is also the intervention-optimal subspace.
