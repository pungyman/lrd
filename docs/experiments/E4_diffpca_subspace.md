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
- **H5 (dimensionality — DiffPCA *above* rank 10).** Because DiffPCA, unlike Alg1/`none`, is not
  structurally capped at \(r \le L-1 = 10\) (§2), we explicitly sweep its rank **north of 10**.
  Under a strict additive model disentanglement should *plateau* at \(r \approx L-1\); a
  continued, monotone improvement past 10 is positive evidence that language identity occupies
  **more than \(L-1\) dimensions** — i.e. it leaks into content×language interaction directions
  Alg1 can never reach. Either outcome (clean plateau, or gains past 10) is a result.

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

> **Rank 10 is a design choice here — and uniquely so.** Alg1 and `none` are *structurally*
> capped at \(r \le L-1 = 10\): centered \(W\) has rank \(\le L-1\), so eleven language means
> simply cannot yield an eleventh direction. DiffPCA has no such ceiling —
> `residualize_problem(X)` has rank up to \(\min(n(L-1),\,d)\) — so building it at rank 10 is a
> **comparability choice** (to match Alg1, §5), not a mathematical limit. This turns the rank
> into a *testable* quantity rather than a fixed constant: under a strict additive model
> \(h_i^\ell \approx c_i + g_\ell + \varepsilon\), language identity spans exactly the \(L-1=10\)
> contrast dimensions, so 10 is the principled rank and DiffPCA should saturate there.
> (Notably, Zhao et al. themselves remark that \(M_s\) "typically requires higher dimensionality
> to capture the rich diversity of language-specific features," yet their means-only
> construction cannot exceed \(L-1\) — DiffPCA is precisely what lifts that ceiling.) But if
> DiffPCA disentangles (Phase 2) or steers (Phase 3) **better at rank \(>10\)**, the extra
> directions are evidence that language identity leaks into **content×language interaction** —
> directions Alg1 is constitutionally unable to hold. Build DiffPCA at *both* the matched rank
> 10 (for the head-to-head) and a ladder of ranks north of 10 (**Phase 4**); that contrast is
> itself a result.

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

### Phase 4 — DiffPCA rank sweep north of 10

*Does language identity exceed \(L-1\) dimensions?* (Tests H5.)

**This is the one experiment Alg1/`none` physically cannot run** (they top out at \(r=L-1=10\);
§2), so it is *not* optional colour — it is the unique payoff of the instance-level
construction. Build DiffPCA at a ladder of ranks and re-run the cheap metrics at each:

\[
r \in \{10,\ 15,\ 20,\ 30,\ 50,\ 100,\ \dots\}\quad\text{up to}\quad r_{\max}=\min\big(n(L-1),\,d\big).
\]

(Use \(n \gtrsim 200\) so the high-rank DiffPCA estimates are not themselves noise — §1 of
[shared_methods](shared_methods.md#1-data-and-activations); evaluate every rank on **held-out**
problems so extra dimensions cannot win by overfitting.)

At each rank report, against the **fixed rank-10 baselines** (Alg1, `none`):

1. **Disentanglement vs rank** — the Phase-2 frontier coordinates (language-probe accuracy
   after ablation ↓, content-probe accuracy ↑) as a function of \(r\).
2. **Behavior vs rank** — the headline Phase-3 numbers (language-flip rate, MATH accuracy on
   low-resource `sw, te, th, bn`) at a representative \(\alpha\), as a function of \(r\).
3. **Where the new directions come from** — overlay the DiffPCA **scree** (Phase-0) so any
   behavioral elbow can be read against the variance elbow.

**Read-out.** A plateau at \(r\approx 10\) confirms language is \(L-1\)-dimensional and
vindicates Alg1's structural cap. A continued climb past 10 means the extra directions carry
*usable* language signal — the headline H5 finding, and a concrete limitation of every
means-based construction (Alg1, `none`, and the paper's Algorithm 1). Re-run the full
intervention at the data-driven rank and report it alongside the rank-matched comparison
(§5, never mixing ranks silently).

**Fig E4.4** — disentanglement-frontier metrics and low-resource MATH accuracy vs DiffPCA rank,
with the rank-10 Alg1/`none` baselines drawn as horizontal lines and the DiffPCA scree on a twin
axis. **Table E4.C** — per-rank metrics with paired CIs vs the rank-10 baselines.

## 4. Success criteria

- **H1/H2**: principal angles and the \(\rho\) margin reported with the E3 ceiling.
- **H3**: DiffPCA is on or below/right-of Alg1 on the Phase-2 frontier (paired, with CIs). A
  clean negative (DiffPCA captures more variance yet disentangles *worse*) is an equally
  valid, interesting result — it would show the reconstruction and intervention objectives
  diverge.
- **H4**: signed, paired accuracy deltas per language with CIs; called out for low-resource
  languages.
- **H5**: disentanglement/behavior plotted *as a function of DiffPCA rank* past 10 (Phase 4),
  with the rank-10 Alg1/`none` baselines overlaid — a clear verdict on whether language is
  \(L-1\)-dimensional or richer.

## 5. Pitfalls & controls

- **Rank parity (and its deliberate violation).** For the head-to-head, hold all subspaces at
  rank 10, same layer, \(\alpha\), prompts — otherwise the comparison is confounded. But note
  the asymmetry (§2): rank 10 is *forced* on Alg1/`none` (centered \(W\) is rank \(\le L-1\))
  and merely *chosen* for DiffPCA. So sweep **extra** DiffPCA conditions at ranks north of 10
  (**Phase 4**) to test whether language exceeds the \(L-1\) contrast dimensions. Report the
  rank-matched comparison and the higher-rank ones *separately* — never silently mix ranks.
- **Overfitting.** DiffPCA has many more effective parameters than Alg1; *all* evaluation is on
  held-out problems (§[7](shared_methods.md#7-statistical-protocol)).
- **`none` confusion.** Keep `none` (PCA-on-means) in the ladder so any DiffPCA gain is
  attributed to *instance-level estimation*, not merely "PCA instead of Algorithm 1"
  (§[4.2](shared_methods.md#42-none-centered-means-pca--pca-on-the-means)).
- **H2 ⇏ H3 discipline.** Do not let a large H2 margin tempt a premature "DiffPCA is better"
  claim; H3/H4 are the load-bearing tests.
- **Means for swap.** `swap` needs per-language means `mu_s, mu_t`; compute these on train and
  keep them fixed across subspaces so only `M_s` varies.
- **Intervention scope (positions & layers).** Fix the *scope* across all subspaces or it
  confounds the comparison. Note this repo ablates **all positions on the prompt and every
  decode step** with a single `M_s` and **no top-layer re-injection**, whereas Zhao et al. ablate
  **prompt-only** and **re-inject language at high layers** (mid-ablate / high-reinject; see
  [theory → *Scope of the intervention*](../theory.md#scope-of-the-intervention-which-tokens-and-which-layers)).
  Pick the paper-faithful scope as the baseline and, if you vary it, treat "prompt-only vs
  all-steps" and "uniform vs ablate-mid/re-inject-high" as their own labelled conditions.

## 6. Spin-off findings worth capturing

- **Intrinsic dimensionality of language.** DiffPCA scree across layers: is rank 10 an artifact
  of \(L-1\), or does the elbow sit elsewhere? This is exactly the **Phase 4 rank sweep
  (\(r>10\))** above — the experiment Alg1/`none` cannot perform — promoted from a side-note to a
  first-class deliverable (H5).
- **Layer of maximal disentanglement.** Combine E3's \(\rho\)-vs-layer with E4's frontier to
  locate the best intervention layer — may differ from the default `n_layers // 2`.
- **What lives in DiffPCA \ Alg1.** Inspect the directions DiffPCA adds that Alg1 lacks (high
  principal-angle components): are they content×language interaction? Decode them with the
  probe.

## 7. Done when

Pre-flight geometry, the disentanglement frontier, the behavioral head-to-head, **and the
DiffPCA rank sweep north of 10 (Phase 4)** all exist with held-out evaluation, baseline ladder,
and paired CIs — yielding a clear verdict on whether the translation-optimal subspace is also
the intervention-optimal subspace, *and* on whether language identity is genuinely
\(L-1\)-dimensional or richer.
