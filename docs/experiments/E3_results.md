# E3 — Results: steering-vector residuals against the language subspace

Companion to the spec [E3_steering_vector_residuals.md](E3_steering_vector_residuals.md).
This records the executed runs and the read of them. Re-running
[`notebooks/04_E3_residuals.ipynb`](../../notebooks/04_E3_residuals.ipynb) reproduces every
number here from the cached activations (no model load needed); set the model with the
`E3_MODEL` env var (default `Qwen/Qwen2.5-7B-Instruct`). Output artifacts are **model-stamped**
(`..._<model>.csv/.png`) so runs on different models never clobber each other.

Runs now exist for **three scales — Qwen2.5 {1.5B, 3B, 7B}**. The headline reads on **7B**
because that is where the pre-registered picture partially breaks; **1.5B and 3B are the clean
reference regime**. The single differentiator turns out to be **massive activations**, present
only at 7B — *not* model scale (see the cross-scale summary and the addendum, which you should
read first).

## Run configuration

| | |
|---|---|
| model (primary) | `Qwen/Qwen2.5-7B-Instruct` (28 layers, \(d = 3584\)) |
| model (reference) | `Qwen/Qwen2.5-3B-Instruct` (36 layers, \(d = 2048\)) |
| model (reference) | `Qwen/Qwen2.5-1.5B-Instruct` (28 layers, \(d = 1536\)) |
| languages | \(L = 11\): `bn de en es fr ja ru sw te th zh` |
| samples | \(n = 512\) problems, **stratified** by (level × type), seed 0 |
| split | 256 train / 256 test problems (subspaces fit on train, \(\rho\) on held-out) |
| pairs | 55 unordered language pairs |
| rank | \(r = 10 = L-1\) |
| metric | \(\rho(v) = \lVert M_s M_s^\top v\rVert^2 / \lVert v\rVert^2\), the captured fraction |

## Methods addendum — massive activations and the angular PCA fit

Qwen2.5-7B carries **massive activations**: a couple of residual-stream coordinates (dims **458
and 2570**) run ~**1000–15000×** the median coordinate magnitude (at layer 3, `max|act|/median =
15488×`; the notebook prints this automatically via `extract.print_massive_activation_report`).
**Neither 1.5B nor 3B does** (both worst-layer ≈ 118×) — so this is a **discrete phenomenon at
7B, not a smooth function of scale**. That is the crux of the whole cross-scale read below: the
7B anomalies track the massive-activation channel, and the 3B run (larger than 1.5B, no massive
activations) behaves like 1.5B, not like 7B.

These blow up the **norm distribution of the per-prompt difference vectors** \(v = h_t - h_s\):
at 7B layer 14 the norms have median ≈ 21 but max ≈ 1743 (ratio ≈ 83×), versus ≈ 2.9× at 1.5B.
A plain PCA (as `diffpca` and `pooled` originally used) maximizes **norm-weighted** captured
variance, so it spends its rank-10 budget chasing a handful of giant-norm outlier prompts and
neglects the typical prompt — while the headline metric is the **unweighted** mean of the
per-vector, scale-free \(\rho\). The two objectives diverge exactly when the norm tail is heavy.

**Symptom (first 7B run):** `diffpca`, the supposed per-prompt *ceiling*, collapsed **below**
both `alg1` and `pooled` (\(\rho = 0.175\) vs `alg1` 0.364), giving an impossible **negative**
`gap_to_diffpca`. The mean-based `alg1`/`none` were unaffected because averaging language means
washes the outliers out. Decomposing layer 14 confirmed it: under the **norm-weighted** metric
the ordering was correct (`diffpca` 0.796 ≥ `alg1` 0.487); only the unweighted mean was broken.

**Fix:** fit the variance-PCA subspaces on **L2-unit-normalized rows** (`probe.unit_rows`), so
the fit optimizes the same angular quantity \(\rho\) reports and no longer has any leverage from
giant-norm rows. Applied to both `diffpca` (unit residuals) and `pooled` (unit centered rows) for
a fair comparison. This restores `diffpca` as the ceiling **at all 28 layers** and leaves the
well-behaved 1.5B results essentially unchanged (mid-layer `diffpca` 0.551 → 0.561). The \(\rho\)
metric itself is unchanged.

### Artifacts (model-stamped; `<model>` ∈ `Qwen2.5-7B-Instruct`, `Qwen2.5-3B-Instruct`, `Qwen2.5-1.5B-Instruct`)

| File | Contents |
|---|---|
| [`results/E3/<model>/E3_headline_by_layer_<model>.csv`](../../results/E3/Qwen2.5-7B-Instruct/E3_headline_by_layer_Qwen2.5-7B-Instruct.csv) | \(\rho\)-vs-layer per subspace (per-prompt **and** mean-vec), all 28 layers |
| [`results/E3/<model>/E3_tableA_midlayer_<model>.csv`](../../results/E3/Qwen2.5-7B-Instruct/E3_tableA_midlayer_Qwen2.5-7B-Instruct.csv) | mid-layer (14) headline \(\rho\) ± bootstrap CI + gap-to-DiffPCA |
| `figs/E3.1_rho_vs_layer_<model>.png` | per-prompt \(\rho\) vs layer, five subspaces, floors shaded |
| `figs/E3.2_pair_heatmap_<model>.png` | \(L\times L\) per-pair \(\rho\) (alg1) at layers 4 / 14 / 23 |
| `figs/E3.3_perlang_heatmap_<model>.png` | per-language \(\rho\) × layer (alg1) |
| `figs/E3.4_mean_vs_perprompt_<model>.png` | mean steering vector vs per-prompt \(\rho\) (the H4 gap) |

## Headline table — Qwen2.5-7B (mid layer 14)

DiffPCA per-prompt ceiling = 0.4642. Random floor `rank/d` = \(10/3584\) = 0.0028.

| subspace | per-prompt \(\rho\) | 95% CI | mean-vec \(\rho\) | gap to DiffPCA |
|---|---|---|---|---|
| alg1 | 0.3640 | [0.3553, 0.3736] | **1.0000** | 0.1002 |
| none | 0.3640 | [0.3553, 0.3736] | **1.0000** | 0.1002 |
| diffpca | **0.4642** | [0.4570, 0.4722] | 0.7132 | 0.0000 |
| pooled | 0.4122 | [0.4048, 0.4204] | 0.5869 | 0.0520 |
| random | 0.0026 | [0.0026, 0.0027] | 0.0028 | 0.4616 |

### Reference table — Qwen2.5-1.5B (mid layer 14, post-fix)

DiffPCA per-prompt ceiling = 0.5610. Random floor `rank/d` = \(10/1536\) = 0.0065.

| subspace | per-prompt \(\rho\) | 95% CI | mean-vec \(\rho\) | gap to DiffPCA |
|---|---|---|---|---|
| alg1 | 0.5344 | [0.5236, 0.5446] | **1.0000** | 0.0267 |
| none | 0.5344 | [0.5236, 0.5446] | **1.0000** | 0.0267 |
| diffpca | **0.5610** | [0.5527, 0.5696] | 0.9026 | 0.0000 |
| pooled | 0.5048 | [0.4975, 0.5118] | 0.7480 | 0.0562 |
| random | 0.0071 | [0.0070, 0.0072] | 0.0067 | 0.5539 |

### Reference table — Qwen2.5-3B (mid layer 18)

DiffPCA per-prompt ceiling = 0.5983. Random floor `rank/d` = \(10/2048\) = 0.0049.

| subspace | per-prompt \(\rho\) | 95% CI | mean-vec \(\rho\) | gap to DiffPCA |
|---|---|---|---|---|
| alg1 | 0.5678 | [0.5586, 0.5780] | **1.0000** | 0.0304 |
| none | 0.5678 | [0.5586, 0.5780] | **1.0000** | 0.0304 |
| diffpca | **0.5983** | [0.5912, 0.6062] | 0.9198 | 0.0000 |
| pooled | 0.5502 | [0.5433, 0.5576] | 0.8091 | 0.0481 |
| random | 0.0039 | [0.0039, 0.0040] | 0.0036 | 0.5943 |

### Cross-scale summary (mid layer)

3B slots next to 1.5B; 7B is the outlier, and it is the one model with massive activations. Scale
(1.5B → 3B → 7B) is **not** monotonic in any column — the split is massive-activations vs not.

| model | layers | \(d\) | worst massive ratio | alg1 | diffpca (ceiling) | pooled | gap alg1→diffpca | `pooled ≥ alg1` layers | alg1 trough |
|---|---|---|---|---|---|---|---|---|---|
| 1.5B | 28 | 1536 | 118× | 0.534 | 0.561 | 0.505 | 0.027 | **0 / 28** | 0.479 @ L16 |
| 3B | 36 | 2048 | 118× | 0.568 | 0.598 | 0.550 | 0.030 | **3 / 36** | 0.455 @ L25 |
| 7B | 28 | 3584 | **15488×** | 0.364 | 0.464 | 0.412 | **0.100** | **17 / 28** | 0.337 @ L18 |

`diffpca` is the top subspace at **every** layer of **all three** models (28/28, 36/36, 28/28).

## Findings against the pre-registered hypotheses (7B primary; 3B / 1.5B contrast)

**H1 (capture) — supported; the `pooled` flip is 7B-only.** Per-prompt translation vectors are
captured well above the `random` floor (≈ `rank/d`) at all three scales, so \(\rho\) tracks real
structure, not dimensionality. The load-bearing comparison — language subspace vs the `pooled`
**content** floor — **holds at 1.5B and 3B** (pre-registered ordering `random ≪ pooled < alg1 ≤
diffpca`: `pooled ≥ alg1` on 0/28 and 3/36 layers respectively) and **breaks only at 7B**, where
`pooled` (0.412) sits *above* `alg1`/`none` (0.364) at layer 14 and `pooled ≥ alg1` on **17/28**
layers (the mid-network band). The 3B run is the decisive control: it is the *larger* of the two
clean models, so the 7B flip is not a scaling trend — it is the massive-activation channel making
generic top-variance directions competitive with the language-mean subspace mid-network. `diffpca`
(the metric-optimal, content-invariant subspace) remains the top subspace at every layer of every
model, so the language signal is real throughout; what degrades at 7B is the cheap *mean-difference*
construction (Algorithm 1) — see the DiffPCA gap below.

**H2 (layer profile) — supported at all scales.** \(\rho\) is U-shaped over depth for 1.5B, 3B,
and 7B alike: high early, a mid/late-network trough where language and content are maximally
entangled (the regime E2/E4 interventions target), then a steep climb as output-language identity
re-emerges near the head. `alg1` troughs at **0.479 @ L16 (1.5B)**, **0.455 @ L25 (3B)**, **0.337
@ L18 (7B)**; `diffpca` traces the same shape one band higher. The trough sits at ~60–70% relative
depth in every model. 1.5B and 3B trough in the same clean band (~0.46–0.48); only 7B is depressed
to 0.34 — again the massive-activation signature, not a scale effect.

**H3 (language structure) — supported.** English is the brightest row mid-network at 7B
(`fig E3.3`; `alg1` per-language \(\rho\): `en` = 0.520 at layer 14, with `zh` = 0.502 close
behind, vs ~0.31–0.35 for the rest), consistent with English/Chinese as the highest-resource
pivots. The pattern washes out by layer 23 (all ≈ 0.57–0.65). No language is pathologically
under-represented.

**H4 (mean vs instance gap) — this is the result; the gap is wide everywhere, widest at 7B.**
The *mean* steering vector is captured essentially perfectly by the mean-based subspaces
(`alg1`/`none` mean-vec \(\rho = 1.000\) at all layers — the algebraic identity from the PCA
unification, confirmed numerically). But individual held-out translation vectors reach only
\(\rho \approx\) 0.53 (1.5B), 0.57 (3B), 0.36 (7B) mid-network. The **within-language remainder**
— the share of each translation the shared language axis cannot represent (within-language noise
+ content×language interaction, shaded in `fig E3.4`) — is ≈0.47 (1.5B), ≈0.43 (3B), ≈0.64 (7B).
So it does **not** grow with scale (3B's gap is the smallest of the three); 7B is inflated by the
massive-activation channel, which adds per-prompt variation the mean cannot track.

**DiffPCA gap — Algorithm 1 is near-optimal except at 7B.** The content-invariant `diffpca`
ceiling sits only **0.027 (1.5B)** and **0.030 (3B)** above `alg1` at mid-layer, but **0.100 (7B)**.
The cheap mean-difference construction (11 mean vectors) that is near-optimal on the two clean
models leaves substantial coverage on the table at 7B — a rank-10 mean subspace no longer captures
what the full within-problem residual subspace does there. Because 3B (the larger clean model)
keeps the gap tiny, this is again a massive-activation effect, not a scale effect — but it still
motivates the Phase-4 rank sweep / H5, since 7B is a real operating point.

**Directional sanity (§7) — passes.** `max |ρ(s→t) − ρ(t→s)|` over all 110 ordered pairs
= `0.00e+00`. \(\rho\) is sign-invariant, so the 55-unordered sweep loses nothing.

## What this hands to E4

1. **A per-prompt ceiling gap that is model-specific:** DiffPCA beats Alg1 by only +0.027 (1.5B)
   / +0.030 (3B) but +0.100 (7B) at rank 10. On the clean models Alg1 is near-optimal; at 7B the
   (instances × per-problem centering) structure Alg1 cannot reach carries real signal — run the
   rank sweep / H5 **on 7B specifically**, and don't assume small-model Alg1-optimality transfers.
2. **A depth window for interventions:** language and reasoning are maximally entangled in the
   mid/late-network trough (~60–70% depth: L16 @1.5B, L25 @3B, L18 @7B) and maximally separated
   near the output; read ablation/swap effects against this profile per model.
3. **A within-language remainder ~0.43–0.64:** large at every scale (not monotonic — 3B smallest,
   7B largest), the concrete argument for higher-rank / content-residualized subspaces.
4. **A massive-activation hazard, keyed to the model not the size:** it appears at Qwen2.5-7B but
   not 1.5B/3B, so screen each model with the `extract` diagnostic. Any variance-based geometry on
   a flagged model must use an outlier-robust (angular / normalized) fit or a norm-robust metric,
   or the numbers invert. `probe.unit_rows` is the guardrail.

## Note — `none` and `alg1` are the same subspace (kept on purpose)

The `none` and `alg1` rows are bit-identical to 4 sig figs at every scale (`rho` = 0.5344 @ 1.5B
/ L14, 0.5678 @ 3B / L18, 0.3640 @ 7B / L14). They are *different constructions* but produce
almost the same subspace at **every** rank tested (10/9/7/5/3):

- `none` = plain PCA of mean-centered language means (top-r left sing. vecs of `W - wc·1^T`).
- `alg1` = paper Algorithm 1: same centered SVD, then a pseudo-inverse-refined anchor `wc_new`
  and a re-deflation before the final SVD (`subspace.build_language_subspace`).

Measured `projector_distance(alg1, none)` ≈ **2.5e-3** (real, not float noise — same in float64),
i.e. the anchor refinement is ~a no-op for the *subspace*, so `rho` (basis-invariant) is identical
at reported precision. The refinement only changes the **anchor vector** `M_a` (the translation
origin), which E3's subspace metric ignores but E1/E2 steering/swap use — that is why they coincide
here but not there.

**Decision: leave as-is.** The two identical rows *are* the numerical confirmation of the "PCA
unification" (H4: Algorithm 1 ≡ centered-mean PCA at the subspace level); `none` is the
falsifiable anchor-free control. Pruning it would touch `CANDIDATE_NAMES` → E3 **and** E4
(pairwise projector matrix), `tests/test_candidates.py`, the notebook color map, and the docs'
population×centering grid, for no analytical gain. (Considered alternatives: collapse to one row
in the table, or drop `none` from `CANDIDATE_NAMES` entirely — both rejected.)

## Caveat

Earlier read (7B + 1.5B only) framed the divergence as a *scale* effect. **The 3B run refutes
that.** 3B is larger than 1.5B yet reproduces the clean 1.5B picture (Alg1 ≈ DiffPCA, `pooled <
alg1`, U-shaped profile) — because, like 1.5B, it has no massive activations. Only 7B, the model
that *does*, breaks the pattern. So the correct statement is: **the anomalies track the
massive-activation channel, not parameter count.**

Still open before generalizing: (1) *why* Qwen2.5-7B has extreme massive activations when its
neighbours don't (training artifact? a specific channel?), (2) whether other 7B+ / architecture
families (Qwen3, Llama, Gemma) exhibit the same channel, and (3) whether "language subspace beats
content" (the `pooled < alg1` claim) survives on any massive-activation model even under the
angular fit — at 7B it does not, mid-network. Screen every new model with the `extract` diagnostic
before trusting the ordering.
