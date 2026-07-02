# E3 — Results: steering-vector residuals against the language subspace

Companion to the spec [E3_steering_vector_residuals.md](E3_steering_vector_residuals.md).
This records the executed runs and the read of them. Re-running
[`notebooks/04_E3_residuals.ipynb`](../../notebooks/04_E3_residuals.ipynb) reproduces every
number here from the cached activations (no model load needed); set the model with the
`E3_MODEL` env var (default `Qwen/Qwen2.5-7B-Instruct`). Output artifacts are **model-stamped**
(`..._<model>.csv/.png`) so runs on different models never clobber each other.

The **primary run is Qwen2.5-7B**; the 1.5B numbers are kept as the small-model reference. The
7B run is where the pre-registered picture partially breaks, and understanding why required a
methods fix — read the addendum first.

## Run configuration

| | |
|---|---|
| model (primary) | `Qwen/Qwen2.5-7B-Instruct` (28 layers, \(d = 3584\)) |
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
The 1.5B model does not (worst layer ≈ 118×).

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

### Artifacts (model-stamped; `<model>` ∈ `Qwen2.5-7B-Instruct`, `Qwen2.5-1.5B-Instruct`)

| File | Contents |
|---|---|
| [`results/E3_headline_by_layer_<model>.csv`](../../results/E3_headline_by_layer_Qwen2.5-7B-Instruct.csv) | \(\rho\)-vs-layer per subspace (per-prompt **and** mean-vec), all 28 layers |
| [`results/E3_tableA_midlayer_<model>.csv`](../../results/E3_tableA_midlayer_Qwen2.5-7B-Instruct.csv) | mid-layer (14) headline \(\rho\) ± bootstrap CI + gap-to-DiffPCA |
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

## Findings against the pre-registered hypotheses (7B, with 1.5B contrast)

**H1 (capture) — supported vs the random floor; the `pooled` comparison flips.** Per-prompt
translation vectors are captured at \(\rho \approx 0.36\)–0.46 mid-network, ~130–180× above the
`random` floor (0.0026 ≈ `rank/d`), so \(\rho\) is tracking real structure, not dimensionality.
But the load-bearing comparison — language subspace vs the `pooled` **content** floor — **does not
replicate at 7B**: once massive-activation distortion is removed, `pooled` (0.412) sits *above*
`alg1`/`none` (0.364) at layer 14, and `pooled ≥ alg1` on **17 of 28 layers** (the mid-network
band). At 1.5B the pre-registered ordering `random ≪ pooled < alg1 ≤ diffpca` still holds cleanly.
Interpretation: at 7B mid-network, generic top-variance (angular) directions capture individual
translation vectors at least as well as the cheap language-mean subspace does. `diffpca` (the
metric-optimal, content-invariant subspace) remains the top subspace at **every** layer, so the
language signal is real — but the *mean-difference* construction (Algorithm 1) is no longer
competitive with it at this scale (see the DiffPCA gap below).

**H2 (layer profile) — supported.** \(\rho\) is U-shaped over depth at 7B too: `alg1` runs
~0.57 at layer 0, dips to a minimum of **0.337 at layer 18**, then climbs to ~0.70 by the last
layers; `diffpca` traces the same shape one band higher (trough 0.433 at layer 18). The
mid-network trough (layers ~14–18) is again where language and content are maximally entangled —
the regime E2/E4 interventions target — and the late rise is the expected output-language
re-emergence. The whole profile sits **lower** than 1.5B (trough ≈ 0.34 vs ≈ 0.48).

**H3 (language structure) — supported.** English is the brightest row mid-network at 7B
(`fig E3.3`; `alg1` per-language \(\rho\): `en` = 0.520 at layer 14, with `zh` = 0.502 close
behind, vs ~0.31–0.35 for the rest), consistent with English/Chinese as the highest-resource
pivots. The pattern washes out by layer 23 (all ≈ 0.57–0.65). No language is pathologically
under-represented.

**H4 (mean vs instance gap) — this is the result, and it widens at 7B.** The *mean* steering
vector is still captured essentially perfectly by the mean-based subspaces (`alg1`/`none`
mean-vec \(\rho = 1.000\) at all layers — the algebraic identity from the PCA unification,
confirmed numerically). But individual held-out translation vectors reach only \(\rho \approx
0.36\) at 7B (vs 0.53 at 1.5B). The **~0.64 gap** (shaded band in `fig E3.4`, vs ~0.47 at 1.5B)
is the share of each translation the shared language axis cannot represent — within-language
noise + content×language interaction — and it is *larger* at 7B, i.e. the "average translation
direction" is an even weaker description of any specific problem's shift at this scale.

**DiffPCA gap — Algorithm 1 is *not* near-optimal at 7B.** The content-invariant `diffpca`
ceiling (0.4642) sits **0.1002 above** `alg1` at layer 14, versus only 0.0267 at 1.5B. The cheap
mean-difference construction (11 mean vectors) that was near-optimal on the small model leaves
substantial coverage on the table at 7B — a rank-10 mean subspace no longer captures what the
full within-problem residual subspace does. This directly elevates the Phase-4 rank sweep / H5.

**Directional sanity (§7) — passes.** `max |ρ(s→t) − ρ(t→s)|` over all 110 ordered pairs
= `0.00e+00`. \(\rho\) is sign-invariant, so the 55-unordered sweep loses nothing.

## What this hands to E4

1. **A bigger per-prompt ceiling gap:** at 7B DiffPCA beats Alg1 by +0.10 at rank 10 (vs +0.017
   at 1.5B), so the (instances × per-problem centering) structure Alg1 cannot reach is where the
   signal lives — strong motivation for the rank sweep / H5, and a warning that small-model
   conclusions about Alg1 optimality do **not** transfer.
2. **A depth window for interventions:** language and reasoning are maximally entangled at
   layers ~14–18 (\(\rho \approx 0.34\)–0.46) and maximally separated near the output; read
   ablation/swap effects against this profile.
3. **A quantified, larger H4 gap (~0.64):** the within-language remainder grows with scale — the
   concrete argument for higher-rank / content-residualized subspaces.
4. **A massive-activation hazard:** any variance-based geometry on Qwen-7B+ activations must use
   an outlier-robust (angular / normalized) fit, or a norm-robust metric, or the numbers invert.
   `probe.unit_rows` + the `extract` diagnostic are the guardrails.

## Note — `none` and `alg1` are the same subspace (kept on purpose)

The `none` and `alg1` rows are bit-identical to 4 sig figs (`rho` = 0.3640 @ 7B, 0.5344 @ 1.5B,
layer 14). They are *different constructions* but produce almost the same subspace at **every**
rank tested (10/9/7/5/3):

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

The clean 1.5B story (Alg1 ≈ DiffPCA, language subspace clearly above the content floor) is a
**small-model** artifact. At 7B the language-mean subspace is no longer clearly above `pooled`
mid-network and DiffPCA opens a real gap, both consistent with massive-activation-driven
entanglement. Confirm the direction of these effects on a third scale (3B) and on Qwen3 before
treating "language subspace beats content" as scale-general.
