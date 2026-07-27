# E4 — Results: DiffPCA vs Algorithm 1 (a translation-optimal language subspace)

Companion to the spec [E4_diffpca_subspace.md](E4_diffpca_subspace.md), mirroring the structure
of [E3_results.md](E3_results.md). This records the executed E4 runs and the read of them.
Re-running [`notebooks/05_E4_diffpca.ipynb`](../../notebooks/05_E4_diffpca.ipynb) reproduces the
Phase-0 numbers here from the cached activations (no model load needed). Output artifacts are
**model-stamped** (`..._<model>.csv/.png`) so runs on different models never clobber each other and
scaling out is a `Config(model_name=...)` change.

**Status.** This is a living document. **Phase 0 (geometry pre-flight)**, **Phase 2 (disentanglement
probe frontier)**, and **Phase 3 (behavioral MATH accuracy under ablation)** have been executed on
`Qwen2.5-1.5B-Instruct`. **Phase 4** (DiffPCA rank sweep north of 10) is still **pending**; its section
below is a stub. Phase 2 is a clean, decisive result; Phase 3 is a genuine but **underpowered** prototype
(near-floor clean accuracy at 1.5B), so its accuracy read is qualitative and the load-bearing behavioral
test should be re-run at scale.

## Run configuration (Phase 0)

| | |
|---|---|
| model | `Qwen/Qwen2.5-1.5B-Instruct` (28 layers, \(d = 1536\)) |
| languages | \(L = 11\): `bn de en es fr ja ru sw te th zh` |
| samples | \(n = 512\) problems, **stratified** by (level × type), seed 0 (the D3 extraction size, same cache E3 headlines on) |
| split | 256 train / 256 test problems (subspaces fit on **train**) |
| intervention layer | \(14 = \lfloor 28/2 \rfloor\) (`n_layers // 2`) |
| rank | \(r = 10 = L-1\) |
| subspaces | `alg1`, `none`, `diffpca`, `pooled`, `random` (`candidates.CANDIDATE_NAMES`) |
| DiffPCA fit | **angular** — PCA on L2-unit-normalized within-problem residuals (`probe.unit_rows`), the massive-activation guardrail carried over from E3 |

> **Note on `n`.** Phase 0 uses the full `n = 512` extraction cache (D3), so E4 geometry is directly
> comparable to E3 (same activations, same 50/50 problem split) and Phase 4's high-rank sweep can
> reuse it (256 train problems support DiffPCA ranks up to ~250 without the fit becoming noise, D3).
> Rank-10 geometry is already stable well below this; re-running at the `n = 150` floor gives the
> same verdict and near-identical numbers (overlap 0.717, max angle 89.6°).

### Artifacts (model-stamped; `<model>` = `Qwen2.5-1.5B-Instruct`)

| File | Contents |
|---|---|
| [`results/E4/<model>/E4_phase0_decision_gate_<model>.csv`](../../results/E4/Qwen2.5-1.5B-Instruct/E4_phase0_decision_gate_Qwen2.5-1.5B-Instruct.csv) | the collinearity gate metrics at the intervention layer |
| `figs/E4.0_geometry_preflight_<model>.png` | (a) projector-distance heatmap across the five subspaces; (b) Alg1-vs-DiffPCA principal angles across depth; (c) DiffPCA scree at layer 14 |
| [`scripts/e4_diffpca_angular_vs_raw_geom.py`](../../scripts/e4_diffpca_angular_vs_raw_geom.py) | reproduces the angular-vs-raw DiffPCA geometry reconciliation below |
| [`results/E4/<model>/E4_phase2_frontier_<model>.csv`](../../results/E4/Qwen2.5-1.5B-Instruct/E4_phase2_frontier_Qwen2.5-1.5B-Instruct.csv) | Phase-2 language/content probe accuracy per subspace × λ |
| [`results/E4/<model>/E4_phase2_tableA_<model>.csv`](../../results/E4/Qwen2.5-1.5B-Instruct/E4_phase2_tableA_Qwen2.5-1.5B-Instruct.csv) | Table E4.A — raw vs full-ablation (λ=1) probe accuracy per subspace |
| `figs/E4.1_disentanglement_frontier_<model>.png` | Fig E4.1 — content-vs-language frontier (bottom-right = ideal), λ as a path per subspace |
| [`results/E4/<model>/E4_phase3_behavioral_<model>.csv`](../../results/E4/Qwen2.5-1.5B-Instruct/E4_phase3_behavioral_Qwen2.5-1.5B-Instruct.csv) | Phase-3 per-generation records (correct, output script/lang) |
| [`results/E4/<model>/E4_phase3_tableB_<model>.csv`](../../results/E4/Qwen2.5-1.5B-Instruct/E4_phase3_tableB_Qwen2.5-1.5B-Instruct.csv) | Table E4.B — paired accuracy deltas vs clean with bootstrap CIs |
| `figs/E4.2_accuracy_vs_lambda_<model>.png` | Fig E4.2 — MATH accuracy vs λ, Alg1 vs DiffPCA |
| `figs/E4.3_per_language_accuracy_<model>.png` | Fig E4.3 — per-language accuracy, clean vs ablate (λ=1) |

## Phase 0 — geometry pre-flight

### Decision gate (intervention layer 14)

Orthogonal-subspace reference distance \(\sqrt{2r} = 4.472\).

| metric | value |
|---|---|
| `subspace_overlap` (1 = same span) | **0.7176** |
| `projector_distance` \(\lVert P_a - P_b\rVert_F\) | 2.3767 |
| distance / \(\sqrt{2r}\) | 0.5315 |
| max principal angle | **81.12°** |
| min principal angle | 2.48° |

**Decision: Alg1 and DiffPCA DIVERGE at the intervention layer** (rule of thumb: collinear ⇔
overlap > 0.9 **and** max angle < ~25°; here overlap 0.72 and max angle 81.1° fail both). So the
downstream behavioral contrasts are **not** foreordained to be noise — **the full E4 behavioral
ladder (Phases 2–4) is warranted**, not just the rank sweep.

### Pairwise subspace geometry at layer 14 (Fig E4.0a)

Projector distance (0 = identical span, 4.472 = orthogonal):

| | alg1 | none | diffpca | pooled | random |
|---|---|---|---|---|---|
| **alg1** | 0.00 | 0.00 | 2.38 | 3.39 | 4.45 |
| **none** | | 0.00 | 2.38 | 3.39 | 4.45 |
| **diffpca** | | | 0.00 | 2.81 | 4.46 |
| **pooled** | | | | 0.00 | 4.46 |
| **random** | | | | | 0.00 |

- **`alg1` ≡ `none`** (distance 0.00) — the same PCA-unification identity E3 reports; the anchor
  refinement is a no-op at the subspace level (E3_results "Note").
- **DiffPCA is genuinely its own subspace:** ~equidistant-ish from Alg1 (2.38) and closer to Alg1
  than to the `pooled` content directions (2.81), and both are far from `random` (~4.46). So
  DiffPCA is neither Alg1 nor a content axis — it shares Alg1's dominant directions but adds
  directions Alg1 lacks (the ~81° top principal angle).
- The Alg1-vs-DiffPCA principal-angle spectrum (Fig E4.0b) is **aligned in the low-index
  directions and near-orthogonal in the high-index ones**, consistent across depth around the
  intervention band.

### DiffPCA scree (Fig E4.0c)

At layer 14 the normalized-residual explained-variance ratio decays but has a **heavy tail**: the
top 3 PCs hold ≈ 0.39 (0.201 / 0.110 / 0.080) and the cumulative reaches only **≈ 0.554 at rank
10**, with **no sharp elbow at or before \(L-1\)** — a large share of residual variance still
sits past rank 10. That is the entry point for the Phase-4 rank-`>10` question (H5). (Scree is of
the *angular* fit — scale-free, comparable across models — see E3_results methods addendum.)

### Reconciliation — geometry divergence vs E3's "Alg1 ≈ DiffPCA"

E3 found the DiffPCA per-prompt **capture** ceiling only **+0.027** above Alg1 at 1.5B/L14
(\(\rho\): alg1 0.5344, diffpca 0.5610), and the E4 plan carried that forward as "likely
near-collinear" (both reads are at the same `n = 512`). Phase 0 shows the two rank-10 **spans**
overlap only 0.72 with a top principal angle of ~81°. These are **not** in tension:

- **Capture ≠ geometry.** Both subspaces contain the few dominant translation directions (the low
  principal angles), and the per-prompt translation vectors \(v = h_t - h_s\) concentrate there —
  so both capture \(v\) about equally (similar \(\rho\)). Each subspace *also* holds directions the
  other lacks (the high principal angles); those carry little translation-vector variance, so they
  barely move \(\rho\) while making the spans geometrically distinct. This is consistent with E3's
  H4 within-language remainder (~0.47 at 1.5B): DiffPCA's extra directions plausibly live in that
  remainder (content×language interaction) that Alg1 structurally cannot reach.

- **The divergence is intrinsic to the within-problem-residual PCA, not the angular fit.** A
  control at layer 14 (`scripts/e4_diffpca_angular_vs_raw_geom.py`) rebuilt DiffPCA with a **raw**
  variance PCA instead of the shipped **angular** (`unit_rows`) fit:

  | pair | proj. dist | dist/\(\sqrt{2r}\) | overlap | angles [min, med, max]° |
  |---|---|---|---|---|
  | alg1 vs diffpca (**angular**, shipped) | 2.376 | 0.531 | 0.718 | 2.5 / 16.0 / 81.2 |
  | alg1 vs diffpca (**raw** variance) | 2.759 | 0.617 | 0.620 | 1.3 / 28.8 / 89.4 |
  | diffpca angular vs raw | 1.646 | 0.368 | 0.864 | 1.7 / 9.5 / 67.5 |

  Both DiffPCA variants diverge substantially from Alg1; if anything the **angular fit pulls
  DiffPCA *toward* Alg1** (overlap 0.72 vs raw 0.60; median angle 15° vs 29°), because normalizing
  rows removes the leverage of a few giant-norm prompts and leans on directions common to many
  prompts — which sit closer to Alg1's mean-difference span. So the geometry gate is a real,
  fit-robust result, not an artifact of the massive-activation guardrail. (The fit choice is not
  negligible either — angular vs raw overlap 0.84 — so all E4 geometry here refers to the shipped
  **angular** DiffPCA.)

## Findings against the pre-registered hypotheses

- **H1 (geometry) — supported (1.5B).** DiffPCA and Alg1 are *similar but not identical*: small
  low-index principal angles (min 2.5°) but a nearly-orthogonal top direction (81.1°), overlap
  0.72; both far from `pooled`/`random`. The instance-level construction is a distinct subspace,
  not a re-derivation of Algorithm 1.
- **H2 (capture) — established in E3, not re-run here.** Margin +0.027 at 1.5B (E3_results); the
  small margin was the reason to gate before spending generation budget.
- **H3 (disentanglement) — refuted for DiffPCA (1.5B).** DiffPCA does **not** dominate or match Alg1 on the
  Phase-2 frontier; Alg1 removes language far better (drop 0.517 vs 0.155) at equal content retention. This is
  the "clean negative" the spec §4 flagged as an equally valid result: the reconstruction-optimal subspace
  (E3/H2) and the intervention-optimal subspace **diverge**.
- **H4 (performance) — inconclusive/underpowered (1.5B).** Clean accuracy is near floor (~0.03), so paired
  deltas are not significant (all CIs cross 0). The robust behavioral signal is output-script collapse: Alg1
  ablation triggers the Chinese attractor (~47% Han) while DiffPCA does not — re-run at scale for H4 proper.
- **H5 (dimensionality, rank > 10) — pending Phase 4.** Motivation intact: the layer-14 scree has
  a heavy tail (cumulative only ~0.55 at rank 10, no elbow ≤ 10) and DiffPCA holds directions Alg1
  structurally cannot (the ~81° angle).

## Phase 2 — disentanglement (probe frontier)

Held-out (test-split) activations at layer 14 were ablated with `intervene.ablate(H, M_s, λ)` over
`λ ∈ {0, 0.25, 0.5, 0.75, 1.0, 1.25}`; two leave-**problems**-out probes then read language ID (11-way,
↓ = removed) and problem **subject** (7-way `type`, ↑ = reasoning kept). Chance floors (label-permutation):
**language 0.090**, **content 0.161**. Raw (λ=0) baseline: **language 0.987**, **content 0.536**.

### Table E4.A — raw vs full-ablation (λ=1), held-out probe accuracy

| subspace | lang raw | lang λ=1 | lang drop | content raw | content λ=1 | content drop |
|---|---|---|---|---|---|---|
| **alg1** | 0.987 | **0.469** | **0.517** | 0.536 | 0.544 | −0.008 |
| **none** | 0.987 | 0.470 | 0.517 | 0.536 | 0.545 | −0.008 |
| **diffpca** | 0.987 | **0.832** | **0.155** | 0.536 | 0.544 | −0.008 |
| pooled | 0.987 | 0.975 | 0.012 | 0.536 | 0.497 | 0.040 |
| random | 0.987 | 0.987 | −0.000 | 0.536 | 0.535 | 0.001 |

### Read-out — **Alg1 dominates DiffPCA on the frontier (H3 negative for DiffPCA)**

- **Alg1 (≡ `none`) is the best disentangler.** It drops language decodability the most (0.987 → **0.469**,
  a 0.517 fall) while *preserving* content (0.544, unchanged, well above the 0.161 floor). On the Fig E4.1
  frontier it sits furthest **bottom-right** (language down, content kept).
- **DiffPCA disentangles far *worse* at matched rank 10** — language only 0.987 → **0.832** (drop 0.155),
  content preserved identically. This is the pre-registered **H2 ⇏ H3 divergence made concrete**: DiffPCA
  captures *more* per-prompt translation variance (E3, +0.027 ρ) yet its rank-10 span, spread thin across
  the heavy-tailed per-prompt residual directions (Phase-0 scree: cumulative only ~0.55 at rank 10), fails
  to align with the dominant *mean-difference* language directions Alg1 nails — so ablating it barely dents
  the language probe. **Capturing translation ≠ removing language.**
- **Controls behave.** `pooled` (content directions) barely touches language (0.975) but is the only subspace
  that *hurts* content (0.536 → 0.497) — confirming it holds reasoning, not language. `random` moves nothing
  (0.987 / 0.535), the null anchor.
- **Even Alg1 does not fully remove language** at rank 10 / single mid-layer: 0.469 ≫ the 0.090 floor. Full
  removal likely needs multi-layer ablation (cf. E2's multi-layer escape) or higher rank — a scope follow-up.
- **λ shape.** Language accuracy is minimized at **λ=1.0** and folds *back up* at λ=1.25 (alg1 0.98, diffpca
  0.98): over-ablation re-introduces the (sign-flipped) component, so the probe recovers it. λ=1.0 is the true
  full-removal point; the frontier paths in Fig E4.1 are V-shaped in language accuracy.

## Phase 3 — behavioral MATH accuracy under ablation

Generation with `intervene.interventions` (single mid-layer `M_s`, all positions + every decode step, no
re-injection — the repo baseline, spec §5). Prototype size: **N_GEN = 12** held-out problems (paired),
languages **en, sw, te, th, bn**, conditions `clean` + {`alg1`, `diffpca`} × `λ ∈ {0.5, 1.0}`, greedy,
`max_new = 220`. Scored with `scoring.is_correct(extract_pred(·), gold)`; output script via `scoring.script_dom`.

> **Caveat — underpowered.** Clean MATH accuracy on 1.5B over this stratified (Level-5-heavy) held-out set is
> **~0.033 pooled** (2/60), i.e. near floor. With N_GEN=12/language every paired accuracy delta in Table E4.B
> has a bootstrap CI spanning 0, so **no H4 accuracy claim is warranted at this scale** — the headline
> behavioral head-to-head must be re-run at 3B/7B with N_GEN ≈ 100–200.

### Table E4.B — paired accuracy deltas vs clean (pooled row; bootstrap 95% CI over problems)

| condition | clean | ablated | Δ | 95% CI |
|---|---|---|---|---|
| alg1 @ λ=0.5 | 0.033 | 0.050 | +0.017 | [−0.033, +0.067] |
| diffpca @ λ=0.5 | 0.033 | 0.050 | +0.017 | [−0.033, +0.083] |
| alg1 @ λ=1.0 | 0.033 | 0.100 | +0.067 | [−0.017, +0.167] |
| diffpca @ λ=1.0 | 0.033 | 0.017 | −0.017 | [−0.050, 0.000] |

All CIs include 0 (see caveat). The suggestive-but-not-significant pattern (Alg1 ablation nudges accuracy up,
DiffPCA down at λ=1) mirrors Phase 2 but is not reliable at N=60.

### The robust Phase-3 signal — **output-script collapse (the Chinese attractor)**

The dependable read at this scale is *output form*, not accuracy. Dominant output script by condition
(over 60 generations each):

| condition | Latin | Han (Chinese) | other/none |
|---|---|---|---|
| clean | 58 | 0 | 2 (Thai) |
| alg1 @ λ=1.0 | 32 | **28** | 0 |
| diffpca @ λ=1.0 | 50 | 0 | 10 (empty/none) |

- **Alg1 full-ablation collapses ~47% of outputs to Chinese/Han script** — the same **Chinese-attractor**
  E2 documented at 1.5B: the subspace that removes language decodability *best* (Phase 2) also most
  destabilizes generation toward the model's dominant non-target language.
- **DiffPCA ablation is gentler on output form** (0 Han; mostly Latin, some empty) — consistent with it
  removing *less* language signal (Phase 2). So the two subspaces trade off cleanly: Alg1 = stronger, more
  disruptive removal; DiffPCA = weaker, less disruptive. Neither yields "same reasoning, target language kept"
  at 1.5B under this coarse scope.

## Phase 4 — DiffPCA rank sweep north of 10 (H5) — PENDING

*Not yet executed.* Plan: rebuild DiffPCA at `r ∈ {10, 15, 20, 30, 50, 100}` (the `n = 512` cache
already in use supports stable high-rank fits up to ~250, D3), re-run E3 capture and the Phase-2
frontier at each rank, with the rank-10 Alg1/`none` baselines as horizontal lines and the scree
overlaid (Fig E4.4, Table E4.C).

## What this hands to the 3B/7B scale-out

1. **The gate is not a null at 1.5B** — Alg1 and DiffPCA are geometrically distinct (overlap 0.72),
   so the behavioral ladder is worth running. Re-run Phase 0 on 3B/7B via `Config(model_name=...)`
   before assuming the same; E3 showed 7B is the divergent operating point (massive activations,
   DiffPCA−Alg1 capture gap +0.100), where this geometry gap is expected to be even wider.
   - **Carry the Phase-2 verdict forward as the sharp prior:** at 1.5B, *more captured translation
     variance bought DiffPCA worse disentanglement*. The 7B question is whether the +0.100 capture gap
     (vs +0.027 here) finally flips this — i.e. whether DiffPCA's extra directions become *usable* for
     removal, or remain reconstruction-only. Phase 2 is cheap (no generation) and should be the first
     thing re-run on 3B/7B.
   - **Phase 3 needs real power to matter:** at 1.5B clean accuracy is ~0.03, so H4 is untestable here.
     Scale-out must use a larger, easier-skewed or bigger-model run (N_GEN ≈ 100–200) — and should track
     the **output-script collapse** metric, which was the only reliable behavioral signal at 1.5B.
2. **All E4 geometry uses the angular (`unit_rows`) DiffPCA fit** — mandatory on any
   massive-activation model (7B). Screen each new model with the `extract` massive-activation
   diagnostic (E3_results §4) before trusting any variance-based geometry.
3. **The Phase-4 rank sweep is the unique payoff** (already on the `n = 512` cache); the
   heavy-tailed, elbow-free layer-14 scree is the standing motivation.
