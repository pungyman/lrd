# E3 — Results: steering-vector residuals against the language subspace

Companion to the spec [E3_steering_vector_residuals.md](E3_steering_vector_residuals.md).
This records the first executed run and the read of it. Re-running
[`notebooks/04_E3_residuals.ipynb`](../../notebooks/04_E3_residuals.ipynb) reproduces every
number here from the cached activations (no model load needed).

## Run configuration

| | |
|---|---|
| model | `Qwen/Qwen2.5-1.5B-Instruct` (28 layers, \(d = 1536\)) |
| languages | \(L = 11\): `bn de en es fr ja ru sw te th zh` |
| samples | \(n = 512\) problems, **stratified** by (level × type), seed 0 |
| split | 256 train / 256 test problems (subspaces fit on train, \(\rho\) on held-out) |
| pairs | 55 unordered language pairs |
| rank | \(r = 10 = L-1\) |
| metric | \(\rho(v) = \lVert M_s M_s^\top v\rVert^2 / \lVert v\rVert^2\), the captured fraction |

### Artifacts

| File | Contents |
|---|---|
| [`results/E3_headline_by_layer.csv`](../../results/E3_headline_by_layer.csv) | \(\rho\)-vs-layer per subspace (per-prompt **and** mean-vec), all 28 layers |
| [`results/E3_tableA_midlayer.csv`](../../results/E3_tableA_midlayer.csv) | mid-layer (14) headline \(\rho\) ± bootstrap CI + gap-to-DiffPCA |
| `figs/E3.1_rho_vs_layer.png` | per-prompt \(\rho\) vs layer, five subspaces, floors shaded |
| `figs/E3.2_pair_heatmap.png` | \(L\times L\) per-pair \(\rho\) (alg1) at layers 4 / 14 / 23 |
| `figs/E3.3_perlang_heatmap.png` | per-language \(\rho\) × layer (alg1) |
| `figs/E3.4_mean_vs_perprompt.png` | mean steering vector vs per-prompt \(\rho\) (the H4 gap) |

## Headline table (mid layer 14)

DiffPCA per-prompt ceiling = 0.5509.

| subspace | per-prompt \(\rho\) | 95% CI | mean-vec \(\rho\) | gap to DiffPCA |
|---|---|---|---|---|
| alg1 | 0.5344 | [0.5236, 0.5446] | **1.0000** | 0.0165 |
| none | 0.5344 | [0.5236, 0.5446] | **1.0000** | 0.0165 |
| diffpca | **0.5509** | [0.5435, 0.5582] | 0.8534 | 0.0000 |
| pooled | 0.5039 | [0.4975, 0.5104] | 0.7421 | 0.0470 |
| random | 0.0071 | [0.0070, 0.0072] | 0.0067 | 0.5438 |

random floor `rank/d` = 0.0065.

## Findings against the pre-registered hypotheses

**H1 (capture) — supported.** Per-prompt translation vectors are captured at \(\rho \approx 0.53\)
mid-network, ~75× above the `random` floor (0.007 ≈ `rank/d`) and a clean ~0.03 above the
`pooled` content floor (0.504). The ordering `random` ≪ `pooled` < `alg1`/`none` ≤ `diffpca`
holds at every layer, so \(\rho\) is tracking *language* structure, not raw variance or
dimensionality. Beating `pooled` is the load-bearing comparison and it is beaten everywhere.

**H2 (layer profile) — supported, with a sharper trough than expected.** \(\rho\) is U-shaped
over depth: ~0.62 in early layers, a minimum of **0.479 at layer 16** (the headline reads layer
14 = 0.534, i.e. conservatively on the near side of the trough), then a steep climb to ~0.85–0.90
in the last ~6 layers. The late rise is the expected output-language re-emergence (the residual
stream collapses onto token/language-identity directions near the head). The **mid-network
minimum (layers ~13–16) is where language and content are maximally entangled** — exactly the
regime where swap/ablation interventions (E2/E4) are hardest and most informative.

**H3 (language structure) — supported.** English is the brightest row at every depth
(`fig E3.3`): `en` translation vectors are best captured by the mean-based subspace, consistent
with English as the pivot / highest-resource language. The per-pair heatmaps (`fig E3.2`) are
otherwise smooth — no single pair is pathologically low — and brighten roughly uniformly by
layer 23. No language is badly under-represented by `M_s`.

**H4 (mean vs instance gap) — this is the result.** The *mean* steering vector is captured
essentially perfectly by the mean-based subspaces (`alg1`/`none` mean-vec \(\rho = 1.000\) at all
layers — the algebraic identity from the PCA unification, confirmed numerically). But individual
held-out translation vectors only reach \(\rho \approx 0.53\). The **~0.47 gap** (shaded band in
`fig E3.4`) is the share of each translation that the shared language axis cannot represent:
within-language noise + content×language interaction. Operationally: "move this problem from
English to Thai" is a well-defined *average* direction, yet for any *specific* problem only about
half the actual shift lies along it.

**DiffPCA ceiling — Algorithm 1 is near-optimal.** The metric-optimal, content-invariant
subspace (`diffpca`) reaches only 0.5509 per-prompt vs `alg1`'s 0.5344 — a gap of **0.0165**. The
cheap mean-difference construction (Algorithm 1, fit from just 11 mean vectors) leaves almost
nothing on the table at rank 10. `diffpca`'s mean-vec \(\rho\) is *lower* (0.853, not 1) precisely
because it is not built to contain the mean — it trades that tautological fit for per-prompt
coverage.

**Directional sanity (§7) — passes.** `max |ρ(s→t) − ρ(t→s)|` over all 110 ordered pairs
= `0.00e+00`. \(\rho\) is sign-invariant, so the 55-unordered sweep loses nothing; genuine
directional asymmetry would need a directed construction (deferred to E4).

## What this hands to E4

1. **A per-prompt ceiling to beat:** DiffPCA gains only +0.0165 over Alg1 at rank 10, so if
   DiffPCA is to matter it must come from **rank > 10** (the (instances × per-problem centering)
   cell that Alg1 structurally cannot reach) — directly motivating the Phase-4 rank sweep / H5.
2. **A depth window for interventions:** language and reasoning are maximally entangled at
   layers ~13–16 (\(\rho \approx 0.48\)–0.53) and maximally separated near the output
   (\(\rho \approx 0.9\)); ablation/swap effects should be read against this profile.
3. **A quantified H4 gap (~0.47):** the within-language remainder is large, which is the concrete
   argument for higher-rank / content-residualized subspaces.

## Caveat

Single small model (1.5B). The notebook's `MODEL_NAME` knob reruns this on the local ladder
(Qwen2.5 {1.5B, 3B, 7B}, Qwen3 {1.7B, 4B, 8B}); the U-shaped profile and the small Alg1↔DiffPCA
gap should be confirmed at 7B/8B before being treated as general.
