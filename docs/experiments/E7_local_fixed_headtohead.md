# E7 — local fixed-λ head-to-head: Alg1 vs DiffPCA (Qwen2.5-3B, no tuning)

**Status:** complete — all 11 MGSM languages (2026-07-26). Run locally on an Apple M5 Pro (MPS).
**Artifacts:** `results/E7/Qwen2.5-3B-Instruct/E5_E7_fixedhth_b{1,2,3,4,5,6}_*_Qwen2.5-3B-Instruct.csv` (per-item),
`results/E7/Qwen2.5-3B-Instruct/E7_fixedhth_{paired,lowres}_b*`, figure `results/E7/Qwen2.5-3B-Instruct/E7_fixedhth_summary_Qwen2.5-3B-Instruct.png`;
geometry `results/E7/Qwen2.5-3B-Instruct/E7_fixedhth_geometry_{savedbases,components}_*.csv` + `..._geometry_*.png` and the
canonical `results/E4/Qwen2.5-3B-Instruct/E4_phase0_{angles_by_layer,decision_gate}_*_n7500.csv`.
**Reproduce:** `HTH_LANGS=<langs> HTH_BATCH=<tag> uv run python scripts/e7_fixed_headtohead.py`
(loads the cached rank-10 bases `results/E7/Qwen2.5-3B-Instruct/E7_fixedhth_subs_..._n7500.pt`); report with
`uv run python scripts/e7_fixed_report.py`; geometry with `uv run --with matplotlib python
scripts/e7_fixed_geometry.py`.

## What this is (and is NOT)

A deliberately stripped-down span comparison: **only the subspace differs.** Both arms apply the
*identical* fixed Zhao schedule (`paper_fixed_schedule`: 36 layers → ablate 13–25 @ +0.3, re-inject
26–35 @ −0.3), rank 10, hard projection, `prompt_only`, greedy/512. **No λ/layer tuning** — so this
is NOT the tuned nb08 head-to-head; it isolates *span quality at a fixed operating point*. Subspaces
built on the full **n=7500** MATH cache (angular DiffPCA). MGSM, all 250 test items/lang (no dev/test
split — nothing is tuned).

Three metrics, per item: **accuracy** (numeric answer correct; language-agnostic — Zhao's metric),
**response fidelity** (answer emitted in the target language), and **joint** (correct AND in target
language — the "assistant utility" view).

**Bottom line (all 11 langs).** At this untuned fixed schedule, DiffPCA never beats Alg1 on accuracy
(11/11 negative), and under the joint "correct-and-in-language" metric neither arm beats `clean` on any
language (11/11 net-negative) — the intervention is a net loss once in-language output is required. Only
en and zh (Qwen's strongest) keep fidelity; the rest collapse regardless of script (competence, not
script). The joint metric's DiffPCA-vs-Alg1 verdict just tracks which arm collapses fidelity less and
flips by language — ja (DiffPCA → Chinese) is the standing counterexample to any DiffPCA edge.

## Results (n=250/lang; high-resource: en, de, zh, ru, ja, es, fr; low-resource: bn, sw, te, th — th least floored)

### Accuracy
| lang | clean | alg1 | diffpca |
|---|---|---|---|
| en | 0.812 | 0.748 | 0.692 |
| zh | 0.712 | 0.640 | 0.464 |
| es | 0.704 | 0.636 | 0.580 |
| de | 0.668 | 0.592 | 0.568 |
| ru | 0.632 | 0.608 | 0.488 |
| fr | 0.628 | 0.612 | 0.564 |
| th | 0.576 | 0.524 | 0.500 |
| ja | 0.552 | 0.440 | 0.384 |
| bn | 0.328 | 0.380 | 0.288 |
| sw | 0.064 | 0.068 | 0.040 |
| te | 0.052 | 0.132 | 0.096 |

### Response fidelity (answer in target language)
| lang | clean | alg1 | diffpca |
|---|---|---|---|
| en | 1.000 | 1.000 | 1.000 |
| zh | 1.000 | 1.000 | 0.964 |
| es | 1.000 | 0.000 | 0.020 |
| de | 1.000 | 0.040 | 0.012 |
| ru | 1.000 | 0.000 | 0.000 |
| fr | 1.000 | 0.004 | 0.065 |
| th | 0.992 | 0.000 | 0.012 |
| ja | 0.996 | 0.940 | 0.220 |
| bn | 1.000 | 0.000 | 0.077 |
| sw | 1.000 | 0.016 | 0.464 |
| te | 1.000 | 0.000 | 0.323 |

### Joint (correct AND in target language)
| lang | clean | alg1 | diffpca |
|---|---|---|---|
| en | 0.812 | 0.748 | 0.692 |
| zh | 0.712 | 0.640 | 0.448 |
| es | 0.700 | 0.000 | 0.012 |
| de | 0.668 | 0.028 | 0.008 |
| ru | 0.632 | 0.000 | 0.000 |
| fr | 0.628 | 0.000 | 0.044 |
| th | 0.572 | 0.000 | 0.004 |
| ja | 0.552 | 0.420 | 0.048 |
| bn | 0.328 | 0.000 | 0.008 |
| sw | 0.064 | 0.004 | 0.016 |
| te | 0.052 | 0.000 | 0.020 |

## The findings

**1. On accuracy, Alg1 ≥ DiffPCA everywhere.** diffpca − alg1: en −0.056, zh −0.176 (CI
[−0.240, −0.120], sig. — the widest gap), ru −0.120 (CI [−0.188, −0.052], sig.), de −0.024, th −0.024,
ja −0.056, es −0.056, fr −0.048, bn −0.092 (CI [−0.164, −0.020], sig.), sw −0.028, te −0.036. **Low-resource pooled: −0.045
[−0.071, −0.017] (sig.).** DiffPCA never wins the accuracy comparison — contrary to the naïve H2 hope.

**2. On the joint metric, the low-resource verdict FLIPS to DiffPCA.** diffpca − alg1 (joint):
te +0.020 [+0.004, +0.040] (sig.), bn +0.008 [0, +0.020], th +0.004 [0, +0.012], sw +0.012
[−0.004, +0.032]. **Low-resource pooled: +0.011 [+0.004, +0.019] (sig.).** Same items, opposite
significant conclusion — because **Alg1's low-resource accuracy is a language-collapse artifact**
(fidelity ≈ 0: it answers correctly *in the wrong language*, which MGSM's numeric scorer rewards),
while DiffPCA preserves 8–46% target-language output on the floored langs.

**3. Under the joint metric, NEITHER intervention beats `clean`.** joint(arm) − joint(clean) is
negative for every language, often massively (de −0.66, th −0.57, bn −0.32 for diffpca). The fixed
schedule's apparent accuracy gains on floored langs (Alg1 vs clean: te +0.08, bn +0.05) evaporate
once you require the answer be in-language. **The untuned fixed intervention is net-destructive under
the strict bar.**

**4. zh — where fidelity can't mask it, DiffPCA loses cleanly.** en and zh (Qwen's strongest
languages) are the *only* ones that keep fidelity under the schedule (alg1/diffpca: en 1.00/1.00,
zh 1.00/0.96); every other language collapses — so *which* languages collapse tracks model competence,
not script (zh is non-Latin but robust; de is Latin but collapses). Because zh preserves fidelity on
both arms, there is no buyout to correct for, and DiffPCA's accuracy deficit stands under both metrics:
**diffpca − alg1 = −0.176 [−0.240, −0.120] accuracy and −0.192 joint, both sig. — the widest gap of
any language.** This reframes finding #2: DiffPCA's joint-metric wins were confined to the low-resource
languages and driven by *Alg1's* collapse penalty, not a DiffPCA reasoning advantage; where fidelity
holds, Alg1 wins both metrics.

## The crucial caveat

This is the **untuned fixed schedule.** The fidelity collapse is precisely what the **re-inject band**
(high-layer λ<0) is designed to prevent — restoring output-language fluency after mid-layer ablation.
Untuned, it is not doing its job. So finding #3 indicts *the untuned fixed schedule*, not tuned
DiffPCA/Alg1. **Open question (the natural next step, cluster-scale): does per-language λ tuning buy
the fidelity back, and does the joint-metric verdict survive tuning?** That is the nb08 machinery.

**5. The joint metric's verdict is just *which arm collapses fidelity*, and it flips both ways.**
Across 9 languages the fidelity behavior sorts into four regimes: **both hold** (en, zh — Qwen's
strongest), **both collapse** (de, ru, th), **Alg1 collapses / DiffPCA holds** (bn, sw, te — floored),
and **Alg1 holds / DiffPCA collapses** (ja). ja is the *mirror* of the low-resource case: DiffPCA
collapses Japanese output into Chinese (output-lang under diffpca: zh 0.64, ja 0.22, en 0.14 — a real
shift toward the dominant CJK neighbor, since clean is 100% ja), driving the **largest joint gap of any
language, diffpca − alg1 = −0.372 [−0.432, −0.308]** — pointing the *opposite* direction from te
(+0.020). So neither method is a consistent fidelity-preserver: DiffPCA saves the floored langs but
wrecks Japanese; Alg1 wrecks the floored langs but saves ja/en/zh. The low-resource pool's joint-flip
to DiffPCA (finding #2) is a low-resource-specific effect, not a general edge — **ja is the standing
counterexample**, and it says the fidelity gap is about how each span sits relative to the model's
dominant-language attractors, not about one method being intrinsically gentler.

## Subspace geometry (why the two arms differ at all)

`scripts/e7_fixed_geometry.py` (and the canonical `scripts/e4_phase0_geometry.py`, which agrees to
3 decimals) quantify how similar the Alg1 and DiffPCA (angular, r=10) spans are, per layer. Overlap =
mean cos²θ of the principal angles (1 = identical span; a random rank-10 pair in 2048-dim ≈ 0.005).

- **Highly overlapping in absolute terms.** Per-layer overlap mean **0.82** (range 0.57–0.99), vs the
  random baseline ≈ 0.005 — ~100–200× more aligned than chance. Both methods largely recover the same
  language subspace; they share a near-common direction at every layer (min principal angle ~1°).
- **Divergence peaks at the ablation center.** Overlap falls monotonically across the ablate band
  (13→25) to its **minimum 0.58 at the ρ-trough (layer 25)** — mean principal angle ~40°, tail
  directions near-orthogonal. The schedule removes language through the mid-layer directions where the
  two spans disagree most — the mechanism behind the different intervention qualities.
- **Near-identical at the top.** Layers 31–35: overlap 0.99, angles 1–3°. Re-injection there adds back
  almost the same component for both arms; the differentiation is a mid-layer (ablation) effect.
- **Component-level** (`E7_fixedhth_geometry_components_*.csv`). The two top PCs are *not* the same
  vector (PC0-vs-PC0 = 49–50° at mid/trough). But **DiffPCA's PC0 lives inside Alg1's span** (≤5° at
  every layer) while **Alg1's PC0 sticks ~25–28° out of DiffPCA's span** in the ablation band, and the
  divergence concentrates in the *tail* (low-variance) components (Alg1 comps 6–9 point 44–75° out at
  the trough). The spans agree on the strong directions and disagree on the weak ones.

Figure: `results/E7/Qwen2.5-3B-Instruct/E7_fixedhth_geometry_<tag>.png` (overlap by layer + top-PC-to-span asymmetry).

## Methodological note (why 3 metrics, not a combined one)

Accuracy and fidelity are logged **separately per item** — comparability with Zhao (numeric MGSM is
the field standard) and because the decomposition can't be recovered from a collapsed number (here it
tells us Alg1 *does* improve te reasoning — accuracy 0.132 > clean 0.052 — it just can't say it in
Telugu). The **joint** metric is derived post-hoc and reported as a co-primary for any assistant-utility
claim; it is *decision-relevant* here (opposite significant conclusion), not merely philosophical.

## Ops notes (local MPS reproducibility)

- MPS ≈ 5–12 s/gen (high-resource) to ~12–30 s/gen (floored low-resource); ~8 h compute per 3-lang
  batch of high-resource, ~13 h for floored. **~10–20× slower than the L40S/H100 cluster** for this.
- Bigger eval batches BACKFIRE (memory pressure → swap → slower); default 4096/16 is near-optimal.
- The n=7500 fp32 cache (22.7 GB) build swaps hard on 24 GB (one-time, ~5–6 min); bases then cached.
- **`caffeinate -dimsu` is mandatory** for overnight local runs — b1 lost ~11 h to battery sleep
  before this was added; b2 (caffeinated, on AC) ran clean through the night.
