# E7 — local fixed-λ head-to-head: Alg1 vs DiffPCA (Qwen2.5-3B, no tuning)

**Status:** complete for 6 languages (2026-07-26). Run locally on an Apple M5 Pro (MPS).
**Artifacts:** `results/E5_E7_fixedhth_b{1,2}_*_Qwen2.5-3B-Instruct.csv` (per-item),
`results/E7_fixedhth_{paired,lowres}_b*`, figure `results/E7_fixedhth_summary_Qwen2.5-3B-Instruct.png`.
**Reproduce:** `HTH_LANGS=<langs> HTH_BATCH=<tag> uv run python scripts/e7_fixed_headtohead.py`
(loads the cached rank-10 bases `results/E7_fixedhth_subs_..._n7500.pt`); report with
`uv run python scripts/e7_fixed_report.py`.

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

## Results (n=250/lang; 2 high-resource: en, de + one non-floored: th; 4 low-resource: bn, sw, te, th)

### Accuracy
| lang | clean | alg1 | diffpca |
|---|---|---|---|
| en | 0.812 | 0.748 | 0.692 |
| de | 0.668 | 0.592 | 0.568 |
| th | 0.576 | 0.524 | 0.500 |
| bn | 0.328 | 0.380 | 0.288 |
| sw | 0.064 | 0.068 | 0.040 |
| te | 0.052 | 0.132 | 0.096 |

### Response fidelity (answer in target language)
| lang | clean | alg1 | diffpca |
|---|---|---|---|
| en | 1.000 | 1.000 | 1.000 |
| de | 1.000 | 0.040 | 0.012 |
| th | 0.992 | 0.000 | 0.012 |
| bn | 1.000 | 0.000 | 0.077 |
| sw | 1.000 | 0.016 | 0.464 |
| te | 1.000 | 0.000 | 0.323 |

### Joint (correct AND in target language)
| lang | clean | alg1 | diffpca |
|---|---|---|---|
| en | 0.812 | 0.748 | 0.692 |
| de | 0.668 | 0.028 | 0.008 |
| th | 0.572 | 0.000 | 0.004 |
| bn | 0.328 | 0.000 | 0.008 |
| sw | 0.064 | 0.004 | 0.016 |
| te | 0.052 | 0.000 | 0.020 |

## The three findings

**1. On accuracy, Alg1 ≥ DiffPCA everywhere.** diffpca − alg1: en −0.056, de −0.024, th −0.024,
bn −0.092 (CI [−0.164, −0.020], sig.), sw −0.028, te −0.036. **Low-resource pooled: −0.045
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

## The crucial caveat

This is the **untuned fixed schedule.** The fidelity collapse is precisely what the **re-inject band**
(high-layer λ<0) is designed to prevent — restoring output-language fluency after mid-layer ablation.
Untuned, it is not doing its job. So finding #3 indicts *the untuned fixed schedule*, not tuned
DiffPCA/Alg1. **Open question (the natural next step, cluster-scale): does per-language λ tuning buy
the fidelity back, and does the joint-metric verdict survive tuning?** That is the nb08 machinery.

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
