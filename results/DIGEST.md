# LRD run digest — Qwen2.5-7B-Instruct (H100 NVL)

**Deadline:** Sun 2026-07-12 18:00 IST. **S3:** `s3://echome-tts-project/LRD/h100-2026-07-11/`
Pilot (6-lang, n=100) landed Sat evening; follow-ups (full-N 11-lang + rank sweep) running overnight.

## Pilot results (7B, 6 langs, MGSM n=50 test — directional)

**Q1 — diffPCA vs Alg1 (rank-matched r=10):** directional support, concentrated in low-resource
(H3). Significant: MGSM-th +0.22, MMLU-te +0.056, MMLU-bn +0.036. High-resource en −0.08 (Alg1
edge). vs *clean*, diffPCA lifts MGSM th +0.28 / en +0.14 / bn +0.12; flat on MMLU/XWinograd.
Rank sweep: diffPCA peaks at r=10, decays above (no rank-headroom benefit) — but never tested <10.

**Q2 — operators + shrink control:** the stronger result.
- **shrink ≠ alg1 at 7B** (shrink−alg1 MGSM-en −0.22, CI excl. 0): the effect is *specific* to the
  language direction, NOT nonspecific scaling. Overturns the 1.5B "shrink ≈ alg1" reading — the
  deflationary reinterpretation fails at scale. Defends the intervention premise.
- **leace/wiener beat both clean and alg1 on low-resource MGSM**, at ~7–35× less edit than Alg1's
  hard projection. leace−clean significant on bn/en/te/th (4/6 langs) vs Alg1's 1 (en only).
- Synthesis: the **operator** (how you remove) matters more than the subspace estimator; Alg1's
  hard projection is too aggressive; any gentler removal (LEACE/Wiener/diffPCA) helps low-resource.

**Caveats binding all of the above:** every win is on **MGSM — the in-domain (MATH-corpus),
generative benchmark**; MMLU/XWinograd flat (domain×format confound). Pilot N=50.

## Follow-ups (running overnight, ~12h deadline margin)
- **Exp A** — MGSM-only, **all 11 langs, full N (250→125 test)**, re-run nb08 (Q1) + e6_phase2 (Q2).
  - **Q1 DONE (nb08, 2.4h):** the tightening **overturns the pilot headline**. th's +0.22 (n=50)
    **regressed to +0.024, ns** (n=125) — it was a small-N artifact. Surviving picture: diffPCA is
    **broadly but mildly** better than Alg1 (10/11 MGSM langs positive, mean ≈ +0.05), with **bn the
    one clear low-resource win** (+0.136, CI 0.056–0.216) and es (+0.088) also sig. The "large
    low-resource-*specific* diffPCA effect" does NOT hold; it's a small, fairly uniform edge.
    → vindicates the n=50 multiple-comparisons caveat.
  - **Q2 DONE (e6_phase2, full N):** like Q1, the pilot's broad "operator lever beats alg1"
    **collapsed**. leace/wiener beat alg1 on **bn only** (leace +0.24, wiener +0.20, both sig), and
    are significantly **worse** than alg1 on high-resource (de −0.12, es −0.10, zh −0.12). So the
    operator lever is NOT a general win — it's bn-specific. **BUT the specificity result HELD:**
    alg1 sig-beats-clean on de/en/fr/th/zh (+0.11…+0.23), and dose-matched **shrink does NOT
    reproduce it** (shrink−alg1 sig-negative on en/fr/zh; shrink−clean sig on th only). The effect
    is direction-specific, not nonspecific scaling — robust at scale.

## Post-tightening synthesis (the honest picture)
- Both "challenger beats alg1" bets (diffPCA, operators) **largely collapsed** under full N — the
  pilot's dramatic wins (th, broad leace/wiener) were small-N artifacts.
- **What robustly survives:** (a) subspace removal helps MGSM broadly vs clean (alg1 sig on 5
  langs); (b) **shrink ≠ alg1 → specificity** (strongest publishable result); (c) **bn (Bengali)**
  is a clean case where alg1's hard projection fails (+0.016 vs clean) but every gentler method
  wins (diffPCA +0.152, leace +0.256, wiener +0.216 vs clean) — an existence proof for the operator
  argument, not a general law.
- The grand "diffPCA is a better estimator" / "operators beat alg1 broadly" theses do NOT hold at
  full N. Strongest paper is now: specificity (shrink control) + bn case study + the honest null.
- Still MGSM-only (domain confound unbroken → FLORES control matters more now). Exp B (rank<10) next.
- **Exp B** — diffPCA **rank sweep below 10** (ranks 1,2,3,5,8,10,15,20), λ re-tuned per rank, on
  sw/te/th/bn. Tests whether accuracy peaks <10 (language signal low-dimensional; diffPCA extracts
  it more efficiently than Alg1's r=10 cap). Runs after A. ETA ~05–06 IST.
- Deferred by user: FLORES/domain control (breaks the domain confound); 2nd model Qwen3-8B (morning).

Pilot CSVs archived under `results/archive_pilot_n100_6lang/` before full-N overwrote them.
