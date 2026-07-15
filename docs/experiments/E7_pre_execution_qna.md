# E7 — pre-execution understanding check (QnA)

Six claims stated before executing [E7](E7_diffpca_x_operator.md), each verified against the design
doc **and** the source code (with an adversarial re-check). Verdicts and the accurate version below.
Citations are `file:line` / `doc §section`.

| # | Your claim | Verdict |
|---|---|---|
| Q1 | Testing DiffPCA + new operators vs Alg1 + orthogonal projection; better lang↔reasoning disentanglement ⇒ ↑MGSM | ✅ **confirmed, with 4 framing nuances** |
| Q2 | Entire MATH corpus; non-thinking mode | ⚠️ **half wrong** — corpus ✓, "non-thinking" is extraction-only |
| Q3 | Reasoning models: thinking ON during MGSM eval | ✅ **confirmed** (+ env-var gotcha) |
| Q4 | Explore both angular ON and OFF for DiffPCA | ✅ **confirmed — but only on 9/13 models** |
| Q5 | Build + eval DiffPCA at ranks north and south of 10 | ✅ **confirmed — two different machineries** |
| Q6 | Dev/test split is a random split | ✅ **confirmed — seeded, per-language, paired** |

---

## Q1 — What the experiment tests

**Verdict: correct topic, but the framing collapses four things worth keeping straight.**

E7 is a **2×3 outer product** at matched rank *r = 10*: **span** (Alg1 mean/Δ-span vs angular
DiffPCA-residual span) × **operator** (hard orthogonal projection / LEACE-oblique / Wiener-soft)
— [E7 §1 L23-24]. Nuances:

1. **"Alg1 and orthogonal projection" are not two competitors.** Alg1 *is* the mean-span **run
   through** the hard orthogonal-projection operator (`projection_edit` == `intervene.ablate`,
   [operators.py:258-264]). Orthogonal projection is the *operator column*; DiffPCA is the **same**
   hard-projection operator with a different span. So the axes are *span* and *operator*, not four
   flat baselines. [E7 §1 L31]
2. **DiffPCA is not a "new operator."** It's a prior arm (E4/E5). The genuinely new operators are
   **LEACE / Wiener**, and the genuinely new E7 cells are the **two crosses** — the angular DiffPCA
   basis *injected* into LEACE/Wiener (`leace_edit(basis=M_s^diff)` / `wiener_edit(basis=…)`),
   span held fixed so only the edit changes. [E7 §1 L32, §3 L88-91]
3. **The real question is whether span-quality and operator-quality *compound*** (H5/G4): do the
   crosses beat **both** parents on the frontier? A tie ⇒ **redundant**; below a parent ⇒
   **interfere**. Both nulls are valid, recordable results — don't presume the positive branch.
   [E7 §4 H5 L119-123]
4. **"Improving accuracy" is measured two different ways** — this is the one to internalize:
   - **Span axis (DiffPCA vs Alg1, H2/H3):** judged on **raw paired MGSM test accuracy** at
     matched rank. Your "↑ accuracy on MGSM" is *literally correct here* — H2 pass rule is
     `paired Δ(diffpca − alg1) ≥ 0` on test accuracy. [E7 §4 H2 L103-107, H3 L108-113]
   - **Operator / cross axis (H4/H5):** judged on the **accuracy-vs-DOSE Pareto frontier**
     (`dose = Σ_ℓ λ_ℓ² e_ℓ`, `operators.edit_energy` / `tuning.pareto_front`) at **equal-or-better
     response fidelity** (G3) — *not* raw accuracy and *not* the raw-λ argmax, because operator edit
     energies differ 10–40× at equal λ. [E7 §8 L274-277, §4 G3 L138]
5. **Disentanglement axis is language↔*content*** (ablate language identity, preserve
   reasoning/content); reasoning-preservation + response-fidelity are the **guardrails**, not the
   other side of a symmetric trade. "language↔reasoning" is loose. [shared_methods §5.4]
6. **MGSM is the sole headline eval.** M-MMLU / XWinograd only define the *benchmark-disjoint
   construction corpus* — they don't enter H1–H5. [E7 §2 L51-52]

---

## Q2 — "Entire MATH corpus; non-thinking mode"

**Verdict: corpus ✓; "non-thinking" is true only of the (already-banked) extraction stage.**

- **Entire MATH corpus — ✓ for the headline behavioral phases.** P3/P4 fit every span/operator/
  scatter on the **full n = 7500** parallel-MATH corpus (audit #9 supersedes the old "train-half"
  wording). [E7 §2 L55-56]. *Caveat:* the P2 cache/probe **screen** fits on `n/2` — a screen-vs-eval
  asymmetry, explicitly not a leak. If "entire corpus" was meant to cover P2, it's over-broad.
- **"Non-thinking mode" — ✗ as a blanket description of the run.** Two distinct stages:
  - **Extraction = thinking-OFF**, and it's **already banked** (n=7500 caches). *Do not
    re-extract.* [E7 §2 L61-64; extract.py:194-197]
  - **MGSM eval = thinking-ON for the 6 reasoning models**, direct-answer greedy for the 7
    non-reasoning ones. Running the reasoning eval non-thinking deviates from the Zhao protocol the
    whole design is faithful to. [E7 §6 L216-219; evaluate.py:237]
- Even for reasoning models the **intervention is prompt-only** — thinking-ON refers to the decode
  producing a `<think>` trace that's stripped before scoring, not to editing the trace.
- **Stale doc text to ignore/scrub:** lines **69** ("fit on the same train half") and **280** ("all
  fit on parallel-MATH train only") contradict the audit #9 full-corpus correction. The full-corpus
  statement is authoritative.

---

## Q3 — "Reasoning models: thinking ON during MGSM eval"

**Verdict: confirmed.** `enable_thinking = spec.is_reasoning` is resolved at eval time
([evaluate.py:237]); all 6 `REASONING_6` specs set `is_reasoning=True` ([models.py:99-113]); scope
defaults to `prompt_only` ([intervene.py:60]) so the edit touches only the prefill and the reasoning
trace + answer pass through untouched; `scoring.strip_reasoning` drops everything up to the last
`</think>` before scoring. Non-reasoning models eval direct-answer greedy. Nuances:

- **Env-var gotcha:** `E5_ENABLE_THINKING` globally forces the flag on/off for **all** models
  ([models.py:129-131]) — would silently flip thinking on non-reasoning or off on reasoning models.
  **Confirm it's unset.**
- **"Fixed seed" is per-batch:** `torch.manual_seed(gen.seed + batch_index)` ([evaluate.py:124]) —
  deterministic and matched across clean/intervention arms for paired deltas, but not one literal
  seed for the whole eval.
- **GLM-Z1 / R1 templates always emit `<think>`** regardless of the flag; the real safety net that
  thinking-ON is honored there is `strip_reasoning`, not the `enable_thinking` kwarg. [corpus.py:143-145]
- **Differential-truncation risk:** the 16384 cap can clip a rambling trace before the answer.
  Audit `truncation_rate` in the reasoning-arm aggregate after the run; keep
  `E5_REASON_MAX_NEW_TOKENS` unset so the cap holds.

---

## Q4 — "Explore both angular ON and OFF for DiffPCA"

**Verdict: confirmed — but coverage is 9/13, not universal.**

- **Raw (angular=OFF)** runs as a fully-tuned sibling arm on the **9 non-forced** models
  (Qwen2.5-1.5B/3B, Llama-3.1-8B, Mistral-7B, Phi-3.5-mini, gemma-2-2b, Qwen3-1.7B/4B, GLM-Z1-9B).
  [e6_phase2_behavioral.py:198-204]
- **Skipped on the 4 forced** models (Qwen2.5-7B, Qwen3-8B, R1-7B, R1-14B), where G2 forces angular
  and a raw fit is invalid (DiffPCA collapses below Alg1). That skip is **itself the reported
  finding**, not a gap to fill. [models.py:140-149; E7 §4 G2 L137]
- **The headline `diffpca` arm is angular=True on all 13 models** for cross-model comparability —
  raw never *replaces* the headline; it's an added angular-vs-raw ablation (lever 3). [E7 §8 L286-287]
- **Raw is projection-only.** The two cross cells inject the **angular** basis only — raw is *not*
  crossed into LEACE/Wiener.
- Note the gate is `angular_forced()` (`angular=="forced"`, ≥~1000× ratio), **not** "has massive
  activations": Llama (86×) and GLM-Z1 (345×) have massive activations but are below threshold, so
  they still get the raw arm.

---

## Q5 — "Build + eval DiffPCA at ranks north and south of 10"

**Verdict: confirmed — but north and south are two different code paths, not one symmetric sweep.**

| | North of 10 | South of 10 |
|---|---|---|
| grid | `rank_sweep` {10,15,20,30,50,100} | `rank_below10` {1,2,3,5,8,10,15,20} |
| languages | **all** eval langs | **low-resource pool only** (sw/te/th/bn) |
| λ discipline | **frozen** at the r=10 λ\* | **re-tuned** per rank (`coordinate_search`) |
| de-confound | dose column + Haar-random-r floor | **none** (plain λ-retuned acc-vs-rank) |
| wiring | in the P3 chain | **standalone `scripts/rank_below10.py` — launch manually per model** |

[tuning.py:48-52; E7 §4 H3 L110-111, §5 P3 L176; rank_below10.py:1-6,45-46]

- **Neither sweep is a selection or a headline.** The rank-matched **r=10** point stays the
  head-to-head; a test-curve peak is *descriptive only*. The only honest rank selection is the
  **dev-side** `select_rank_1se` (nb08 §4a), gated by a dose-matched r=10 arm and a random-r\* floor.
  [E7 §7 L254-262]
- **Pin `--langs` deliberately** on `rank_below10.py`: default is the low-resource four; override
  only if you actually want south-of-10 across all 11 langs (that departs from the doc's read).

---

## Q6 — "Dev/test split is a random split"

**Verdict: confirmed — a seeded, deterministic, per-language, paired random split.**

`benchmarks.split_dev_test` ([benchmarks.py:180-197]): a **seeded (seed=0)** uniform permutation,
**50/50** (`dev_frac=0.5`), keyed on the stable item `id` (order-independent, reproducible — rerun
gives the identical partition). Nuances:

- **Per (task, language) separately**, not one global pooled split — ~half of *each* language's
  items are dev. [e6_phase2_behavioral.py:397]
- **Unstratified** (plain uniform; no tier/difficulty/gold balancing). Low-resource pools arise at
  tune time, not from the split.
- **Paired across arms:** the split runs once per language and every arm (alg1, diffpca, leace,
  wiener, crosses, clean) reuses the same `dev_by_lang`/`test_by_lang` — contrasts stay paired.
- The **dev half is further subsampled** for tuning (`N_DEV_GEN`, ~60 items on the full run) via a
  separate seeded draw; the reported **test half is used whole**.
- **Separate from the MATH construction corpus.** Don't conflate `geometry.split_problems` (corpus)
  with `benchmarks.split_dev_test` (eval items). The reported deltas are guarded by
  benchmark-disjointness of MATH, *not* by this split.

---

## Pre-execution checklist (consolidated)

**Environment / config**
- [ ] `E5_ENABLE_THINKING` **unset** (don't force the thinking flag globally).
- [ ] `E5_REASON_MAX_NEW_TOKENS` **unset** → 16384 reasoning cap holds.
- [ ] `scope` stays default `prompt_only` for every arm (not `all_steps`).
- [ ] `SEED=0`, `DEV_FRAC=0.5` in `e6_phase2_behavioral.py` (L81/L86) and nb08.
- [ ] `n_samples=7500` for span/operator/scatter construction.

**Data / caches**
- [ ] **Do not re-extract** — point at the banked n=7500 thinking-OFF activation caches.
- [ ] Every MGSM item has `meta['id']` (else `split_dev_test` falls back to positional index and
      silently re-partitions).

**Model-conditional behavior**
- [ ] 4 forced tags still carry `angular="forced"` (Qwen2.5-7B, Qwen3-8B, R1-7B, R1-14B);
      P0 massive-activation screen actually ran.
- [ ] Expect `diffpca_raw` **absent** from `E6_phase2_*` for the 4 forced tags.
- [ ] Reasoning tier launched via `e5_scaleout.py --tier reasoning|all` (so `is_reasoning=True`
      specs resolve, not `ModelSpec()` greedy defaults).

**Sweeps**
- [ ] `scripts/rank_below10.py` launched **manually per model** (not in the P3 chain); `--langs`
      set deliberately.
- [ ] Report **r=10** as the head-to-head; any rank picked off a *test* curve is descriptive-only.

**Read-out discipline**
- [ ] Span axis (DiffPCA vs Alg1): raw paired MGSM test accuracy at matched rank.
- [ ] Operator / cross axis: accuracy-vs-**dose** frontier at equal-or-better fidelity (G3), not
      raw-λ argmax.
- [ ] Record G4 nulls (redundant / interfering) as results.

**Doc hygiene (optional)**
- [ ] Scrub stale "train half" / "train only" text at E7 lines 69 and 280 to match audit #9.
