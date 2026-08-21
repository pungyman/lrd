# Workshop proposal + plan of action — "language substitution" paper

**Written 2026-08-18.** Decision document for salvaging the LRD work into a workshop paper.
Read top to bottom once, then use §8 as the working checklist. Nothing here is assumed —
§1 separates what was verified today from what is still open, and every number is traceable
to an artifact path.

---

## TL;DR

**Claim.** Ablating a low-rank "language subspace" from the residual stream does raise
multilingual math accuracy — by making the model answer in a *different, higher-resource
language*. MGSM scores a number, language-agnostically, so it books this as better reasoning.
Score accuracy and language identity jointly and the reported gains disappear on all six
models we have data for.

**Evidence (already on disk, no GPU needed).** 6 models × 11 languages × 125 parallel problems
× 8–11 intervention arms.

- Of 114 arm × pool cells, **four** show a significant joint-metric gain over the untouched
  model — all on gemma-2-2b, all of them arms restoring target-language output on a model that
  defaults to English. On the other five models: **zero**. Significant losses outnumber wins 56:4.
- The three largest accuracy gains in the matrix carry fidelity **0.504 / 0.699 / 0.317**
  against clean baselines of ~1.00. Qwen2.5-3B Wiener sends bn→en 90/125, ru→en 123/125.
- An oracle English-twin patch bounds the *entire* edit family near zero, and 80–95% of the
  failure-relevant direction lies **outside** the rank-10 frame. That bound is independent of
  how λ was tuned, so it survives the obvious rebuttal.

**Contributions.** (1) A joint metric that makes language substitution visible, applied across
the family. (2) The mirrored trade: the intervention swaps accuracy for language identity in
whichever direction the baseline leaves room — gemma-2-2b already answers low-resource prompts
in English 95% of the time untouched, and there the same knob runs backwards. (3) A prompt-level
control: "answer in English" is the cheap baseline these gains must beat. (4) An upper bound on
the family. (5) A reproducibility note on the reference implementation (λ selected on test;
a layer-index permutation applying the wrong layer's projector; hooks active during decode).

**Cost.** The core result is ~2 days of CPU analysis on data already in git. Everything else is
~35k generations (8–15 GPU-hours). Reasoning tier and sampling variants are cut.

**Venue.** Multi-LLL 2026 (AACL-IJCNLP, archival, 8 pages, **Sep 15 AoE = Sep 16 17:30 IST**),
framed for its Evaluation track. It is a language-*learning* workshop, so §3.3 carries the
framing and §3.5 recommends a scope email first. MRL 2026 closed Aug 10; ARR is the fallback.

**Three-sentence version, for the scope email.** *Multilingual LLMs are often evaluated on
benchmarks that score only the final answer, which cannot detect whether the model actually
replied in the user's language. We show that a family of published interventions for improving
multilingual reasoning raises benchmark accuracy largely by switching the response language,
across six models and eleven languages, and that a joint accuracy-and-language metric removes
the apparent gain. For any learning-facing application the response language is the product, so
we argue this metric should be standard in multilingual evaluation.*

---

## 0 · Executive summary

Four things changed today.

1. **The P0 blocker was never a blocker.** Every per-item CSV on
   `origin/e7-mgsm-results-2026-07-23` carries `output_lang`, `output_script` and `truncated`.
   Coverage is **6 models × 11 languages × 125 parallel problems × 8–11 arms** — not the
   3 models the paper draft assumes. Per-arm/per-language fidelity, the joint metric, the
   bn/sw/th re-pool and cluster-bootstrap CIs are all **CPU-only pandas work on data already
   in git**. No GPU, no re-generation.

2. **The re-read inverts the draft's headline.** Scoring `correct AND answered-in-the-target-
   language`, the operator gains that [`paper/sections/results.tex`](../../paper/sections/results.tex)
   calls "the central result" do not survive. Qwen2.5-3B `wiener_tuned` low-resource accuracy
   0.397 vs clean 0.349 comes with fidelity **0.317 vs 0.995** — joint **−0.213**. Across all six
   models, **no arm improves joint accuracy over the untouched model**, on either resource pool,
   with one exception that turns out to be an artifact (§1.2).

3. **The exception is instructive, not fatal.** gemma-2-2b — the draft's operator showcase —
   answers *low-resource prompts in English 95% of the time with no intervention at all*
   (clean fidelity 0.112). Its "+0.156 Wiener lift" is measured on a model that already ignores
   the input language. Verified by reading the generations, not inferred (§1.3).

4. **The venue is a scope mismatch.** Multi-LLL 2026 is "The Workshop on Multi-modality and
   Multi-lingual **Language Learning**" — an education/tutoring workshop. MRL 2026, the natural
   home, closed **10 Aug**. §3 lays out the framing that makes Multi-LLL viable and the fallback.

**The paper this implies** is not "we built a better intervention." It is:

> **Language-subspace ablation improves multilingual math accuracy by making the model answer
> in a different language. MGSM cannot see this, because it scores a number.**

That claim is supported by six models on disk, corroborated independently by the causal-frame
arm and the oracle-patch ceiling, and it is a *stronger* paper than the one currently drafted
because it does not depend on a result that keeps failing to replicate.

---

## 1 · Evidence base — what was verified today

### 1.1 The data that already exists

Per-item artifacts on `origin/e7-mgsm-results-2026-07-23`, path
`results/shards/<model>/{all,s1,s2,s3}/E6_phase2_items_<model>.csv`:

| model | langs | arms | n/cell | truncation (low-res) | clean fidelity (low-res) |
| --- | --- | --- | --- | --- | --- |
| gemma-2-2b-it | 11 | 11 | 125 | 0.013 | **0.112** ⚠ |
| Qwen2.5-3B-Instruct | 11 | 11 | 125 | 0.237 | 0.995 |
| Qwen2.5-7B-Instruct | 11 | 8 (s1+s2+s3) | 125 | 0.181 | 0.989 |
| Llama-3.1-8B-Instruct | 11 | 11 | 125 | 0.155 | 1.000 |
| Mistral-7B-Instruct-v0.3 | 11 | 11 | 125 | 0.141 | 0.995 |
| Phi-3.5-mini-instruct | 11 | 11 | 125 | 0.232 | 0.997 |

Columns present per item: `model, task, lang, id, pred, gold, correct, output_script,
output_lang, reasoning_lang, n_new_tokens, truncated, max_new_tokens, output, cond`.

Verified additionally:

- **Problem indices are identical across all 11 languages** (125 problems, indices 1–248).
  MGSM is parallel, so problem-cluster bootstrap is derivable — no need to re-run anything to
  get the correct CIs the Fable audit asked for.
- **`reasoning_lang` is 100% null** — expected, these are non-thinking models. Reasoning
  fidelity is simply unavailable without the reasoning tier.
- **Dev searchlogs log `acc`, `fidelity` AND `dose` per λ candidate**
  (`E6_phase2_searchlog_*.csv`, `E5_phase3_diffpca_searchlog_*.csv`). Fidelity-aware λ
  re-selection is therefore also an offline job; only *test-side confirmation* needs GPU.

### 1.2 The joint-metric re-read (the headline)

Pools: high-resource = de/en/es/fr/ja/ru/zh, low-resource = bn/sw/th (te excluded — it is
floored or fully undetectable). `fid` = `output_lang == lang`. `joint` = correct **and** in-language.
Point estimates below; the CI'd verdict is §1.2a.

| model | arm | acc LO | fid LO | joint LO | Δjoint LO vs clean |
| --- | --- | --- | --- | --- | --- |
| Qwen2.5-3B | clean | 0.349 | 0.995 | 0.347 | — |
| | alg1_tuned | 0.325 | 0.984 | 0.323 | −0.024 |
| | diffpca_tuned | 0.312 | 0.995 | 0.312 | −0.035 |
| | leace_tuned | 0.328 | **0.283** | 0.080 | **−0.267** |
| | wiener_tuned | **0.397** | **0.317** | 0.133 | **−0.213** |
| Qwen2.5-7B | clean | 0.536 | 0.989 | 0.525 | — |
| | alg1_tuned | 0.451 | 0.917 | 0.421 | −0.104 |
| | diffpca_tuned | 0.531 | 0.976 | 0.523 | −0.003 |
| | leace_tuned | 0.531 | **0.587** | 0.352 | **−0.173** |
| | wiener_tuned | 0.523 | **0.579** | 0.312 | **−0.213** |
| Llama-3.1-8B | clean | 0.547 | 1.000 | 0.547 | — |
| | alg1_tuned | **0.597** | **0.504** | 0.296 | **−0.251** |
| | diffpca_tuned | **0.603** | 0.699 | 0.416 | −0.131 |
| | leace_tuned | 0.539 | 0.997 | 0.539 | −0.008 |
| | wiener_tuned | 0.512 | 1.000 | 0.512 | −0.035 |
| gemma-2-2b ⚠ | clean | 0.320 | **0.112** | 0.024 | — |
| | alg1_tuned | 0.200 | 0.984 | 0.197 | +0.173 |
| | diffpca_raw_tuned | 0.221 | 0.997 | 0.221 | **+0.197** |
| | leace_tuned | 0.331 | 0.061 | 0.011 | −0.013 |
| | wiener_tuned | **0.357** | **0.016** | 0.005 | −0.019 |
| Mistral-7B | clean | 0.141 | 0.995 | 0.141 | — |
| | wiener_tuned | 0.155 | 0.995 | 0.155 | +0.013 |
| | leace_tuned | 0.147 | 0.997 | 0.147 | +0.005 |
| Phi-3.5-mini | clean | 0.168 | 0.997 | 0.168 | — |
| | diffpca_wiener_tuned | 0.008 | 0.877 | 0.008 | −0.160 |

Three readings, in descending order of confidence:

- **R1 — the family does not beat the baseline on the honest metric.** Best Δjoint vs clean
  per model: Qwen2.5-3B **−0.008** (nothing positive), Qwen2.5-7B **−0.003** (nothing positive),
  Llama **+0.013**, Mistral **+0.013**, Phi **+0.008**, gemma **+0.197** (artifact, see R3).
  On the high-resource pool the picture is the same: nothing beats clean anywhere except
  Llama by +0.004 and gemma by +0.112. Four of six models cannot clear +0.013.
- **R2 — accuracy gains and fidelity losses are the same event.** The three largest low-resource
  *accuracy* gains in the whole matrix — Llama alg1 +0.050, Llama diffpca +0.056, Qwen2.5-3B
  wiener +0.048 — carry fidelity 0.504, 0.699, 0.317 against clean baselines of 1.000, 1.000,
  0.995. The Qwen2.5-3B `wiener_tuned` output-language crosstab is explicit: bn→en 90/125,
  sw→en 89/125, ru→en 123/125, and te→undetectable 125/125. At the accuracy-tuned λ, Wiener
  is functionally an *answer-in-English* switch.
- **R3 — the operators and the projections fail in opposite directions, and the direction is
  set by the baseline.** Where the baseline answers in-language (Qwen, Llama, Mistral, Phi),
  the intervention trades language identity for accuracy. Where the baseline *already* answers
  in English (gemma: low-res fidelity 0.112), alg1/DiffPCA push it back *into* the target
  language and pay accuracy for it (0.320 → 0.200, fidelity 0.112 → 0.984). Same knob, mirrored
  trade. This is the paper's conceptual contribution and it is only visible with both metrics.

### 1.2a A1 verdict — run 2026-08-18, with CIs

`scripts/e8_joint_metric.py` (problem-cluster bootstrap, B=2000, Holm within each arm family,
truncation gate at ε=0.05). Artifacts: `results/E8/joint_{perlang,pooled}_<model>.csv`,
`results/E8/joint_summary.csv`.

**Across 114 arm × pool cells on six models, exactly four show a significant joint-metric gain
over the untouched model — all four on gemma-2-2b, all four being arms that push an
English-defaulting baseline back into the target language.** On the other five models the count
is **zero**, on both resource pools, and significant *losses* outnumber wins 56 to 4.

The accuracy-only view against the same cells is the paper's central contrast: the best
accuracy arm per model × pool carries fidelity 0.016 (gemma Wiener), 0.317 (Qwen2.5-3B Wiener),
0.411 (Qwen2.5-7B DiffPCA⊕Wiener), 0.699 (Llama DiffPCA) — with joint deltas of −0.019, −0.213,
−0.251, −0.131 respectively. Every headline accuracy gain in the matrix is a joint-metric loss.

Two secondary findings worth reporting:

- **The accuracy gains were already fragile.** On the bn/sw/th pool only Llama DiffPCA
  (+0.056 [+0.008, +0.104]) is significant; Qwen2.5-3B Wiener is +0.048 [−0.000, +0.099] and
  Qwen2.5-7B DiffPCA⊕Wiener is +0.024 [−0.024, +0.072]. The draft's "+0.054" figures were pooled
  over bn/sw/te/th; on the te-free pool with clustered CIs they do not clear zero.
- **Truncation is doing real work on gemma.** All four gemma low-pool positives are
  truncation-confounded (gate ≥ 0.05) and are reported as flagged, not as wins.

### 1.2b B1 verdict — the "you tuned for accuracy" objection, answered on dev

`scripts/e8_lambda_reselect.py` re-runs the λ argmax over the *same* dev candidate sets
(8–15 λ cells per model × language × arm, each with logged accuracy **and** fidelity) under
three fidelity-aware rules: `floor90` (max accuracy subject to fidelity ≥ 0.90), `joint`
(max accuracy × fidelity), and `fid` (max fidelity). Artifacts:
`results/E8/lambda_reselect_{<model>,summary}.csv`. Zhao's own objective is not computed —
it needs the (0,0) clean cell and the logs contain no zero-dose candidate.

**The objection lands for the projection arms and fails for the operator arms — which is the
cell the paper's claim is about.** Accuracy given up to reach fidelity ≥ 0.90, bn/sw/th pool:

| arm family | models | accuracy price of keeping the language | languages where both are reachable |
| --- | --- | --- | --- |
| alg1 / DiffPCA projections | all six | **0.000–0.039** | 33–100% |
| LEACE / Wiener operators | Llama, Mistral, Phi | **0.000** (already at fidelity ≈1.0) | 100% |
| LEACE / Wiener operators | **Qwen2.5-7B, Qwen2.5-3B, gemma** | **0.033–0.200** | **0–33%** |

The three cells that produced the draft's headline operator gains are exactly the three where
the trade is forced. Qwen2.5-7B Wiener reaches dev low-resource accuracy 0.356 at fidelity
0.556; constrain fidelity ≥ 0.90 and accuracy falls to **0.156** — below the alg1 projection
(0.256) and below clean. LEACE on the same model pays 0.178. gemma Wiener sits at fidelity
**0.006** at its accuracy optimum and cannot exceed 0.339 anywhere in the grid. In *no*
low-resource language, on any of these three models, does a candidate exist that holds
fidelity ≥ 0.90 while staying within 0.02 of the unconstrained accuracy optimum.

This is not scarcity of faithful candidates — only 3.7% of low-pool cells (6.6% high) have no
candidate clearing the floor at all. Faithful settings exist; they just carry no accuracy gain.

**Therefore the refined claim, which is stronger than the one in §2.1 as first written:**

> Where a whitened operator produces a low-resource accuracy gain, that gain exists only at
> settings that abandon the target language, and no setting in the swept range recovers both.
> Where the operator holds the target language, it produces no accuracy gain. The two are not
> simultaneously reachable — this is a property of the frontier, not of the selection rule.

Two honest counterweights to state in the paper: on the **high-resource** pool the fidelity-aware
selection is essentially free everywhere (Llama alg1 goes from fidelity 0.921 to 1.000 for 0.002
accuracy), and on **Llama and Mistral** the operators sit at fidelity ≈1.0 with zero price — they
are the fidelity-safe, accuracy-neutral arms on those models. The trade is specific, not universal,
and saying so is what makes the specific claim credible.

Dev/test agreement supports using dev for this: Qwen2.5-3B Wiener low-resource fidelity is 0.293
on dev and 0.317 on test.

### 1.2c A2 verdict — the verdict is instrument-independent, and their metric is *stricter*

`scripts/e8_glotlid_rescore.py` re-scores all ~87k stored responses with Zhao et al.'s own
instrument — fasttext **GlotLID** top-1 against their hardcoded label map, newline-flattened,
no undetectable bucket. Artifacts: `results/E8/glotlid_{items,perlang}_<model>.csv`,
`glotlid_compare.csv`, `glotlid_agreement.csv`.

| model | in-language agreement | mean fidelity, `detlang` | mean fidelity, **GlotLID** |
| --- | --- | --- | --- |
| Llama-3.1-8B | 0.990 | 0.856 | 0.847 |
| Qwen2.5-7B | 0.988 | 0.707 | 0.699 |
| Mistral-7B | 0.986 | 0.886 | 0.875 |
| Qwen2.5-3B | 0.979 | 0.665 | 0.651 |
| Phi-3.5-mini | 0.938 | 0.799 | 0.742 |
| gemma-2-2b | 0.793 | 0.678 | **0.482** |

**All 24 headline Δjoint contrasts agree in sign, and all but gemma's agree to within 0.003.**
The joint-metric verdict does not depend on the language detector.

Two consequences worth stating explicitly in the paper:

- **Our instrument is the *more generous* one.** GlotLID returns lower fidelity on every model.
  Where the two disagree it is 97% because GlotLID assigns a label *outside* the 11 evaluation
  languages, which under their own no-undetectable-bucket rule scores as a failure. So the
  fidelity drops we report are **conservative**, and the "your language detector is just worse
  than ours" objection is not merely answered — it runs the wrong way.
- **Therefore the 91.20% vs ~27% gap is NOT an instrument artifact.** It has to come from the
  remaining differences: λ selected per-language on test, the layer-index permutation in the
  released code, zero-shot vs our 8-shot prompt, and their 16384-token vs our 512-token cap.
  That sharpens C5 from "several things differ" to a short list with the instrument eliminated.

The gemma disagreement is not a contradiction: where both instruments name one of the 11
languages they agree exactly (clean low-resource crosstab is diagonal); the gap is GlotLID's
"other" bucket, 27.1% on gemma. And the load-bearing gemma finding **strengthens** under their
instrument — clean low-resource fidelity 0.112 (`detlang`) → **0.101** (GlotLID).

*Caveat to report:* the out-of-set rate is 9.8–27.1% across models. MGSM responses are
math-heavy and code-mixed with LaTeX and digits, which is hard for any sentence-level language
ID. This affects both instruments and is a limitation of the fidelity metric as such, not of
one detector.

### 1.3 Threats checked and closed

- **"Undetectable output is inflating the fidelity drop."** Closed. `output_lang` is `'?'`/NaN in
  **0.0–2.1%** of rows for every model × arm pair tested. The repo convention (exclude `'?'` from
  the denominator) and the strict convention (count as miss) agree to ≤0.004. Both computed.
- **"gemma's 0.112 clean fidelity is a `detlang` artifact."** Closed by reading generations.
  gemma clean on Bengali prompts: *"Here's how to solve the problem: * Calculate the number of
  white threads..."* — plainly English, `und=0.000`. Crosstab: bn→en 122/125, sw→en 117/125,
  th→th 31/125. It is a real property of gemma-2-2b, not a measurement failure.
- **Venue identity.** Confirmed by reading the CFP, not inferred from the acronym (§3).

### 1.4 Still open — do not write these down as facts

- ~~No CIs on any joint-metric number.~~ **RESOLVED 2026-08-18** — see §1.2a.
- ~~The λ-selection objection is unanswered.~~ **ANSWERED on dev 2026-08-18, §1.2b**
  (test-side confirmation B2 still pending). Original note: Every `*_tuned` arm had λ chosen on
  dev for
  *accuracy*. A reviewer will say: of course fidelity fell; tune for fidelity and the critique
  evaporates. This is the single strongest objection to the paper and tasks B1/B2 exist for it.
- **Truncation differentials are unaudited.** Phi-3.5 truncates 23–44% depending on arm;
  Qwen2.5-3B 15–32%. Any delta between arms with different truncation rates is confounded.
- ~~Whether `detlang` and Zhao's GlotLID agree.~~ **RESOLVED 2026-08-18, §1.2c** — they agree
  on all 24 headline contrasts; GlotLID is the stricter instrument.
- **The Qwen2.5-7B arm set is 8, not 11** — `diffpca_raw_*` variants are missing there.
- **Nothing about the reasoning tier.** No data, and none planned (§4, cut list).

---

## 2 · The proposal

### 2.1 Thesis

Interventions that ablate a low-rank "language subspace" from the residual stream raise
multilingual math accuracy substantially by causing the model to answer in a different,
higher-resource language. MGSM's answer-matching is language-agnostic, so it scores this as
reasoning improvement. Once accuracy and language identity are scored jointly, the reported
gains do not survive on any of six models — and an oracle upper bound shows no member of this
edit family can do much better.

### 2.2 Contributions

| # | Contribution | Evidence | Status |
| --- | --- | --- | --- |
| **C1** | **Joint-metric re-read.** 6 models × 11 langs × up to 11 arms, cluster-bootstrap CIs. Gains are language substitution. | `results/E8/joint_summary.csv` | **DONE 2026-08-18 (§1.2a)** |
| **C2** | **The mirrored trade.** The intervention exchanges accuracy against language identity in whichever direction the baseline leaves room for; gemma is the mirror case. | same | **In hand** |
| **C3** | **Prompt-level deflation.** A one-line "answer in English" instruction is the cheap baseline the accuracy gains must beat. | not yet run | **needs GPU (small)** |
| **C4** | **Selection-independent bound.** Oracle English-twin patching caps the family near zero; DiD shows 80–95% of the failure-relevant direction lies outside the rank-10 frame; the clamp factorial shows the in-subspace variation is load-bearing. | `results/estimators/{ceiling,clampfact,did}_Qwen2.5-7B*` | **In hand (n=1 model)** |
| **C5** | **Reproducibility note on the reference implementation.** λ selected per-language on test; a double-increment applies layer *2a+1*'s projector at layer *a* (~0.07–0.11 overlap); hooks fire during decode contra App F; different fidelity instrument. | [`validate_zhao_hook.py`](../../validate_zhao_hook.py) + [`scripts/e7_lambda_grid.py`](../../scripts/e7_lambda_grid.py) | **Audit done; quantification needs GPU (small)** |

C1+C2 are the paper. C4 is the backbone that makes it more than a metrics complaint — and
crucially it is **λ-selection-independent**, so it survives the objection in §1.4 intact.
C3 and C5 are each worth a subsection and both are cheap.

### 2.3 What we do not claim

- Not "the language subspace does not exist." H1 geometry is solid; the object is real.
- Not "Zhao et al. are wrong." Their reported numbers follow from their code and their
  selection rule. We claim the *interpretation* — better in-language reasoning — is not
  supported once language identity is scored, and we document why the numbers differ.
- Not "operators are useless." On Llama and Mistral they are the *fidelity-safe* arms
  (fidelity 0.997–1.000) — accuracy-neutral but honest. That is a finding, not a win.
- No scale claims, no reasoning-tier claims, no cross-tier trend claims.

### 2.4 Where DiffPCA sits

Demoted from method to falsified hypothesis, and load-bearing in that role: it dominates
ρ-capture at every layer by construction yet never wins behaviorally (11/11 negative on the
local 3B fixed-λ run); its one structural advantage — exceeding the *r*=L−1 cap — buys nothing
(H3 plateau at r≤5); its directions are estimated essentially noise-free (stability ≈0.999), so
the ceiling is the *objective*, not the estimator. That last point is what licenses moving from
"improve the method" to "bound the family," and it is why C4 belongs in the same paper.
One possible small positive remains: DiffPCA is the *less* collapse-prone span on 4 of 6 models
(Llama 0.699 vs 0.504; gemma 0.997 vs 0.984; Qwen2.5-7B 0.976 vs 0.917) — task A1 decides
whether that holds with CIs.

### 2.5 Handling C5 collegially

The implementation findings are real and belong in the paper, but they name another group's
released code. Ground rules: pin the audited commit SHA; describe it as "the released
implementation differs from the method described in the paper" rather than as an error
narrative; email the authors with `validate_zhao_hook.py` before the submission date, not
after; give them credit for releasing code at all, which is what made the audit possible.
Put it in a clearly-labelled reproducibility subsection, not the abstract.

---

## 3 · Venue analysis

### 3.1 What Multi-LLL actually is

Read from the CFP, not the acronym:

- Full name: **"The Workshop on Multi-modality and Multi-lingual Language Learning."**
  Tagline: *"Harnessing technology to advance inclusive, multi-modal, and multilingual language
  learning for a connected world."*
- Tracks: Emerging Technology · Evaluation · Learning Tools (tutoring, feedback, grammar
  correction) · Case Studies (English, Chinese, low-resource languages).
- The topic list does **not** mention interpretability, representation analysis, model
  internals, reasoning, or benchmark validity.
- 8 pages main body, unlimited references and appendices. ACL style template. **Archival —
  ACL Anthology.** Double-blind, ≥3 reviewers. ARR papers and 2026 *ACL rejections welcome
  as resubmissions.
- Deadline **15 Sep 2026 AoE**, which is **16 Sep 17:30 IST** — matching what OpenReview shows
  you. So the two dates you saw are the same instant, not a discrepancy. **29 days from today.**

### 3.2 The problem, stated plainly

This is an education workshop. The paper is mechanistic analysis of model internals plus a
benchmark-validity critique for multilingual math reasoning. There is no pedagogy, no learner,
no tutoring system. Submitted as-is it risks a desk-level "out of scope."

### 3.3 The framing that makes it fit

Lead with **evaluation validity**, land the mechanism as diagnosis, and make the
language-learning stake explicit — which is honest here, not a stretch:

> A multilingual system that answers a Bengali question correctly *in English* has failed the
> user, and the benchmark scored it as a success. For any learning-facing deployment —
> tutoring, feedback, explanation — response language *is* the product. We show a family of
> published multilingual interventions raises benchmark scores precisely by making this
> substitution, that the standard benchmark cannot detect it, and we give the joint metric
> that can.

That is contribution C1 pointed at their Evaluation track, with the low-resource languages
(bn/sw/th) as the Case Studies hook. It requires no dishonesty: the fidelity metric literally
measures "did it answer in the learner's language."

### 3.4 Alternatives

| venue | status |
| --- | --- |
| **MRL 2026** (Multilingual Representation Learning, EMNLP, Budapest) — the natural home; scope explicitly includes "probing and analysis of multilingual representations" | **CLOSED — deadline was 10 Aug 2026** |
| Other AACL-IJCNLP 2026 workshops (MMLow, WAT, GeBNLP, MultiPsyche, DASH, RARA, …) | No better fit; MMLow is multimodal-first |
| **ARR** (rolling) | Open, no fixed date; submit and commit to a later venue. Slower, but the paper is main-conference-shaped if C1+C4 both land |

### 3.5 Recommendation

**Target Multi-LLL with the §3.3 framing, and treat ARR as the parallel track.** Reasons: the
deadline is achievable given C1 is free; it is archival ACL Anthology; 8 pages + unlimited
appendix comfortably fits this material; and rejection costs nothing because they accept
resubmissions elsewhere and ARR remains open. The one action worth taking first is a
**short scope email to the organizers** (address on the OpenReview page) describing the paper
in three sentences and asking whether it fits the Evaluation track. That costs a day and
removes the only real risk.

---

## 4 · Experiment slate

Grouped by cost. Tier 0 needs no GPU at all and produces the paper's core.

### Tier 0 — free, CPU only

**A1 · The fidelity-locked results table.** *Question:* what happens to every claim when the
metric is joint? *Method:* one script over the six item CSVs producing, per model × arm × language:
accuracy, response fidelity (both `'?'` conventions), joint, truncation rate, and
**problem-cluster bootstrap CIs** (resample the 125 parallel problem indices, not rows — the
indices align, verified §1.1). Also: paired deltas vs clean and vs alg1, Holm across the arm
family, and the bn/sw/th re-pool that the old checklist called impossible.
*Output:* `results/E8/joint_<model>.csv` + the paper's Table 1 and Figure 1.
*Decides:* whether C1/C2 are real with CIs. **This is the whole results section. Do it first.**

**A2 · Re-score fidelity with GlotLID. — DONE 2026-08-18, see §1.2c.** *Question:* is our
27%-vs-91% gap an instrument
artifact? *Method:* run fasttext GlotLID over the stored `output` column (already in the CSVs)
with Zhao's hardcoded label map; report both instruments side by side. CPU, minutes.
*Decides:* whether C5's fidelity comparison is quantitative or hand-wavy. Cheap insurance.

**A3 · Truncation gate.** Per the Fable audit rule: require paired arms' truncation-rate delta
< ε per language before trusting a delta; flag every cell that fails. Phi-3.5 will mostly fail;
say so rather than dropping it silently.

**B1 · Offline fidelity-aware λ re-selection. — DONE 2026-08-18, see §1.2b.** *Question:* would
a fidelity-aware selection
rule have picked a different λ? *Method:* the dev searchlogs carry `acc`, `fidelity`, `dose` per
candidate. Re-argmax under (i) Zhao's own objective `2Δacc + Δfid`, (ii) a fidelity floor
`fid ≥ 0.9` then max acc, (iii) max joint proxy `acc × fid`. Report how far λ moves and the
**dev-side accuracy–fidelity frontier** per arm.
*Decides:* pre-empts the §1.4 objection *before* spending any GPU, and tells you exactly which
(arm, lang) cells need test-side confirmation.

### Tier 1 — small GPU, do these

**B2 · Test-side confirmation at fidelity-locked λ.** Now a *sharp prediction* from B1:
evaluate the `floor90`-selected λ on the frozen test half for LEACE/Wiener on Qwen2.5-7B,
Qwen2.5-3B and gemma — B1 predicts low-resource accuracy lands **at or below clean**, and below
the alg1 projection on Qwen2.5-7B. Falsifiable, and it is the experiment a reviewer will
demand. *Sizing:* 3 models × 11 langs × 4 arms × 125 items ≈
**16.5k generations**. *Decides:* whether the operator win survives honest selection — the
answer either way is publishable, and this is the experiment a reviewer will demand.

**C3 · Prompt-level deflation.** Two extra conditions, no intervention: (i) clean prompt +
"answer in English", (ii) English-translated prompt (the oracle). Compare accuracy against the
intervention arms' accuracy gains. *Sizing:* 2 × 11 langs × 125 × 3 models ≈ **8.3k generations**.
*Decides:* whether the accuracy story is deflated by a one-line prompt. If a prompt matches the
intervention, the paper's argument closes completely. High value per GPU-hour — arguably the
single best experiment in the slate.

**D1 · Zhao λ-grid replication.** [`scripts/e7_lambda_grid.py`](../../scripts/e7_lambda_grid.py)
is already written and never run (no shards under `results/E7/*/lambda_grid/`). Runs their 4×4
grid with their selection rule so the comparison is apples-to-apples. *Sizing:* as written,
3 langs × 2 arms × 15 cells × 50 items ≈ **4.5k generations**; expand to 6 langs × 100 items
≈ 18k if the cluster allows.

**D2 · Layer-permutation A/B.** Run the released code's *actual* schedule (layer *a* gets layer
*2a+1*'s projector, bands {5–9, 19–23} ablate / {10–13, 24–27} re-inject) against the
matched-layer schedule at identical λ. Turns C5 from "we read their code" into a measured
number. *Sizing:* 2 schedules × 11 langs × 125 × 1–2 models ≈ **3–6k generations**.
*Needs:* a small new script (~1 hour), modelled on `e7_fixed_headtohead.py`.

### Tier 2 — only if the cluster is generous

**E1 · Ceiling + DiD on a second model.** Currently n=1 (Qwen2.5-7B). Note the cost honestly:
the existing `ceiling_Qwen2.5-7B-Instruct.csv` is ~65k rows, i.e. ~65k generations, and it runs
on the **HF engine** (per-item patch targets) not vLLM, so it is slow. Budget 15–25 GPU-hours.
Cut this before cutting anything in Tier 1.

### Cut, with reasons

- **The reasoning tier** (Qwen3-1.7B/4B/8B, GLM-Z1, R1-7B/14B). Too expensive for 8 pages, and
  greedy-vs-sampled is a decode-regime confound that weakens any tier-bridge claim anyway.
  State it as a limitation.
- **`results-recommended/` sampling variants.** Same reasoning; the greedy tier is internally
  consistent.
- **Anything needing a fresh 22 GB activation-cache pull.** Use the local Qwen2.5-3B cache and
  whatever is already staged; if S3 access is gone, D1/D2 can run on the 3B alone.
- **New estimator arms.** The stability≈0.999 result already closed that door.

### Prajna launch stack (written 2026-08-18)

`scripts/prajna/e8_prajna.sbatch` (phases `extract|c3|d1|b2|d2`) + `scripts/prajna/submit_e8.sh`
(per-model chain, `DRYRUN=1` to inspect). Follows the E7 stack's conventions: `--export=NONE`,
paths from `SLURM_SUBMIT_DIR`, HF forced offline for compute with the prefetch gate first, results
synced to HF at the end (Prajna's stand-in for the S3 results bucket).

Two things worth knowing:

- **The model is a POSITIONAL argument, not an env var.** `--export=NONE` drops
  `LRD_MODEL=... sbatch ...`, so every job would silently run `prajna_env.sh`'s default model.
  This bit the multi-model submitter in dry-run and is now passed as `$2` and set before
  `prajna_env.sh` is sourced. Verified: the gemma job resolves the gemma cache path.
- **C3 needs no cache, no subspace, no hooks**, so it is submitted with no dependency and can run
  while extraction is still queued. It is the cheapest experiment and unlocks §6 on its own.

Dependency shape per model: `c3` standalone; `extract` → {`d1`, `d2`, `b2`}. Walltimes
extract 4 h / c3 8 h / d1 12 h / b2 12 h / d2 6 h. Default models are the three where the trade is
forced (Qwen2.5-7B, Qwen2.5-3B, gemma-2-2b); Qwen2.5-3B doubles as the re-extraction sanity check,
since its banked H100 cache is also local and the rebuilt basis can be compared against it.

**Entry-point status:** `extract` and `d1` reuse existing scripts; `c3` is
`scripts/e8_prompt_control.py` (written, item construction smoke-tested offline). `b2` and `d2`
are declared phases that **fail fast with a pointer** — `scripts/e8_locked_eval.py` and
`scripts/e8_layer_permutation.py` are not written yet.

### Prerequisite risk

Every Tier-1 item needs either the banked `n=7500` caches
(`s3://echome-tts-project/LRD/h100-2026-07-11/activations/`) or the pre-built bases. Locally you
have `data/activations/acts_Qwen2.5-3B-Instruct_n7500_stratified-s0.pt` (22.66 GB) and
`results/E7/Qwen2.5-3B-Instruct/E7_fixedhth_subs_*_r10_n7500.pt` (~6 MB). **S3 verified live
2026-08-18** after `aws sso login` — all 13 caches intact
(gemma 19.8 GB, 3B 24.3 GB, 7B 33.1 GB). Prajna cannot reach S3, so caches are re-extracted there
instead of transferred — if they don't, the Tier-1 slate collapses to Qwen2.5-3B
only, which is survivable but changes C3/D1/D2 from multi-model to single-model.

---

## 5 · Paper architecture (8 pages)

**Drafted 2026-08-18** in `paper/workshop/` (venue-neutral LaTeX, compiles clean, no undefined
refs): abstract, §1 Introduction, §2 Background, §3 Setup, §4 Results, §5 Selection/frontier,
§7 The bound, §9 Limitations + ethics. Both figures (`fig_joint`, `fig_frontier`) and Table 1
(`tab_perlang`) are generated from `results/E8/` by committed scripts — no hand-entered numbers.
Only §6 (prompt control, needs C3) and §8 (reproducibility note, needs D1/D2) are outstanding,
both GPU-gated. ~5.7k words ≈ 6.5–7 two-column pages; see `paper/workshop/README.md`.

| § | pages | content | fed by |
| --- | --- | --- | --- |
| 1 Introduction | 1.0 | The Bengali-question-answered-in-English framing; the benchmark cannot see it; three contributions | — |
| 2 Background | 0.75 | Language subspaces, Alg1/DiffPCA, LEACE/Wiener, MGSM scoring, what fidelity means | — |
| 3 Setup | 0.75 | 6 models, 11 langs, 125 parallel test problems, benchmark-disjoint estimation, dev/test discipline, both fidelity instruments | A2, A3 |
| 4 The joint metric | 2.0 | **Table 1** (per-lang acc/fid/joint, 2 representative models) + **Fig 1** (Δjoint vs clean, all 6 models × arms) + the mirrored trade | **A1** |
| 5 Is it just selection? | 1.0 | Dev frontier + fidelity-locked λ on test; **Fig 2** accuracy–fidelity frontier | **B1, B2** |
| 6 Is it just a prompt? | 0.5 | Prompt-level control vs intervention gains | **C3** |
| 7 How far could any such edit go? | 1.0 | Oracle ceiling, DiD orthogonality, clamp factorial; **Fig 3** | C4 (in hand) |
| 8 Reproducibility note | 0.75 | λ-on-test, layer permutation A/B, instrument difference | **D1, D2** |
| 9 Limitations + conclusion | 0.25 | No reasoning tier, greedy only, MGSM only, te excluded, one benchmark | — |

Appendix (unlimited): full 6-model × 11-arm × 11-language tables, both fidelity instruments,
truncation audit, per-language CIs, the gemma baseline crosstab, `validate_zhao_hook.py` output.

**Figure budget: 3 figures, 1 table.** Every one is generated from a CSV by a committed script
— reuse the [`paper/figures/make_figs.py`](../../paper/figures/make_figs.py) pattern.

---

## 6 · Plan of action

### Week 1 (Aug 18–24) — decide the paper, free of GPU

- **Day 1.** Send the scope email to the Multi-LLL organizers. Verify S3 credentials. Merge
  `origin/e7-mgsm-results-2026-07-23` into a working branch (it has 27 commits you don't have
  locally, including all six models' item CSVs and the whole estimator panel).
- ~~Days 2–3. Build A1.~~ **DONE 2026-08-18** — `scripts/e8_joint_metric.py`, verdict in §1.2a.
  Gate 1 passes on the strong branch.
- **Day 4.** **A2** + **A3**. Now every number has an instrument and a truncation flag.
- **Day 5.** **B1** offline λ re-selection. You now know whether §1.4's objection bites.
- **Day 6.** **Gate 1** (below). Write the introduction and §4 against real numbers.

### Week 2 (Aug 25–31) — GPU, in priority order

- Launch **C3** (prompt deflation) first — cheapest, highest leverage.
- Then **B2** (fidelity-locked test confirmation), scoped by B1's output.
- Then **D1** (λ-grid, script exists) and **D2** (write the ~1h script, then run).
- In parallel, write §2, §3, §7 — §7 needs no new data.

### Week 3 (Sep 1–7) — assemble

- Generate all figures from CSVs via committed scripts.
- Write §5, §6, §8 against whatever landed. **Gate 2.**
- Full draft done by **Sep 7**. E1 only if Tier 1 finished early.
- Email Zhao et al. with the validation script.

### Week 4 (Sep 8–15) — tighten and submit

- Sep 8–10: trim to 8 pages; move overflow to appendix.
- Sep 11–12: internal read for the reviewer objections in §7 below.
- Sep 13: anonymization pass (repo/branch names, S3 URIs, `Co-Authored-By` trailers,
  session URLs in commit messages — several commits carry `claude.ai/code/session_*` links).
- Sep 14: reproducibility checklist
  ([`paper/ReproducibilityChecklist.tex`](../../paper/ReproducibilityChecklist.tex) already
  exists).
- **Sep 15 AoE / Sep 16 17:30 IST — submit.** Target Sep 14 to leave a day of slack.

### Decision gates

- **Gate 1 (Aug 24).** Does A1 show, with CIs, that no arm beats clean on joint accuracy?
  *Yes* → proceed as written. *No, some arm survives* → the paper becomes "the honest metric
  identifies which member of the family actually works," which is a **better** paper. Either
  branch is publishable; that is the point of doing A1 first.
- **Gate 2 (Sep 7).** Is the full draft assembled? If not, cut §5 or §6 (whichever's experiment
  is thinnest) and ship the rest. Do not cut §4 or §7.
- **Gate 3 (Sep 10).** If Multi-LLL replied "out of scope", switch to ARR — same paper, no
  deadline pressure, and target MRL 2027 or an *ACL main.

---

## 7 · Reviewer objections, anticipated

| objection | answer |
| --- | --- |
| "You tuned λ for accuracy, so of course fidelity fell." | §5 (B1+B2): fidelity-aware selection, including Zhao's own objective. Plus §7's bound is selection-independent. **This is the objection to over-prepare for.** |
| "Answering in English is fine — math is math." | The claim under test is language-*disentangled* reasoning; substitution is a different mechanism. Zhao et al. report fidelity themselves, so it matters by their own standard. And §6 shows a prompt gets the same thing for free. |
| "gemma-2-2b is a broken model; drop it." | It is the mirror case and it is the most informative model in the set. Report the clean-baseline crosstab up front and let it be a finding. |
| "Your language ID is unreliable." | A2: both instruments, plus `und` rates of 0.0–2.1%, plus printed generations in the appendix. |
| "Only MGSM, only greedy, no reasoning models." | Conceded in §9. The claim is scoped to this family on this benchmark — which is exactly the setting the original results were reported in. |
| "Telugu is excluded — cherry-picking." | te is 125/125 undetectable under Qwen2.5-3B Wiener and floored elsewhere. Report it in the appendix with the exclusion rationale rather than hiding it. |
| "Phi truncates half the time." | A3 flags every confounded cell; Phi contributes to the appendix, not to headline pools. |
| "This is just a metrics complaint." | §7. The oracle ceiling and DiD are mechanistic, λ-independent, and they bound the family. |

---

## 8 · Immediate next actions

1. **Draft the scope email to Multi-LLL organizers** (contact on the OpenReview page) — three
   sentences, ask about the Evaluation track. Blocks nothing but resolves the biggest risk.
2. **Verify S3 credentials** against `s3://echome-tts-project/LRD/h100-2026-07-11/activations/`.
3. **Merge the results branch** into a working branch — you are currently missing all six
   models' per-item data locally.
4. **Build A1** (the joint-metric table with cluster-bootstrap CIs). Start from
   [`scripts/e8_joint_metric_smoke.py`](../../scripts/e8_joint_metric_smoke.py), which produced
   every number in §1.2 and is committed as the starting point.
5. **Answer the two open questions in §9** so Tier 1 can be sized.

## 9 · What I need from you

- **Which cluster, and how many GPU-hours?** Prajna A100/SLURM, AWS, something else? Tier 1 as
  specced is ~35k generations ≈ 8–15 GPU-hours with vLLM. Tier 2 adds 15–25 more.
- **Venue: Multi-LLL with the §3.3 framing, or straight to ARR?** My recommendation is
  Multi-LLL plus the scope email, with ARR as the standing fallback.
- **Co-authors / advisor sign-off** — does anyone need to approve the reframe from
  "we built a better operator" to "the family's gains are language substitution"? That is a
  substantive change of claim and it is easier to socialize now than in week 4.
- **Are you comfortable with §2.5's handling of the reference-implementation findings?**
  Specifically: emailing the authors before submission.
