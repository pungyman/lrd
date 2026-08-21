# E5 — Beat the benchmark: a multi-benchmark intervention study

**One line.** Reproduce the structure of Zhao et al.'s headline result — multilingual reasoning
accuracy **before vs after** the language-reasoning disentanglement intervention, across the
paper's three benchmarks (**MGSM**, **M-MMLU**, **XWinograd**) and a local model ladder — but
drive the intervention with our **DiffPCA** subspace (E4) and three tuned levers (rank, a
per-layer \(\lambda\) schedule, angular-vs-raw), and **beat the paper's numbers**, especially on
**low-resource-language reasoning**.

Prereqs: [E4_diffpca_subspace.md](E4_diffpca_subspace.md) (the DiffPCA subspace this study
steers with), [shared_methods.md](shared_methods.md) (subspaces, metrics, statistical protocol),
and [theory.md → *Scope of the intervention*](../theory.md#scope-of-the-intervention-which-tokens-and-which-layers)
(the position/layer scoping the paper uses). Companion design docs:
[benchmarks.md](../modules/benchmarks.md) (data + scoring + eval harness + the modular
intervention machinery) and [hyperparameter_search.md](hyperparameter_search.md) (the three-lever
search protocol). Executed results will live in `E5_results.md` (created once runs execute).

North-star figure (Zhao et al. Fig. 1 clone): grouped bars of **model × benchmark** accuracy,
clean vs intervention, with per-bar \(\Delta\%\) annotations.

## 1. Question and hypotheses

E3/E4 asked *where* language lives in the residual stream and *which* subspace best isolates it.
E5 asks the payoff question the paper is built around: **does removing that subspace at inference
actually make the model reason better across languages — and does our DiffPCA subspace do it
better than the paper's Algorithm 1, particularly for low-resource languages?**

- **H1 (replication).** The paper's recipe — Algorithm 1 `M_s`, **prompt-only**, mid-ablate /
  high-reinject (§4, [theory.md](../theory.md#scope-of-the-intervention-which-tokens-and-which-layers))
  — improves accuracy over the clean baseline on all three benchmarks, reproducing the paper's
  before/after deltas within our local model ladder (D7).
- **H2 (DiffPCA ≥ Alg1, overall).** At matched rank and with a tuned \(\lambda\) schedule,
  DiffPCA yields **equal-or-higher** mean accuracy than Algorithm 1.
- **H3 (low-resource — the headline contribution).** DiffPCA's advantage over Alg1
  **concentrates in low-resource languages** (`sw te th bn` on MGSM; `sw te bn` on M-MMLU — see
  §3 coverage). This is the E4 H4 promise cashed out on real benchmarks: the instance-level,
  content-residualized subspace helps most exactly where the mean-difference construction (11
  means, dominated by high-resource languages) is weakest.
- **H4 (schedule beats a single \(\lambda\)).** A tuned **two-band per-layer** \(\lambda\)
  schedule (mid-ablate positive, high-reinject negative) beats a single fixed \(\lambda\) at one
  layer, for **both** subspaces — validating lever 2 and matching the paper's mid/high split.
- **H5 (rank).** Accuracy as a function of DiffPCA **rank** past \(L-1=10\): a continued climb
  means multilingual-reasoning benefit uses **more than \(L-1\) dimensions** (ties E4 Phase 4 /
  H5 directly to behavior); a plateau at \(\approx 10\) vindicates the structural cap and makes
  Alg1 the right cheap default.

**The load-bearing tension (carried from E4).** At 1.5B, E4 found DiffPCA captures *more*
translation variance yet disentangles *worse* than Alg1 (H3 refuted there) and E3 showed the
Alg1→DiffPCA gap is model-specific (+0.027 at 1.5B/3B vs **+0.100 at 7B**, the massive-activation
operating point). So E5's DiffPCA-beats-Alg1 hypotheses (H2/H3) are **live, not foreordained** —
the sharp prior is that DiffPCA's edge, if any, shows up at **7B and with rank \(>10\)**, not at
small clean models. A clean null (DiffPCA ties Alg1 everywhere) is still a publishable,
honest result; H1 (replication) and H4 (schedule) stand regardless.

## 2. Subspace-construction corpus and the three data roles

This is the methodological spine of E5; get it wrong and the result is unpublishable.

**The subspace is estimated on a parallel corpus and applied to the benchmarks — and this is
paper-faithful, not a shortcut.** Zhao et al. ship one **per-model, per-layer** artifact
(`vector.pt`, indexed by layer) that is applied across all three benchmarks, so it is built once
from a parallel corpus and reused at inference on MGSM / XWinograd / M-MMLU. We do the same: build
`M_s` **per layer** from the existing parallel-MATH activation cache (E3/E4's
`data/parallel_multilingual_math`, `n=512`), then apply it during benchmark evaluation.

> **Provenance caveat.** The paper's main text specifies only that \(M\) is the matrix of
> per-language mean final-token embeddings over \(n\) samples (Eq. 1); it does **not** name the
> construction corpus. We infer parallel MATH from their single-artifact design and released
> assets (the shipped `vector.pt` is a rank-6 / 7-language object built from ~7.5k samples; §4.3
> uses the 7,500-sample parallel MATH). Before finalizing the "we match the paper" claim, verify
> against their `main_multilingual_space.py` build — [notebooks/01_algorithm1_subspace.ipynb](../../notebooks/01_algorithm1_subspace.ipynb)
> already reproduces the `vector.pt` format.

**Why estimate-on-corpus / apply-on-benchmark is essentially forced:**

- **`M_s` needs parallel data.** XWinograd is **not parallel** across our languages (it covers
  only 6, with unequal per-language counts; §3), so an \(L\)-language `M_s` cannot be built from
  it at all.
- **DiffPCA needs *within-problem* parallelism.** `probe.residualize_problem` subtracts each
  problem's cross-language mean, so DiffPCA can only be fit on a per-problem-parallel corpus
  (MATH, or MGSM-parallel). This makes the design **mandatory** for our arm — it is not a choice
  we could avoid even if we wanted to.

**Why it is a strength.** An `M_s` fit on MATH that still lifts MGSM / M-MMLU / XWinograd
demonstrates the subspace encodes **language, not MATH-content** — a *task-general* direction.
That is a stronger claim than tuning the subspace on the eval, and it pre-empts the "you overfit
the benchmark" objection a reviewer will otherwise raise.

**The real confound to name and control: domain / register mismatch.** MATH prompts are
math-heavy, so a MATH-derived per-language mean could carry mathematical *register* signal, not
pure language identity. Two controls (detailed in
[hyperparameter_search.md §Controls](hyperparameter_search.md#controls-construction-corpus-robustness)):
(a) **alternative construction corpus** — rebuild `M_s` from a task-neutral parallel corpus
(**FLORES-200**) and/or **MGSM-parallel**, and show the benchmark gains survive; (b) **transfer
check** — confirm the MATH-fit `M_s` still drives the language probe toward chance on *benchmark*
activations, not just MATH.

**Three distinct data roles (keep strictly separate).**

| Role | Data | Used to | Never used for |
|---|---|---|---|
| **Construction corpus** | parallel MATH (primary); FLORES / MGSM-parallel (robustness) | build `M_s` per layer per model | reporting accuracy |
| **Tuning / dev split** | held-out slice of each benchmark | select levers (rank, \(\lambda\) schedule, angular-vs-raw) | the reported number |
| **Reported test split** | benchmark test set | the headline accuracy + deltas | any tuning or fitting |

The generalization test is exactly [shared_methods §7](shared_methods.md#7-statistical-protocol):
freeze `M_s` from the construction corpus, freeze the levers from the dev split, then intervene on
the untouched test split and measure improvement.

## 3. Benchmarks and language coverage (call the gaps out)

Full loader / scorer design is in [benchmarks.md](../modules/benchmarks.md); the accuracy-critical
facts for the *experiment* are the coverage gaps, because they decide which languages carry each
hypothesis.

| Benchmark | HF dataset | Task / scoring | Languages | ∩ our 11 (construction langs) | low-resource in ∩ |
|---|---|---|---|---|---|
| **MGSM** | `juletxara/mgsm` | grade-school math, **numeric CoT** (generative) | `bn de en es fr ja ru sw te th zh` (11) — **parallel, 250 test each** | **all 11** | `sw te th bn` (all 4) |
| **M-MMLU** | `CohereLabs/Global-MMLU` (primary) | knowledge QA, **4-way MC** (log-likelihood) | 42 langs incl. `bn de en es fr ja ru sw te zh` | **10** (missing **th**) | `sw te bn` (no th) |
| **XWinograd** | `Muennighoff/xwinograd` | commonsense coreference, **2-way cloze** (log-likelihood) | `en fr jp pt ru zh` (6) | **5**: `en fr ru zh ja` (`jp`→`ja`) | **none** |

**Consequences for the hypotheses:**

- **MGSM is the load-bearing benchmark for the low-resource thesis (H3).** It is the only one
  that is fully parallel over our 11 and covers every low-resource language (`sw te th bn`). It is
  also the benchmark the paper's own low-resource analysis (Fig. 3, Appendix G) runs on. Treat
  MGSM as primary; M-MMLU and XWinograd as breadth.
- **M-MMLU** extends the story to knowledge/reasoning MC and keeps 3 of 4 low-resource languages
  (`sw te bn`); **Thai is unavailable in Global-MMLU** — report M-MMLU on the 10-language
  intersection and flag the Thai gap. (OpenAI `openai/MMMLU` is an alternative with professional
  translations but *fewer* of our languages — 7, missing `en ru te th` — so Global-MMLU is the
  better coverage choice; keep OpenAI MMMLU as a labeled robustness alternative.)
- **XWinograd covers essentially no low-resource language** (only `en fr ru zh ja` of ours; `pt`
  is outside our set and has no construction mean). It cannot speak to H3; use it only for the
  overall-improvement claim (H1/H2) and for the north-star figure's breadth. State this
  prominently in any write-up so we never imply a low-resource XWinograd result.

**Eval-language policy.** For every benchmark, evaluate on the **intersection of (benchmark
languages) ∩ (our 11 construction languages)** — MGSM 11, M-MMLU 10, XWinograd 5 — so `M_s`
always has a meaningful per-language mean and all Alg1-vs-DiffPCA comparisons are paired on
identical items. Report the per-benchmark language set explicitly; never average across benchmarks
with different language sets without saying so.

## 4. Intervention: scope and schedule

Fix the *scope* across all subspaces and benchmarks or it confounds the comparison. E5 uses the
paper-faithful scope as the reported setting; the machinery makes each axis a swappable parameter
(design in [benchmarks.md → intervention machinery](../modules/benchmarks.md#5-modular-intervention-machinery)).

- **Positions / steps — prompt-only (reported).** Apply the residual edit during the **prefill
  pass only** (all prompt positions), not on decode steps. The edited prompt is written into the
  KV cache, so every generated token attends over a language-neutralized understanding of the
  problem, **but the generated tokens themselves are untouched** — output-language fidelity is
  preserved. **All-steps** (edit every decode step too; the opt-in
  `scope="all_steps"` in [intervene.py](../../src/intervene.py) — **not** the default, which is
  `prompt_only`) is a **labeled follow-up condition**, not the headline:
  it accumulates edits over the sequence and destabilizes output language (the Chinese-attractor
  collapse E4 Phase 3 logged), which is itself a finding. For the **log-likelihood** benchmarks
  (M-MMLU, XWinograd) there is no decode loop, so "prompt-only vs all-steps" becomes a **position
  mask** over the single `[context + candidate]` forward pass: prompt-only edits only the context
  positions; all edits the candidate positions too.
- **Layers — mid-ablate / high-reinject (reported).** A **per-layer** `M_s` with two bands:
  positive \(\lambda\) at middle layers (remove language) and **negative** \(\lambda\) at higher
  layers (add it back to keep output fluent). Band placement uses each model's E3 mid-network
  \(\rho\) trough; strengths are searched (lever 2). The edit is
  \(\hat h = h - \lambda\, M_s M_s^\top h\), so \(\lambda<0\) amplifies (re-injection). See
  [hyperparameter_search.md](hyperparameter_search.md).

Both axes are held identical across `{alg1, diffpca}` (and controls) within a run so only the
subspace and its tuned levers vary.

## 5. Phases

### P1 — Benchmark integration + clean baselines
Wire the three loaders, the three scorers, and the reusable eval harness
([benchmarks.md](../modules/benchmarks.md)); reproduce the **clean** (no-intervention) accuracy per
model per benchmark per language, on the eval-language policy of §3. Sanity-check against published
clean numbers where available. *No subspace yet.* This de-risks the whole study (scoring bugs are
the usual silent killer) and produces the left bars of the north-star figure.

### P2 — Paper-faithful replication (Algorithm 1)
Build per-layer Alg1 `M_s` from parallel MATH; apply prompt-only, mid-ablate/high-reinject with a
tuned two-band \(\lambda\) (lever 2 on the **dev** split). Report before/after deltas per
benchmark. **Success = we reproduce the paper's qualitative result** (consistent improvement, with
the low-resource lift on MGSM) on the overlapping models. This is the credibility anchor: if we
can't reproduce Alg1, no DiffPCA claim is trustworthy.

### P3 — DiffPCA head-to-head with tuned levers
The core contribution. On the same models/benchmarks/scope, swap in DiffPCA `M_s` (angular fit by
default; §lever 3) at matched rank 10, tune its \(\lambda\) schedule on the dev split, and run the
paired Alg1-vs-DiffPCA comparison on the test split. Report signed, paired, **per-language** deltas
with bootstrap CIs; call out low-resource languages (H3). Then vary rank past 10 (H5) at 1–2
representative models (7B is the priority operating point per E3).

### P4 — The north-star figure + contribution figures
- **Fig E5.1 — the Figure-1 clone:** grouped bars, model × benchmark, clean vs best-intervention,
  \(\Delta\%\) annotations.
- **Fig E5.2 — low-resource contribution:** per-language \(\Delta\) accuracy, Alg1 vs DiffPCA,
  MGSM (and M-MMLU), low-resource languages highlighted.
- **Fig E5.3 — rank curve (H5):** accuracy vs DiffPCA rank with the rank-10 Alg1 baseline as a
  horizontal line and the DiffPCA scree (E4 Phase 0) on a twin axis.
- **Fig E5.4 — \(\lambda\)-schedule frontier (H4):** accuracy vs ablation strength / re-injection,
  echoing the paper's Fig. 3, with fidelity overlaid.
- **Table E5.A — beat-the-paper:** our best (DiffPCA + tuned levers) vs the paper's reported
  numbers on the overlapping models (Qwen2.5-3B/7B, Qwen3-1.7B/4B/8B), per benchmark, with our
  clean baseline and Alg1 replication columns so the comparison is honest.

### P5 — Scale-out hooks
Everything is model-stamped (`..._<model>.csv/.png`) and driven by `Config(model_name=...)`, so
the full ~10-model paper set (incl. large / reasoning models) is a remote-GPU re-run, not a
rewrite (D7). Screen every new model for massive activations before trusting any variance-based
geometry (E3 addendum) and default DiffPCA to the angular fit there.

## 6. Success criteria

- **H1**: signed before/after deltas per benchmark reproduce the paper's direction and rough
  magnitude on overlapping models.
- **H2**: paired DiffPCA−Alg1 mean-accuracy delta ≥ 0 with CI, at matched rank and tuned schedule.
- **H3**: DiffPCA−Alg1 delta is **larger on low-resource than high-resource** languages (MGSM
  primary), paired, with CIs — the headline.
- **H4**: tuned two-band schedule beats the best single-layer single-\(\lambda\) for both
  subspaces, on the dev→test protocol.
- **H5**: a clear accuracy-vs-rank verdict (climb past 10 vs plateau), test-split, rank-10 Alg1
  baseline overlaid.
- **Beat the paper**: Table E5.A shows our best ≥ the paper's reported accuracy on ≥ one benchmark
  for a majority of overlapping models, with the low-resource sub-cell as the strongest claim.

## 7. Pitfalls and controls

- **Data-role leakage.** Never tune levers on the reported test split; never fit `M_s` on the
  benchmark. Enforce the §2 table.
- **Domain-register confound.** Run the alternative-corpus (FLORES / MGSM-parallel) and transfer
  controls before claiming the MATH-fit subspace is "language, not math."
- **Rank parity.** Report the rank-matched (r=10) Alg1-vs-DiffPCA comparison and the higher-rank
  DiffPCA conditions **separately** — never silently mix ranks (E4 §5).
- **Scope parity.** Hold prompt-only/all-steps and the layer bands identical across subspaces
  within a run.
- **Scoring fairness.** The scorer must be identical across conditions so unbiased noise cancels
  in paired comparisons ([scoring.py](../../src/scoring.py) docstring); watch numeric-answer
  extraction for non-Latin scripts (MGSM `bn te th`) and MC letter extraction across languages.
- **Massive activations.** Angular DiffPCA is mandatory on flagged models (7B); screen each model
  (E3 §methods addendum).
- **Fidelity vs accuracy trade-off.** Report **response/output-language fidelity** alongside
  accuracy (the paper's second axis; `scoring.script_dom` / `detlang`), since over-ablation buys
  accuracy by collapsing output language — a tuned high-reinject band is what keeps both.
- **XWinograd over-claiming.** No low-resource languages; never fold it into an H3 claim.

## 8. Done when

Clean baselines (P1), the Algorithm-1 replication (P2), and the DiffPCA head-to-head with tuned
rank / \(\lambda\)-schedule / angular fit (P3) all exist on the local model ladder with the §2
data-role discipline, per-language paired CIs, and the construction-corpus controls — yielding
(i) the north-star Figure-1 clone, (ii) a clear low-resource DiffPCA-vs-Alg1 verdict, and (iii)
the beat-the-paper comparison table, all model-stamped and ready to scale out to the full paper set
on a remote GPU.
