# Workshop paper — the constructive outline

**Written 2026-08-29**, from the story as the user told it. This is a *second* outline, not a
replacement for the one in [`proposal_and_plan.md`](proposal_and_plan.md) §5 — the two differ in
argumentative order, and §5 is the one the LaTeX in [`paper/workshop/`](../../paper/workshop/)
currently realizes. Read [§ The tension](#the-tension-with-the-existing-spine) before treating
either as settled.

## The arc

The existing spine opens on the joint metric and treats the intervention grid as evidence *for a
measurement claim*. This one runs the other way: it **earns the subspace first**, then spends it.
Each beat is a question the previous beat leaves open, and the paper only gets to intervene once
it has established that there is something there to intervene on.

1. **Two ways to build a language-specific subspace.** Zhao's Algorithm 1 (rank-10 PCA over the
   11 language-mean differences) and our DiffPCA (per-problem centering, so the subspace is
   content-invariant by construction). State them as a pair from the start; the whole paper is
   read family-wise, never arm-wise.
2. **Where language and reasoning are most entangled.** The ρ-vs-layer curve, and its trough.
3. **Do these subspaces actually represent language?** The linear probe, before and after
   ablation. This is the validation step the intervention rests on.
4. **How big is the subspace, and how hard do you have to push?** Rank sweep and λ sweep, at the
   trough band. Which recipe ablates better at rank 10.
5. **Or could you just ask?** The prompt-level control — the deflationary baseline any
   representation-level claim has to beat.
6. **Intervention.** Both recipes × three operators × rank × λ, and what the joint metric does to
   the result.
7. **Beyond MGSM.** FLORES.

## Beat by beat — what backs it, and what is missing

### 1 · Two recipes

Covered. The construction and the equivalence argument are in
[`E4_diffpca_subspace.md`](../experiments/E4_diffpca_subspace.md) and
[`diffpca_equivalence_explainer.md`](../experiments/diffpca_equivalence_explainer.md); the
background prose already exists at
[`paper/workshop/sections_long/background.tex`](../../paper/workshop/sections_long/background.tex).
Note the algebraic identity worth stating once, from [E3](../experiments/E3_results.md#L186):
`alg1` and `none` are the *same* subspace, kept separate on purpose.

The number that motivates carrying both recipes rather than one: at rank 10, mid-layer, DiffPCA
beats Alg1 by only **+0.027 (1.5B)** and **+0.030 (3B)** but **+0.100 (7B)**. The cheap
mean-difference construction is near-optimal on the clean models and leaves real coverage on the
table at 7B — which is the operating point.

### 2 · The entanglement trough

**Already measured, never framed as a claim.** This is the beat with the largest gap between what
exists on disk and what exists in the paper.

E3's H2 is the finding, and it is stated there in almost the words the story wants: ρ is U-shaped
over depth at all three scales — high early, *"a mid/late-network trough where language and content
are maximally entangled,"* then a steep climb as output-language identity re-emerges near the head.

| model | `alg1` trough | layer | relative depth |
|---|---|---|---|
| Qwen2.5-1.5B | 0.479 | L16 | ~60–70% |
| Qwen2.5-3B | 0.455 | L25 | ~60–70% |
| Qwen2.5-7B | 0.337 | L18 | ~60–70% |

Those are the **n=512** figures E3_results.md quotes. At the n=7500 cache the paper actually uses,
7B troughs at **0.4311 @ L18** — same layer, higher floor. Cite the CSV at the matching `n`.

Three things this beat needs before it can be written:

- **The inferential step must be made explicit.** ρ is the captured fraction
  \(\lVert M_s M_s^\top v\rVert^2 / \lVert v\rVert^2\) of a held-out per-prompt translation vector.
  Low ρ means the shared language axis captures *less* of each individual translation — the reading
  "therefore language and content are maximally entangled here" is an interpretation, not a
  definition, and a reviewer will ask. Say it in one sentence and move on.
- **"Middle layers" is imprecise.** The trough sits at ~60–70% relative depth — mid/late, and at 7B
  it is L18 of 28. The intervention bands (10–19 mid, 20–27 high) straddle it. Write the depth
  fraction, not "middle".
- **Currently this curve is plumbing, not argument.** `scripts/extract_trough.py` reduces it to an
  argmin and writes `results/shared/trough_<model>.json`, which downstream phases consume via
  `E5_TROUGH_JSON` to *place the band*. Promoting it to a figure means committing to
  `figs/E3.1_rho_vs_layer_<model>.png` as a paper asset and regenerating it under the paper's
  style — it is not currently in [`paper/workshop/figures/`](../../paper/workshop/figures/).

**Citations to hang here** (all already in [`paper/references.bib`](../../paper/references.bib), so
no new bib work): `wendler2024llamas` and `schut2025english` for the English-pivot reading of
mid-network representations, `zhao2024multilingualism` and `dumas2025tongue` for the
language-vs-content split over depth, `tang2024neurons` for language-specific components.

~~One caution to carry: at 7B, `pooled` (a *content* floor) sits above `alg1` on 17/28 layers, the
massive-activation signature (`sun2024massive`).~~ **Struck 2026-08-31 — that is an n=512 artifact
and does not survive at the n the paper uses.** Counted across every committed E3 headline CSV:

| CSV | `pooled` > `alg1` |
|---|---|
| 7B **n=512** | **17/28** |
| 7B **n=7500** | **0/28** |
| 1.5B (all n), Qwen3-8B | 0/28, 0/36 |
| 3B | 2/36 |

At n=7500 `pooled` is below `alg1` on every layer, in the committed headline *and* in both rank-sweep
modes. Same failure mode as the gate value corrected in
[`campaign_status.md`](../experiments/campaign_status.md): an n=512 number quoted out of
`E3_results.md` prose into an n=7500 context. Drop the caveat rather than softening it — and take
every ρ figure from the CSV at the matching `n`, never from prose.

The caution that *replaces* it is sharper anyway: at 7B the trough is a **step**, not a smooth U
(L18→L19 jumps 4.1σ), the step does not appear at 3B or Qwen3-8B, and it is entirely a
*dispersion* effect — `alg1`'s mean-vector capture is exactly 1.0 at every layer by construction.
Details and the numbers in `campaign_status.md` § "The L18→L19 step".

### 3 · The probe — does the subspace represent language?

**This beat is new. Nothing in `docs/workshop/` promises it, and it is not in the run slate.**

It is also the load-bearing step: it is what licenses the phrase "language-specific subspace"
before any intervention is reported. Without it the paper asserts the subspace is linguistic and
then ablates it; with it, the paper shows it.

The code is in place — [`docs/modules/probe.md`](../modules/probe.md) documents an 11-way
multinomial logistic probe plus the leakage controls that matter here:

- `leave_problems_out_probe` — `GroupKFold` by problem index, so no problem spans the train/test
  boundary. Use this, not `train_language_probe`; the parallel translations of one problem share
  content and a naive split memorizes them.
- `residualize_problem` — partials out the per-problem mean, leaving something closer to pure
  language variation.
- `shuffled_label_floor` — the empirical chance level, by label permutation. Report it. Post-ablation
  probe accuracy is only interpretable against this floor, and "low" has to mean "at floor".

The shape of the run: probe accuracy at the trough band, on clean activations vs activations edited
by each recipe at rank 10, plus the `random` and `pooled` control subspaces from
[`controls`](../modules/controls.md). It is CPU work against activation caches that already exist —
but note the caches are symlinked across worktrees (see [CLAUDE.md](../../CLAUDE.md)), and the 7B
cache is a 112-byte link into `LRD-mmlu`.

One result to anticipate honestly rather than discover in review: **LEACE at λ=1 guarantees no
linear probe beats chance.** That is its defining property, noted at
[`E6_planb_operators.md:42`](../experiments/E6_planb_operators.md#L42) and
[`leace_wiener_explainer.md:142`](../experiments/leace_wiener_explainer.md#L142). So "after
ablation, probe accuracy is low" is *not* evidence about LEACE — it is LEACE's construction. The
probe beat is informative for **projection** (where the drop is an empirical finding) and it is
informative about **which recipe's rank-10 subspace carries more of the language signal**. Frame it
that way or the strongest-looking row in the table is the vacuous one.

### 4 · Rank and λ

Partly in hand, partly in flight.

**Which recipe ablates better at rank 10** — [`E7_diffpca_x_operator.md`](../experiments/E7_diffpca_x_operator.md)
is the head-to-head. Carry Correction #5 from [CLAUDE.md](../../CLAUDE.md): the committed 7B
head-to-head (bn 0.136 / en 0.696) is the 2026-07-12 pilot at a 256-token cap, differentially
truncation-confounded toward diffpca. It cannot share an axis with a 512-token vLLM run.

**Rank** — the E9 grid sweeps it, and the read is blunt: rank-32 collapses everything to
0.107–0.229 accuracy. So the honest answer to "do higher ranks do better" is *no, they destroy the
model*, and the interesting question is how far *down* rank can go before the effect vanishes. The
E7 rank dose + random-floor read is the finer instrument and is still deferred.

**λ** — the completed E9 `grid` moved λ as a dose ladder, one α scaling both bands, so the
ablate:re-inject ratio is pinned at −1:1 in all 407 cells. E9 `lamgrid` (job 297691, submitted
2026-08-29) sweeps the two bands independently — λ_mid ∈ {0, 0.1, 0.2, 0.3, 0.4} × λ_high ∈ {0,
−0.1, −0.2, −0.3, −0.4}, projection arms only, rank 10, at a 1024 cap. **Until it lands, "how much
λ is sufficient to do mixing" has no answer that is not confounded with the dose ladder.** This
beat is gated on that job.

### 5 · The prompt control

Done, on job **297712** — the `en`-complete re-run, all 11 languages at a 1024-token cap — and still
the strongest deflationary move in the paper, though no longer for the reason this beat first gave.

**Renumbered 2026-08-31 off the 297712 per-item rows.** The `+0.040 accuracy` this section used to
quote is the 2026-08-24 pilot (job 294096, n=125, 512-token cap) that Correction #5 rules out, and
it had been carried into a 1024-cap context unchanged — the same failure mode as the n=512 ρ
figures struck in beat 2. Recomputed on the run in hand, macro-mean over `en_cot`'s own ten
languages with a paired problem-cluster bootstrap at B=4000: `en_cot` is **+0.018 accuracy [+0.002,
+0.034] for −0.590 fidelity**, and **−0.370 [−0.397, −0.344] on joint**.

That retires the sentence *"the prompt beats the intervention outright on accuracy gain."* On the
same ten non-`en` languages the best intervention, `alg1_proj_r10_d050`, is **+0.028 for −0.212**,
joint **−0.101**. The two accuracy gains are statistically indistinguishable, and the prompt pays
2.8× the fidelity and 3.7× the joint for its. State the ten-language basis whenever those two
numbers share a sentence: `en_cot` has no `en` cell by construction, so the grid's all-11 figure
(+0.029 / −0.192) is not on the same footing.

**What replaces it is stronger, because it is a mechanism rather than a scoreboard.** The
`*_nativecue` arms hold the pivot-language exemplars fixed and move *only* the answer cue, which
makes them a one-factor contrast rather than a second flavour of the same manipulation. Both pivots
give the same answer, independently:

| contrast — exemplars fixed, cue flipped | Δaccuracy | Δfidelity | Δjoint |
|---|---|---|---|
| `en_cot` − `en_cot_nativecue` | **+0.022** [+0.007, +0.037] | −0.406 | −0.246 |
| `zh_cot` − `zh_cot_nativecue` | **+0.022** [+0.009, +0.035] | −0.262 | −0.183 |

Pivot-language exemplars with a native cue buy nothing at all: `en_cot_nativecue` is **−0.004
[−0.021, +0.012]** against clean, with no CI excluding zero in any of its ten languages. So the
whole of `en_cot`'s +0.018 is the cue flip, and the cue flip is what displaces the output language.
The prompt control therefore does not merely *match* the intervention's accuracy gain — it exhibits
that gain arising from language substitution, at the prompt level, where no representation claim is
available to explain it away. Two pivots agreeing on +0.022 is what makes this a claim rather than
an observation.

Caveat to carry into the text, also renumbered: on 297712 **two** `en_cot` languages have a CI
excluding zero, not one. `es` **+0.064** is clean — zero truncation on either arm. `te` **+0.060
[+0.004, +0.108]** is not: `te`'s clean arm truncates on 21.6% of items against `en_cot`'s 3.6%, an
18-point gap, which is exactly the confound Correction #7 names, so nothing should rest on it.
`bn`'s old +0.168 did evaporate as predicted (+0.028, CI crossing zero). Do not repeat "only German
survives clean" — that is a 294096 number; `de` is +0.020 here and nowhere near significance.

Placing it *before* the intervention section, as the story does, is the better rhetorical order — it
sets the bar the intervention then fails to clear, rather than explaining away a result the reader
has already been given. On the renumbered figures that bar is no longer "a larger accuracy gain" but
"the same gain, by a mechanism visible without a subspace," which is the more useful thing for §6 to
fail against.

### 6 · Intervention

Complete, and it is where this outline has to absorb the existing paper's finding. 37 arms × 11
languages = 407 cells on Qwen2.5-7B. No dot dominates the reference dot. Δaccuracy regressed on
Δfidelity has slope **+0.080 (r = +0.168)** — *positive*, so the two fall together, which is the
opposite of a trade-off. 17 of 37 arms spend fidelity and get nothing; 13 lose both; 5 are no-ops;
**2 trade**, and those 2 are `alg1_proj` at rank 10, rungs 0.5 and 1.0 — Zhao's published recipe
and its half-dose neighbour.

The full argument, the figures, and what not to claim are in
[`paper_thoughts.md`](paper_thoughts.md). Nothing here supersedes it.

"Look for some interesting patterns" is the one place this outline under-specifies relative to what
is already known — see the tension below.

### 7 · FLORES

**Not planned as the story describes it.** Where FLORES appears in this repo it is a
*construction-corpus control*, not a second benchmark: rebuild `M_s` on FLORES-200 sentences and
show the deltas correlate across corpora, which is what defeats the "you found a math-register
subspace, not a language subspace" objection
([`E7_results.md:210`](../experiments/E7_results.md#L210),
[`E5_multibench_intervention.md:94`](../experiments/E5_multibench_intervention.md#L94),
[`hyperparameter_search.md:127`](../experiments/hyperparameter_search.md#L127)).

That is a *better* fit for this outline than "also run the benchmark on FLORES", because it feeds
beat 3: a subspace fit on FLORES that probes and ablates like the MGSM-fit one is direct evidence
the subspace is linguistic. Worth deciding explicitly which of the two FLORES roles is meant. It is
GPU work that is not scheduled and is unlikely to fit before 2026-09-15; treat it as future work in
the workshop paper.

## The tension with the existing spine

Stated plainly, because it is a real decision and not a formatting question.

[`paper_thoughts.md`](paper_thoughts.md) records that the claim was **revised on 2026-08-25**, when
the full E9 grid was read for the first time. The paper stopped being "the intervention trades
fidelity for accuracy" and became "the intervention degrades both, and the published gain is a
metric artifact." The joint metric — correct **and** answered in the asked language — is
contribution 1, and 34 of 37 arms lose on it.

The constructive outline above has no natural home for that. Its beats 1–5 build toward an
intervention, and the substitution finding lands inside beat 6 under "interesting patterns" — which
buries the thing the paper is actually for.

Two ways to resolve it, and they are genuinely different papers:

- **Re-order the exposition, keep the thesis.** Beats 1–3 become a compressed §3 that earns the
  subspace (the probe is the addition worth making, ~0.5 page), and the joint metric stays the
  headline from §1. The paper is still "language substitution, not disentanglement" — it just no
  longer asks the reader to accept "language-specific subspace" on assertion.
- **Change the thesis to a characterization paper.** "Here is what a language subspace is, how big,
  how deep, how strong an edit it takes, and what happens when you use it." The substitution result
  becomes the punchline of the last section rather than the premise of the first.

The first is a week of work and reuses the drafted LaTeX. The second re-frames an abstract,
introduction, and results section that already compile against real numbers, three weeks from the
deadline. **Recommend the first.** The probe beat is the part of the story that is missing from the
current paper and worth the space; the re-ordering of everything else costs more than it returns.

## Gap list, in priority order

| gap | cost | blocks |
|---|---|---|
| Probe before/after ablation — **run, unread** | job 298249 landed rc=0, 17h24m, wrote `E10_probe_erasure_*.csv`; nothing yet says what it found | beat 3 — the load-bearing one; design in [E10](../experiments/E10_probe_erasure.md). **This is now the top of the queue** |
| ~~ρ-vs-layer has no paper-style figure~~ | **done 2026-08-31** — `fig_rho_rank_{math,mgsm}_*` + `fig_rank_curve_*` in `paper/workshop/figures/` | beat 2 |
| ~~ρ-vs-layer-vs-**rank** never measured~~ | **done** — Version A (297809) and Version B (298250) both read out; trough L18 at every rank ≥2, both corpora | beats 2 and 4 |
| en/zh pivot cross at the trough is eyeballed off a PNG, not a number | CPU, same cache — patch landed 2026-08-31, **unsubmitted** | beat 2's mechanism claim |
| Figure 3 (`fig_tradeoff_grid`) not yet generated from the completed grid | one command | beat 6 |
| ~~`lamgrid` (297691) still running~~ | **landed 2026-08-30** — but its `clean` cell at the 1024 cap is still needed before any *gain* is quotable | beat 4's λ answer |
| FLORES role undecided, unscheduled | GPU, unbudgeted | beat 7 |
| No dev/test split in the grid | — | must be stated as a limitation either way |

## Related

- [`paper_thoughts.md`](paper_thoughts.md) — the claim as revised 2026-08-25. Authority on what the
  paper argues.
- [`proposal_and_plan.md`](proposal_and_plan.md) §5 — the 8-page architecture the LaTeX realizes.
- [`tradeoff_grid.md`](tradeoff_grid.md), [`design_rationale.md`](design_rationale.md) — the E9 run
  spec and why it is shaped that way.
- [`campaign_status.md`](../experiments/campaign_status.md) — what is live.
