# Realising the draft — the ordered worklist

**Target:** the Multi-LLL 2026 submission in [`paper/workshop/`](../../paper/workshop/), restructured
onto the story in [`story_2026-09-05.md`](story_2026-09-05.md). Deadline **2026-09-15**; written
2026-09-05, so ten days.

Work top to bottom. The phases are ordered by dependency, not by importance: phase 1 fixes what the
paper is allowed to say, phase 2 turns CSVs into the handful of numbers each beat needs, phase 3
writes prose against those numbers, phase 4 proves the PDF is submittable. Writing prose before
phase 2 is how the old draft ended up quoting an n=512 figure in an n=7500 context twice.

**Two standing rules for every item below.**

1. **Numbers come from CSVs, never from prose** — not from `E<N>_results.md`, not from
   `campaign_status.md`, not from an earlier draft of this paper. Those documents say *where to
   look* and *what to distrust*; they are not the source.
2. **Check [CLAUDE.md](../../CLAUDE.md) § Corrections before quoting anything.** Nine entries, and
   at least five bear directly on beats in this story. They are named per item where they bite.

Status key: `[ ]` not started, `[~]` in progress, `[x]` done, `[!]` blocked.

---

## Phase 0 — decisions that change what gets written

### 0.1 `[x]` Freeze the story
Done: [`story_2026-09-05.md`](story_2026-09-05.md) holds the verbatim outline and numbers the beats
B0--B10. `paper_outline.md` and `proposal_and_plan.md` §5 are demoted to historical.

### 0.2 `[x]` Decide what happens to the six-model joint re-scoring
The drafted `sections/results.tex`, `sections/abstract.tex` and `sections/selection.tex` are built
on six models (gemma-2-2b, Qwen2.5-3B, Qwen2.5-7B, Llama-3.1-8B, Mistral-7B, Phi-3.5-mini), 114
model-arm-pool comparisons, and the gemma-2-2b sign reversal. The story names three models and a
different spine. Three live options, and they are different amounts of work:

- **(a) Demote to a generality subsection.** One short paragraph in the results section plus
  Figure `fig_joint` and the per-language table in the appendix. The joint criterion stays the
  scoring lens throughout; the six-model sweep becomes the evidence that B8's finding is not one
  model's accident. Cheapest, and keeps the strongest external-validity asset in the paper.
- **(b) Appendix only.** Named once in the setup, everything else in the back matter.
- **(c) Cut.** Recovers about a page; loses the only multi-model evidence in the paper.

**Decided 2026-09-05: (a).** The six-model sweep becomes a generality paragraph at the end of the
intervention section, with `fig_joint` and the per-language table in the appendix. The joint
criterion stays the scoring lens throughout the paper, not just there. The setup section therefore
names three models as the study and six as the re-scoring corpus, and must not blur the two.

### 0.3 `[ ]` Confirm the intervention section's model coverage is honest
B8 is the operating point only. On disk: E9 grid CSVs exist for **Qwen2.5-7B-Instruct alone**
(`results/E9/Qwen2.5-7B-Instruct/E9_grid_{dots,agg}_*.csv`, 419 rows each). `results/E9/Qwen3-8B/`
and `results/E9/DeepSeek-R1-Distill-Qwen-7B/` contain **logs only**. The story already says "our
operating point model", so this is a phrasing job, not a gap: the sentence must not imply the grid
was swept on three models. Also carry the two blockers from `campaign_status.md` for why it was not
(the vLLM first-token gate, and V1 multiprocessing putting the engine core out of reach of the
forward hook) into the limitations section.

### 0.4 `[x]` Draft in place, on the ACL template
Rewrite `paper/workshop/sections/*.tex` in place rather than starting a new tree: the template
migration, the float-placement notes and the register fixes in
[`paper/workshop/README.md`](../../paper/workshop/README.md) § "Layout notes" and § "Register" are
worth keeping and expensive to rediscover. Git holds the old prose. `main_long.tex` and
`sections_long/` are **not** migrated and are not touched by any item here.

---

## Phase 1 — the gaps, and what the paper may claim without them

Do this before writing, so that no sentence is drafted against a run that will not land.

### 1.1 `[x]` Establish the state of the three in-flight Qwen3-8B jobs
`campaign_status.md` § "PICK UP HERE" hands off jobs **301259** (smoke), **301260** (`c3` think),
**301261** (`c3` nothink), plus **301105** (E10 probe re-run at the corrected L21 anchor). None of
their outputs are on disk as of 2026-09-05. **Decided 2026-09-05: draft B9 on the two models in hand, widen if Qwen3-8B lands before the
15th.** No cluster action is taken from the laptop. This remains worth doing when a Prajna session
next opens, but nothing in phase 3 waits on it. It is a login-node `sacct` call and a `git pull`,
not a laptop job. **Do not `sbatch`, `scancel` or `scontrol update` anything without the user's
explicit go-ahead in the turn** (CLAUDE.md § "Job control — ask first").

### 1.2 `[x]` Write down the coverage matrix, and design the paper around its holes
Current state on disk, per beat and model:

| beat | Qwen2.5-7B | Qwen3-8B | R1-Distill-7B |
|---|---|---|---|
| B5 geometry (E3) | headline + rank sweep + pairrho, both corpora | rank sweep + pairrho; **headline CSV is stale, Correction #8** | rank sweep + pairrho; **no headline CSV** |
| B6 probes (E10) | `E10_probe_erasure_*.csv` | **missing** — 301105 in flight, L20 run archived under `superseded/` | `E10_probe_erasure_*.csv` |
| B8 grid (E9) | `E9_grid_{dots,agg}` | logs only | logs only |
| B9 prompt control (E8 c3) | `E8_promptctl_table_*.csv` + `promptctl_{agg,paired}` | **missing** — 301260/301261 in flight | `E8_promptctl_table_*.csv` + `promptctl_{agg,paired}` |

The story's B9 says "all three models". Two of three are in hand, and per 1.1 the section is being
written **two-model**, saying so plainly. It is still the strongest deflationary move in the paper
with two. The same holds for B6 unless 301105 has landed.

**Closed 2026-09-05 by a `git pull`.** 28 commits from Prajna sessions landed, and they carry both
missing artifacts. The coverage matrix above is superseded:

- **B6 is three models.** `results/E10/Qwen3-8B/E10_probe_erasure_Qwen3-8B.csv` is job **301775**,
  the re-run at the corrected **L21** anchor. It strengthens the beat rather than complicating it:
  the retrained probe's minimum over 151 cells is **0.9971**, and \Pooled{} displaces the frozen
  probe **further than either language subspace** ($0.186$ against \AlgOne{} $0.243$ and
  \DiffPCA{} $0.296$). Note the superseded L20 run under `results/E10/Qwen3-8B/superseded/` reports
  a frozen value of 0.112 and must not be quoted; `campaign_status.md` still carries that figure
  from before the re-anchor.
- **B9 is three models, with one metric short.** `promptctl_{agg,paired}_Qwen3-8B_{think,nothink}`
  landed, but **not** the per-item rows, so accuracy and response fidelity are available and
  $\joint$ is not. It cannot be imputed: joint is a per-response conjunction, not a function of two
  marginals. The section says so. If the per-item CSVs are pulled from the HF results repo, add a
  `RUNS` entry to `scripts/e8_promptctl_table.py` for each tag and the joint column follows.
- **E9 on the other two models is still not runnable but is now understood.** The upstream commits
  fix the vLLM 0.8.5 seam (`vllm_backend` forces the V1 engine in-process; prefix caching off;
  `prompt_only` decided per token) and the R1-Distill grid went out as **302611**. Nothing of it is
  on disk. §5 and the limitations already say the grid is one model and why.

### 1.3 `[ ]` Decide the R1-Distill B5 fallback
R1-Distill has no `E3_headline_by_layer` CSV. Its trough JSON was seeded from the **rank-sweep**
CSV instead (`trough_DeepSeek-R1-Distill-Qwen-7B.json` records `source_csv:
E3_rank_sweep_math_...`, trough L16, rho 0.4587, relative depth 0.5926). The rank sweep at rank 10
carries the same quantity, so B5's cross-model panel can be built from the rank sweeps for all
three models and skip the headline CSVs entirely — which also routes around Correction #8. Prefer
that: one instrument for all three models beats a better instrument for one.

---

## Phase 2 — pull the numbers

One item per beat. Each produces a small, committed, machine-generated file under
`paper/workshop/numbers/` so that phase 3 never re-derives anything, and so a reviewer question in
December can be answered without re-reading a 52k-row CSV.

### 2.1 `[x]` B5 — the two capture curves, side by side
**Source:** `results/E3/<tag>/E3_rank_sweep_{math,mgsm}_<tag>_n7500.csv`, rows `subspace in
{alg1, diffpca}`, `rank == 10`, column `rho_perprompt` against `layer`.
**Produce:** per model, the alg1 and diffpca curves; their correlation across layers (the story's
"strikingly similar" needs a number, not an adjective); the trough layer and value for each; the
relative depth of each trough; and the alg1--diffpca gap at the trough. Also the `rho_floor` column,
which is the random-subspace floor and is what makes the capture numbers interpretable.
**Gates:** take everything at matching `n` (Correction #8's failure mode is an `n` mismatch, and the
struck `pooled > alg1` caveat in `paper_outline.md` was the same). The trough must come from
`src/trough.py`'s guarded interior rule, not a global argmin — Correction #9; note that
`trough_Qwen3-8B.json` records `global_argmin_layer: 1` against `trough_layer: 21`, which is exactly
the override that rule exists to report.
**Watch for:** the story says "trough in the middle to late layers". The three troughs sit at
relative depth 0.59--0.64 (L18/28, L21/36, L16/28). Write the depth fraction, not "middle layers",
and reconcile it explicitly with Schut et al.'s middle-layer claim in B0 rather than letting the
reader notice the mismatch.

### 2.2 `[x]` B5 supporting — is the similarity of the two curves a finding or a tautology?
DiffPCA is *defined* as maximising the captured variance the curve plots, so it must be >= alg1 at
every layer and rank. The interesting quantity is therefore the **gap**, and how flat it is. The
number that motivates carrying both recipes (from `paper_outline.md`, to be re-derived from CSV, not
quoted): at rank 10 mid-layer, diffpca beats alg1 by ~+0.03 at 1.5B/3B but ~+0.10 at 7B. Recompute
for the three story models and state the identity `alg1 == none` once
(`E3_results.md` records it; `docs/experiments/shared_methods.md` proves it).

**Done 2026-09-05** — `paper/workshop/numbers/b5_geometry.{py,json,md}`. What came back, so §3
can be drafted against it:

- **The two curves are not merely similar, they are nearly the same curve.** Pearson +0.988 to
  +0.9995 over layers in all six model-by-corpus cells; Spearman +0.973 to +0.999. The story's
  "strikingly similar" is quantified.
- **The troughs coincide exactly.** alg1 and diffpca trough at the same layer in every cell:
  L18/28 (Qwen2.5-7B), L21/36 (Qwen3-8B), L16/28 math and L17/28 mgsm (R1-Distill). Relative depth
  **59--67%**, so write the depth fraction and reconcile it with Schut et al.'s "middle" rather
  than inheriting the word.
- **The absolute level is the headline, and it foreshadows B6.** At the trough the rank-10 subspace
  captures **0.431** (7B/MATH) and **0.297** (7B/MGSM) of a held-out translation vector; R1-Distill
  bottoms at **0.240** on MGSM. Even the recipe that is *defined* to maximise this capture reaches
  only 0.479 / 0.352 there. Half to three quarters of a translation vector lies outside the
  subspace at exactly the depth the intervention edits.
- **DiffPCA's advantage is real but small, and it peaks at the trough.** Mean gap +0.005 to +0.017
  over layers; at the trough +0.048 (7B/MATH), +0.055 (7B/MGSM), +0.017 (Qwen3-8B), +0.035/+0.057
  (R1-Distill). The two recipes differ most exactly where capture is worst, which is the sentence
  that earns carrying both. **Note the correction this forces:** `paper_outline.md` says diffpca
  beats alg1 by "+0.100 at 7B" mid-layer. That figure is not reproduced by this instrument and must
  not be quoted; use +0.048.
- **Rank tells the structural story on its own.** `alg1` is NaN above rank 10 in every sweep,
  because Algorithm 1 is bounded at rank L-1; diffpca is not, and climbs from 0.431 to **0.740** at
  rank 100 on 7B/MATH. At rank 1 the two are indistinguishable (0.176 vs 0.182): the first
  direction is shared and the gap only opens with rank. This is a table or a panel, not a sentence.
- **Guards, all reported rather than masked.** The interior guard fired exactly once, on
  Qwen3-8B/MATH, overriding a global argmin at L1 (rho=0.543) -- Correction #9 doing its job.
  `alg1 == none` to 1e-6 everywhere, so state the identity once and drop `none`. `pooled` never
  exceeds `alg1` on Qwen2.5-7B or Qwen3-8B, consistent with the struck n=512 caveat, but it does on
  **4--5 layers of R1-Distill**; check where before claiming the content floor is uniformly below.
  The random floor sits at 0.002--0.003 at rank 10, which is what makes these capture numbers
  interpretable at all.

### 2.3 `[x]` B6 — the probe table, frozen against retrained
**Source:** `results/E10/<tag>/E10_probe_erasure_<tag>.csv`. Columns already carry the exact
contrast the story wants: `probe_kind in {frozen, retrained}`, `subspace in {clean, alg1, diffpca,
pooled, random}`, `rank`, `lam`, `acc`, `acc_floor` (measured by label permutation, `floor_measured`
flags it), `acc_over_floor`, and `trough_layer`.
**Produce:** at the trough band, rank 10, lambda 1.0 — `frozen` accuracy and `retrained` accuracy for
each subspace, each against its measured floor, for Qwen2.5-7B and R1-Distill (and Qwen3-8B if 301105
landed).
**The claim to check, in the story's own terms:** frozen drop = displacement; retrained staying high
= no erasure. Confirm the sign pattern before writing it. The known headline from
`campaign_status.md` is that the two new models **disagree** — Qwen3-8B's frozen probe falls to 0.112
against a 0.09 floor under alg1, R1-Distill's stays at 0.946 — so "both subspaces accomplish only
displacement" may need to be stated per model rather than as one sentence. Verify from CSV.
**Gate, and it is load-bearing:** **LEACE at lambda=1 guarantees no linear probe beats chance.** That
is its construction, not a finding (`E6_planb_operators.md`, `leace_wiener_explainer.md`). If any
LEACE row appears in this table it must be labelled as the analytic guarantee it is. The probe beat
is informative for **projection**.
**Second gate:** `campaign_status.md`'s E10 read-out records that `pooled` does not discriminate and
that the probe is at ceiling on clean activations (`acc = 1.0`, first data row of the 7B CSV). A
probe at ceiling bounds what a drop can mean; say so once.

**Done 2026-09-05** — `paper/workshop/numbers/b6_probes.{py,json,md}`, two models
(Qwen3-8B pending 301105). The result is sharper than the story anticipates, and in the same
direction:

- **There is no erasure at all, anywhere in the sweep.** The retrained probe's minimum over all
  127 cells is **0.9993** (Qwen2.5-7B) and **0.9985** (R1-Distill), against permutation floors of
  0.086 and 0.089. Not one cell falls below 0.99 — not at rank 100, not at lambda 1.0, not at any
  layer, under either subspace. Removing 100 of 3584 dimensions leaves language perfectly
  linearly decodable to a readout that is allowed to look for it again.
- **Displacement is real on one model and marginal on the other.** At the trough, rank 10,
  lambda 1: frozen falls 1.000 → **0.357** (alg1) and **0.441** (diffpca) on Qwen2.5-7B, but only
  to **0.946** and **0.925** on R1-Distill. State it per model; one sentence will not cover both.
- **The control that decides the beat is `pooled`, and it does not discriminate.** A rank-10
  *top-variance content* subspace displaces the frozen probe to **0.364** on Qwen2.5-7B, against
  alg1's 0.357 and diffpca's 0.441. So the frozen drop is not evidence that the ablated subspace is
  language-specific. `random` at the same rank leaves the probe at **1.000** at every rank up to
  100, so it is not a dimension-count artifact either: it takes a data-derived subspace, but not a
  language-derived one. This is the sentence B6 exists to produce.
- **The dose response is a threshold, not a ramp.** lambda 0.25 does essentially nothing (0.998);
  the drop is all in the 0.5-to-1.0 range. Relevant to B8, where the arms that trade are exactly
  the rank-10 projections at rungs 0.5 and 1.0.
- **Two bounds to state, not bury.** The clean probe is at ceiling (1.000), so "retrained stays at
  1.000" means "not erased" and cannot mean "unchanged in margin". And the frozen probe is an
  out-of-distribution readout: alg1 rank-10 lambda-1 frozen accuracy wanders between 0.092 and
  0.890 across the 28 layers of Qwen2.5-7B without being monotone in depth, so a single-layer
  frozen value is a noisy instrument.
- **LEACE is absent from this sweep, which is what makes it informative.** Every operator here is
  an orthogonal projection, so every drop is empirical. Had LEACE at lambda=1 been included, its
  at-floor retrained probe would have been its own construction restated
  (`docs/experiments/leace_wiener_explainer.md`). Say this once in the text so a reviewer does not
  ask for the arm that would have been vacuous.

### 2.4 `[x]` B7 — transcribe Zhao's table
This is **literature, not our run**: no `d1` phase output exists under `results/E8/`. Reproduce their
before/after MGSM accuracy with fidelity in parentheses from the paper, cite it, and state the two
facts the story's argument turns on: **lambda was tuned per language**, and **the gains are modest**.
The tuning-suspicion sentence must be a stated methodological concern with our grid as the evidence,
not an insinuation. Draft it, then reread it cold.

**Done 2026-09-05, and the shape changed.** Fetched from the arXiv HTML: the paper evaluates **ten**
open-weight models over the eleven languages, reporting before/after accuracy with response fidelity
alongside, and it was accepted to **NeurIPS 2025** (the bib entry is corrected from `@misc`). The
important finding is negative: **the paper does not state how the ablation coefficient is chosen at
all.** Section 2.2 introduces it as a strength control and says nothing about selection methodology,
per-language variation, objective, or calibration data. So the argument is not "they tuned per
language and did not say so loudly enough"; it is that the selection rule is **unspecified in the
paper** and, per this repo's own audit of the released code
(`docs/workshop/proposal_and_plan.md` C5, `validate_zhao_hook.py`), **selected per language on the
evaluation data** in the implementation. Two further code divergences are in that audit and are
stated in §5: the hook's layer counter advances twice per call, so the projector applied at layer
`a` is the subspace fitted at `2a+1`; and the edit fires during decoding as well as over the prompt.
No exact table cells were transcribed, and none are needed: §5 characterises the protocol and the
effect size qualitatively and puts our own grid against it. **If a reviewer wants the table quoted,
transcribe it from the PDF rather than from the HTML summarisation used here.**

### 2.5 `[x]` B8 — pull the grid apart
**Source:** `results/E9/Qwen2.5-7B-Instruct/E9_grid_{dots,agg}_Qwen2.5-7B-Instruct.csv` (419 rows =
37 arms x 11 languages + clean), columns `cond, lang, acc, fid, trunc, family, basis, operator,
rank, rung, lambda_mid`, plus `acc_lo/acc_hi` and `response_fidelity_lo/hi` in the agg file.
**Produce:** (i) the count of cells with a nominal accuracy gain and how many survive multiplicity
correction — this is the story's "could have very likely just been outliers", and it needs a
multiple-comparisons argument, not an eyeball; (ii) the same count under the joint criterion; (iii)
the arm taxonomy already read out in `E9_results.md` (17 of 37 spend fidelity and get nothing, 13
lose both, 5 no-ops, 2 trade) **re-derived from the CSV**; (iv) the Delta-accuracy-on-Delta-fidelity
regression (`E9_results.md` reports slope +0.080, r = +0.168 — positive, so they fall together,
which is the opposite of a trade-off and is the single most quotable number in this beat).
**Gates:** the `grid` dose ladder only samples the -1:1 diagonal, so "how much lambda is sufficient"
is answerable only from `lamgrid`, which sweeps the two bands independently. Check whether
`lamgrid` output is on disk before making any claim about lambda sufficiency. Rank-32 collapses
everything to 0.107--0.229 accuracy, so the honest rank finding is that higher rank destroys the
model. There is **no dev/test split in the grid** — this must appear in the limitations either way,
and it sharpens rather than weakens the outlier argument.

**Done 2026-09-05** — `paper/workshop/numbers/b8_grid.{py,json,md}`, re-derived from the CSVs
rather than quoted from `E9_results.md`, and reproducing it exactly (the 17/13/5/2 taxonomy, the
+0.0796 slope, both named arms). Four things it adds, and the outlier argument is now quantitative:

- **The gain rate is what noise looks like.** 152 of 407 cells (37%) are nominally above clean on
  accuracy, 88 by more than 0.02. On the joint criterion, 110 and 65. A grid this size scattered
  around zero produces that many positive cells for free; the per-cell view cannot distinguish a
  gain from a coin.
- **Pooled and Holm-corrected, almost nothing survives.** All-11: 12 of 37 arms sit above clean on
  accuracy, **1** survives Holm (`alg1_proj_r10_d050`, +0.0295). On the joint criterion **1** of 37
  survives, at Holm p = **0.045**, which is the borderline `alg1_proj_r1_d100` (+0.0160
  [+0.0044, +0.0276]). **On the low-resource pool, 0 of 37 arms survive Holm on either accuracy or
  the joint criterion** — and low-resource is precisely where the published gains are said to
  concentrate. That is the single most useful number in the beat.
- **The one apparent joint winner is inside the noise floor.** The five rank-1 arms are near-no-ops
  by construction; their pooled accuracy deltas spread with **SD 0.0076**. The +0.0160 winner is
  2.1 SD of pure reshuffling, and it is a rank-1 arm itself. The problem-cluster bootstrap does not
  see this, because it resamples problems while treating each item's outcome as fixed given the arm.
  Write the mechanical argument, not the p-value; a conclusion that flips between Holm p = 0.045 and
  0.063 on bootstrap configuration is not a conclusion.
- **There is no trade-off to tune along.** Slope of d(accuracy) on d(fidelity) is **+0.0796**
  (r = +0.168) over all 407 cells and **+0.0688** (r = +0.301) over the 295 that pass the truncation
  gate — tightening the gate strengthens the positive association. They fall together. Only 2 of 37
  arms trade at all, and they are `alg1_proj` rank 10 at rungs 0.5 and 1.0: Zhao's published recipe
  and its half-dose neighbour, the one place in a 37-arm sweep where the advertised effect appears.

**Three caveats that must travel with these numbers into the text.** 112 of 407 cells fail the
repo's truncation gate at a 512 cap, driven by clean `te` at 0.788 and `bn` at 0.368 — confounded
before any edit lands, so the rank-32 "collapse" is the token cap, not a capability loss. The dose
ladder samples only the -1:1 diagonal, so nothing here bounds the operator family off that diagonal;
`lamgrid` did find a trade-off along the axis E9 could not reach, and the paper must say so rather
than overclaim. And there is no dev/test split, which is what makes the multiplicity accounting
above the whole of the argument rather than a footnote to it.

### 2.6 `[x]` B9 — the prompt control, per model
**Source:** `results/E8/promptctl_{agg,paired}_<tag>.csv` and the generated tables
`results/E8/<tag>/E8_promptctl_table_<tag>.csv`, with the written read-outs at
`docs/experiments/E8_promptctl_table_<tag>.md`.
**Produce:** per model, for the macro-mean over `en_cot`'s own ten languages: Delta accuracy,
Delta fidelity, Delta joint, with the paired problem-cluster bootstrap. Then the one-factor
`*_nativecue` contrasts, which are the mechanism claim: exemplars held fixed, only the answer cue
moved. Then the same three deltas for the best intervention arm from 2.5, on the same ten languages.
**Gates, all three of them:** (i) **never put the two models on a shared axis** — Qwen2.5-7B is
greedy at a 1024 cap, R1-Distill samples at 16384; both read-out docs say so in their own headers.
(ii) Use each run's `{p}_question` replicate spread as its own noise floor before calling any delta
real; on R1-Distill that floor swallowed the entire `en_cot` effect. (iii) State the ten-language
basis whenever the prompt and intervention numbers share a sentence — `en_cot` has no `en` cell by
construction, so the grid's all-11 figure is not on the same footing. Corrections #5 and #7 rule out
every 512-token-cap and 256-token-cap number here.

**Done 2026-09-05** — `paper/workshop/numbers/b9_prompt_control.{py,json,md}`, two models, each
read against its own clean and never across the two. It reproduces the 297712 figures the outline
records, and adds three things:

- **The prompt and the intervention buy the same accuracy, and the prompt pays more for it.** On
  Qwen2.5-7B over `en_cot`'s ten languages, `en_cot` is **+0.018 accuracy for −0.590 fidelity**
  (joint −0.370); `zh_cot` is +0.027 for −0.954. The best intervention arm on the same ten
  languages, `alg1_proj_r10_d050`, is **+0.028 for −0.212** (joint −0.101), and Zhao's own recipe
  `alg1_proj_r10_d100` is +0.018 for −0.246. The two accuracy gains are the same size; the prompt
  pays roughly 2.8x the fidelity for it. State the ten-language basis whenever those numbers share
  a sentence.
- **The translate-test ceiling is the number that ends the argument, and the outline does not have
  it.** `en_question` translates the problem and gives **+0.251** accuracy on Qwen2.5-7B and
  **+0.299** on R1-Distill, at total loss of fidelity. If fidelity is genuinely not the objective,
  the available gain is an order of magnitude larger than anything the residual-stream edit
  produces, and it needs no subspace. That is the honest upper bound on what language substitution
  is worth, and it belongs in the section.
- **The cue-flip mechanism is real on Qwen2.5-7B and absent on R1-Distill.** Holding the pivot
  exemplars fixed and moving only the answer cue: **+0.0224** (en pivot) and **+0.0220** (zh pivot)
  on Qwen2.5-7B, two independent pivots agreeing, so the whole of `en_cot`'s +0.018 is the cue. On
  R1-Distill the same contrasts are **−0.0044** and **+0.0004**: its gain comes from the exemplars,
  not the cue. Do not generalise the mechanism across the two.

**And one limitation is retired.** R1-Distill emits an explicit reasoning trace, so trace language
is measurable apart from response language, and the two move together: macro-mean trace fidelity
tracks response fidelity to within 0.08 on every arm (clean 0.954 against 0.982; `zh_cot` 0.543
against 0.619). The substitution reaches the reasoning itself, not only the surface answer. The
drafted limitations paragraph "no reasoning-mode models ... reasoning-trace fidelity is not
measured anywhere here" is now false and must be rewritten into a finding.

### 2.7 `[x]` Close the bibliography gap before §2 is written
`paper/references.bib` has 16 entries and **none of them is the MATH dataset**. B1 cannot be written
without it. Checked 2026-09-05, the keys present are: `belrose2023leace, dumas2025tongue,
marshall2024refusal, nostalgebraist2020logit, rimsky2024steering, schut2025english, shi2022language,
singh2025global, sun2024massive, tang2024neurons, tikhonov2021heads, turner2023steering,
wendler2024llamas, xie2022discovering, zhao2024multilingualism, zhao2025less`. Everything the
introduction and the geometry sections need is there; what is missing is dataset and model
provenance. Add at least: Hendrycks et al. MATH; Cobbe et al. GSM8K, which MGSM translates; the
Qwen2.5 and Qwen3 technical reports; and DeepSeek-R1 for the distilled model. Use ACL Anthology
entries where they exist rather than arXiv preprints.

### 2.8 `[ ]` Fix the paper's number-provenance debt in one pass
Every figure and table caption should be regenerable. The commands are in
[`paper/workshop/README.md`](../../paper/workshop/README.md) § "Regenerating the floats"; extend that
section to cover `make_figs_e3rank.py` and `make_figs_e10.py`, which post-date it.

---

## Phase 3 — write

Section order follows the story. Write each section only after its phase-2 item is done. Match the
repo's register: prose with rationale, no bullet dumps, no em-dashes, no meta-commentary about the
paper's own honesty, no rhetorical questions, section titles that name a topic rather than assert a
conclusion (`paper/workshop/README.md` § Register lists the four failure modes this draft already
had once).

### 3.1 `[x]` §1 Introduction (B0)
Middle-layer reasoning from `schut2025english`, with `wendler2024llamas`, `dumas2025tongue`,
`zhao2024multilingualism`, `tang2024neurons` as the supporting literature — all already in
`paper/references.bib`, so no new bib work. Zhao's claim. **The two questions, stated as the two
questions**: is the subspace truly language-specific, and are the gains artifacts of tuning and of
a fidelity trade-off. Then the design-space widening: two subspace recipes crossed with three
operators, so that an effect can be attributed to the subspace or to the operator separately.

### 3.2 `[x]` §2 Background and setup (B1, B2, B3, B4)
The two datasets, both mathematical: MATH as the fitting corpus (citation to be added, item 2.7), MGSM
(`shi2022language`) as the evaluation benchmark, and why the split matters (the subspace is
estimated on a corpus disjoint from the benchmark). Zhao's Algorithm 1. Translation vectors and the
expectation that they lie largely in a language subspace. DiffPCA as the construction that optimises
that capture directly. Models: Qwen2.5-7B-Instruct as the operating point, Qwen3-8B and
DeepSeek-R1-Distill-Qwen-7B for generality. The joint criterion, defined here since B8 and B9 both
score against it.

### 3.3 `[x]` §3 What the subspaces capture (B5)
Side-by-side capture curves; the correlation between them; the trough at 0.59--0.64 relative depth.
Make the inferential step explicit in one sentence: rho is the captured fraction of a **held-out
per-prompt** translation vector, so low rho means the shared axis captures less of each individual
translation, and "language and content are maximally entangled here" is an interpretation of that,
not a restatement.

### 3.4 `[x]` §4 Do the subspaces carry language identity? (B6)
The two probes and what each one answers. Displacement against erasure. The floor. The LEACE caveat.
Per-model, if the models disagree.

### 3.5 `[x]` §5 Intervention (B7, B8) — **shape depends on item 0.2**
Zhao's table, the per-language tuning, the grid, the outlier argument, the joint criterion. If 0.2
resolves to (a), the six-model generality paragraph lands at the end of this section.

### 3.6 `[x]` §6 The prompt control (B9)
Placed after the intervention, as the story places it: the question is whether the same accuracy gain
is available for a prompt-format change, once fidelity is set aside. Two or three models depending on
1.1.

### 3.7 `[x]` §7 Conclusion (B10)
The story's closing move, and it is a careful one: the middle-layer localisation evidence is not in
dispute; what is in dispute is that the mechanistic account has yet produced utility rather than
validation of itself. Keep the "yet".

### 3.8 `[x]` Abstract, rewritten against the new spine
The current abstract is entirely the six-model re-scoring. It has to become the three-model arc.
Write it last, from the finished sections.

### 3.9 `[x]` Limitations and ethics, updated
Both files exist and are good. Update: the model set, the grid's missing dev/test split, the
single-model grid and *why* (the two vLLM blockers from 0.3), the probe's ceiling on clean
activations, and the per-model disagreement in B6 if it holds. The ethics section's substitution
argument survives the restructure unchanged and is one of the paper's better paragraphs.

### 3.10 `[ ]` Appendix, re-cut
Per-language tables; whichever of the oracle patch, clamp factorial and difference-in-differences
survive 0.2; the full probe table; the full grid taxonomy; the statistics and language-identification
detail. Appendices are unlimited at this venue, so the cut is editorial, not budgetary.

---

## Phase 4 — make it submittable

### 4.1 `[ ]` Regenerate every float from data
`make_figs_e3rank.py`, `make_figs_e10.py`, `make_figs_e8.py`, `make_table_e8.py`. Most target PDFs
already exist under `paper/workshop/figures/{E3,E8,E10}/`; regenerate rather than trust them, since
the trough fix of 2026-09-02 postdates some (Correction #9 names
`fig_rank_curve_*_Qwen3-8B` specifically).

### 4.2 `[ ]` New floats this story needs that do not exist yet
At minimum a probe figure or table for B6 in the paper's own style, and whatever B8's outlier
argument needs beyond `fig_tradeoff_grid_Qwen2.5-7B`. Decide figure count against the page budget
first: 8 body pages, references and appendices unlimited.

### 4.3 `[ ]` Run the compliance check, and read what it says
```bash
python3 .claude/skills/acl-paper/scripts/check_acl.py --build
```
Invoke the `acl-paper` skill before touching the preamble or the floats. `acl.sty` and
`acl_natbib.bst` **may not be modified** — layout problems get solved in the prose or the floats.

### 4.4 `[ ]` Anonymity sweep
Double-blind. `[review]` stays on. No de-anonymised author block, no repository URL that identifies
the authors, no acknowledgements. The ethics section says the authors were contacted before
submission; check that sentence does not de-anonymise.

### 4.5 `[ ]` Final read for register and for claims that outran their evidence
Read the four register failure modes in `paper/workshop/README.md` and check the draft against them.
Then check every number against its phase-2 file, and every claim against the Corrections list.

---

## Update this file as you go

Tick items, and when an item turns out to be wrong about what is on disk, fix the item rather than
working around it. Anything decided here that hardens into a project fact belongs in
`docs/experiments/campaign_status.md` before the session ends.
