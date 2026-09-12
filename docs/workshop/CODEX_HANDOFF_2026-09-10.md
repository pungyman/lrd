# Codex handoff: Multi-LLL 2026 workshop paper

Last updated: 10 September 2026

This file is the continuity record for a new Codex session or account. It is intended to be
self-contained enough that the next session does not need the original chat transcript.

## Start here

1. Treat `docs/workshop/story_2026-09-05.md` as the authority on the paper's narrative.
2. Read `docs/workshop/rewrite_2026-09-07.md` for the scientific corrections and broader rewrite
   history.
3. Inspect `git status` and `git diff` before editing. The rewrite is intentionally uncommitted;
   preserve all existing changes and do not reset the worktree.
4. The submission source is `paper/workshop/main.tex`. The current compiled artifact is
   `paper/workshop/main.pdf`.
5. Continue editing in place. Do not revive the older argumentative order from
   `paper/workshop/main_long.tex`, `paper_outline.md`, or `proposal_and_plan.md` when it conflicts
   with the dated story file.

## User's goal and editorial preference

The user is submitting to the Multi-LLL 2026 workshop:
`https://xiaoaugenstern.github.io/Multi-LLL-2026/`.

The user authorized a substantial rewrite, including a full rewrite if needed. The desired paper
should be a good read rather than a compressed experiment log. It should preserve the intended
scientific story while improving motivation, argumentative flow, interpretability, and visual
communication. When revising, prefer a clear conceptual reason for an experiment over lists of
settings or bookkeeping qualifications. Necessary caveats should remain, but they should support
the argument instead of becoming the argument.

Latest preference: the results should read as completed work, not a proposal for confirmation.
Lead with findings rather than enumerating positive cells, tests, and qualifications. Keep
material statistical limits in the appendix and Limitations, without repeating a future-work
disclaimer immediately after a positive result or ending the conclusion with a rerun checklist.

The user has repeatedly given line-level feedback through PDF annotations. Treat later feedback
as refinement of the same narrative, not a request to revert to the original draft.

## Narrative spine

The paper tests the chain of claims behind language-subspace interventions:

1. **Geometry:** Does a proposed language subspace capture variation induced by translating the
   same problem?
2. **Erasure:** Does removing that subspace actually eliminate linearly decodable language
   identity, or merely displace a readout trained on clean activations?
3. **Utility:** Across a meaningful intervention design space, does editing yield more answers
   that are both correct and in the requested language?
4. **Behavioral control:** Can prompt-only changes produce similar accuracy movements while also
   changing response language?

The conclusion is deliberately narrower than a binary verdict on disentanglement. The subspaces
track language-related variation and causally affect behavior, but orthogonal removal does not
erase language identity, and the strongest accuracy gains generally do not improve multilingual
utility. One rank-one configuration is a real positive exploratory exception and must not be
explained away.

## Reader-facing terminology and claims

- The estimator called `alg1` internally is **Mean-SVD** in the paper. The user objected to calling
  it “Alg 1,” which sounded like a paper-internal algorithm. Keep internal result identifiers
  unchanged, but use the `\AlgOne{}` macro, currently defined as `\textsc{Mean-SVD}`, in prose,
  tables, and figures.
- `DiffPCA` is centered PCA on unit-normalized within-problem residuals. Do not call it the exact
  optimizer of the unnormalized held-out pairwise capture statistic.
- The control stored internally as `pooled` is reader-facing **Activation-PCA**: normalized PCA
  over all activation rows without language labels or problem matching. It is a high-variance
  control, not a proven content-only subspace.
- A frozen-probe failure is evidence of displacement relative to an old decision boundary, not
  erasure. Near-perfect retrained accuracy is positive evidence that language remains linearly
  decodable after projection.
- “Dose” in the E9 grid is an activation-edit energy target. It is not a literal multiplier on
  `lambda`. The central coefficients are `+0.3/-0.3`; both layer bands scale together.
- Joint accuracy is `J = E[C_i F_i]`: a response counts only if it is correct and its detected
  language matches the language requested by the original problem.
- The significant rank-one joint gain is exploratory positive evidence. Its limitations are
  selection on the evaluated benchmark, approximate bootstrap inference, proximity to the
  significance threshold, no independent confirmation set, and generation limits.

## Decisions made during the recent chat

### Title

The user selected **“When More Correct Is Not More Multilingual: Evaluating Language-Subspace
Interventions.”** Keep this exact title unless the user requests another change.

### Abstract and introduction

- The abstract was shortened from about 192 words in a second accessibility pass. After reader
  feedback, its original first two sentences and original final two sentences were restored; the
  middle remains simplified. It replaces estimator names, projection terminology, depth profiles,
  and multiplicity details with plain-language descriptions. It retains the +2.95 accuracy/-8.80
  joint contrast and the +1.60 joint exception. The earlier abstract's final two sentences were
  subsequently restored because they state the conceptual takeaway more sharply: tracking
  language is not the same as containing language identity, and geometry, erasure, and
  language-preserving utility are separate claims. The positive configuration is identified as an edit using one
  direction per layer from the published method (the rank-one Mean-SVD reference configuration),
  not an unspecified "configuration." Full statistical and configuration details remain in the body.
- The final introduction paragraph was shortened into the paper's argumentative handoff rather
  than repeating a section-by-section summary. Do not reintroduce a second roadmap there.

### Probe section and Figure 2

- A dense table and bookkeeping paragraph were replaced by a three-panel depth plot generated as
  `fig_probe_depth_rewrite.pdf`.
- Figure 2 contrasts frozen and retrained probes for Mean-SVD and DiffPCA across depth in all three
  models. The frozen trajectories are non-monotonic and model-dependent; the retrained curves sit
  at the ceiling.
- The closing probe paragraphs now distinguish the visible depth result from the complementary
  rank and strength slices. They retain the worst retrained accuracies: 0.9993, 0.9971, and 0.9985
  for Qwen2.5, Qwen3, and R1-Distill.

### Section 5 framing

The user felt the earlier opening sounded insulting toward Zhao et al. and then devolved into
bookkeeping. Section 5 was initially rewritten as “Exploring a richer intervention design space”
and is now **“Activation interventions and prompt controls.”** It
motivates four scientifically distinct axes before discussing prior results:

- subspace recipe: Mean-SVD versus DiffPCA;
- rank: 1, 4, and 10, with rank 32 available for DiffPCA;
- operator: orthogonal projection, LEACE-style oblique projection, and Wiener shrinkage;
- strength: reference dose plus 0.5, 1.5, and 2 times reference edit energy.

The operator axis is presented as extending the intervention family beyond Zhao et al., not as a
fault in their work.

Zhao et al. are now framed as an important landmark. The paper states that their released analyzer
selects a separate coefficient pair for each language from evaluated results by maximizing
`2 delta-accuracy + delta-fidelity`. Consequently, the reported aggregate is a collection of
language-wise tuned optima under a composite objective rather than the output of one fixed global
intervention. The deliberately neutral formulation is: there is no single coefficient pair that
can simply be rerun to reproduce the aggregate; reproducing it requires repeating the
outcome-guided selection. Preserve the appendix caveat that the inspected analyzer revision is not
assumed to have produced every published number.

### Latest five PDF comments: leaner results and integrated prompt comparison

- Removed the `A-J` aside after the joint metric. The strict treatment of unidentifiable responses
  and the scope of the metric remain in the scoring appendix and Limitations.
- Reduced main-text inference details to equal language weighting, paired bootstrap intervals,
  and Holm correction across 37 settings, with a pointer to Appendix B.1.
- Replaced the opening enumeration of 407/152/110/12/3 cells with the contrast between the
  accuracy winner and the joint-accuracy winner. Counts and truncation details are in Appendix B.2.
- State the rank-one +1.60-point joint gain directly, retaining its interval and adjusted p-value.
  Removed the immediate independent-confirmation disclaimer and the conclusion's rerun checklist.
  Benchmark selection and other real limitations remain explicit in Limitations and the appendix.
- Prompt controls are now subsection 5.5, “How much does a prompt pivot buy?”, not a standalone
  section. Table 2 compares published Zhao accuracy gains, our Qwen2.5 grid's accuracy winner,
  and both English and Chinese prompt pivots across the three models (two Qwen3 modes).

**Critical comparison basis:** Table 2 uses the common **nine** languages excluding both English
and Chinese. Re-average each method on precisely this set against its own clean baseline. Do not
mix the grid's original eleven-language mean with the English- or Chinese-pivot ten-language
means. Keep the grid configuration selected on all eleven languages fixed; do not reselect on
the nine-language subset. Consequently its accuracy gain is +3.02 in Table 2 versus +2.95 in
Table 1, and its joint change is -11.33 versus -8.80. These are intentional, not inconsistencies.

On the nine-language basis, accuracy deltas (Zhao / grid / English pivot / Chinese pivot) are:

- Qwen2.5: +0.93 / +3.02 / +1.78 / +3.42 points.
- Qwen3 thinking: +1.38 / unavailable / +1.87 / -1.73.
- Qwen3 non-thinking: unavailable / unavailable / +1.42 / +0.36.
- R1-Distill: +2.40 / unavailable / +1.07 / +2.58.

Zhao values were verified against Table 1 of the official NeurIPS 2025 PDF and transcribed into
`numbers/zhao2025_mgsm_table1.json`. There is no published Qwen3 non-thinking row in that table;
its reported Qwen3 row is thinking mode. Do not invent missing joint scores: published
per-language fidelity/joint values and local Qwen3 prompt joint scores are unavailable.
Table 2 is descriptive, not a controlled ranking: generation budgets/protocols differ. Exact
protocols and cue/translate-test details are in Appendix E. The earlier English-only ten-language
table is retained there as Table 4, explicitly distinguished from the common-nine comparison.

### Baseline terminology

The user found “clean” opaque. Reader-facing text now uses **“no-intervention baseline”** on first
mention, **“No intervention (absolute)”** in Table 1, and **“baseline”** thereafter. Prompt
experiments use the more specific **“native-prompt baseline.”** Internal condition identifiers such
as `clean` remain unchanged in data files and generator code where needed.

### Literature positioning pass

The introduction now places the paper in four connected lines of work: multilingual
representation geometry, language-specific neurons, decoder-only language--reasoning
separation, and multilingual MoE routing. The MoE paragraph explicitly treats expert-routing
work as an architectural extension of the same motivating hypothesis while preserving the
paper's distinction between language correlation, erasure, and useful intervention. The probe
section now cites the probe-interpretation and concept-subspace literature, and the intervention
section names the broader activation-steering lineage. Eight bibliography entries were added;
the manuscript now cites 24 unique works rather than 11. The Mean-SVD discussion now attributes
its common-specific low-rank decomposition lineage to Piratla et al. (2020) and Xie et al. (2022),
rather than implying that Zhao et al. invented the construction.

### Section 2 cleanup and construction algorithms

The main setup now omits assumed or misplaced protocol bookkeeping: the redundant MGSM fitting
sentence, zero-shot cache explanation, Qwen3 mode note, and zero-based layer-index statement were
removed. The lower-resource grouping is defined in one plain sentence. Essential implementation
details moved to Appendix A, and Qwen3's non-thinking representation/probe mode is recorded in
Appendix C. Appendix Table 3 gives complete side-by-side procedures for Mean-SVD and DiffPCA.

### Figure 3 redesign

The old single-panel scatter obscured the richness of the grid, omitted rank and dose encodings,
used competing color/shape legends, and allowed three large rank-32 failures to compress the
scientifically relevant region.

The new full-width Figure 3 has two panels:

- **Panel (a):** a structured 6-by-7 matrix showing all 37 measured configurations. Rows cross
  recipe and operator. Columns show ranks at the reference dose and off-center doses at rank ten.
  Each cell prints the macro joint-accuracy change; unavailable cells are gray. Black borders mark
  the three configurations summarized in Table 1.
- **Panel (b):** the same settings in the accuracy/fidelity plane. Green denotes a joint gain,
  orange an accuracy-only gain, gray no accuracy gain, and an `x` flags a truncation-rate change
  above five points. A broken y-axis gives the three rank-32 failures their own lower strip instead
  of flattening the rest of the plot.

The matrix uses an asymmetric diverging normalization so small positive joint changes remain
visible while large negative values saturate. Exact values are printed in every populated cell, so
the color clipping does not discard numerical information.

## Current paper structure

The included sections, in order, are:

1. Introduction
2. From language subspaces to interventions
3. How much translation variation is captured?
4. Language identity after ablation
5. Activation interventions and prompt controls (prompt pivots in subsection 5.5)
6. Conclusion
7. Required unnumbered Limitations section
8. References and appendices

Current display numbering:

- Figure 1: held-out and cross-corpus translation capture over depth;
- Figure 2: frozen versus retrained probe accuracy over depth;
- Figure 3: intervention grid matrix and accuracy/fidelity outcome plane;
- Table 1: three selected Qwen2.5 intervention configurations;
- Table 2: intervention-versus-prompt comparison on the common nine languages;
- Table 3: side-by-side Mean-SVD and DiffPCA construction algorithms;
- Table 4: supplementary translation-capture values;
- Table 5: supplementary prompt and translate-test controls.

## Data and generated assets

`paper/workshop/figures/make_rewrite_assets.py` regenerates all new figures and compact tables.
Important inputs include:

- `paper/workshop/numbers/b5_geometry.json`
- `paper/workshop/numbers/b6_probes.json`
- `paper/workshop/numbers/b9_prompt_control.json`
- `paper/workshop/numbers/zhao2025_mgsm_table1.json` (sourced published accuracies)
- `results/E8/promptctl_agg_*.csv` (per-language prompt marginals)
- `results/E9/joint_perlang_Qwen2.5-7B-Instruct.csv` (common-nine grid deltas)
- `results/E9/joint_pooled_Qwen2.5-7B-Instruct.csv`
- `results/E10/Qwen2.5-7B-Instruct/E10_probe_erasure_Qwen2.5-7B-Instruct.csv`
- `results/E10/Qwen3-8B/E10_probe_erasure_Qwen3-8B.csv`
- `results/E10/DeepSeek-R1-Distill-Qwen-7B/E10_probe_erasure_DeepSeek-R1-Distill-Qwen-7B.csv`

Generated outputs currently used by the paper:

- `paper/workshop/figures/fig_capture_rewrite.pdf`
- `paper/workshop/figures/fig_probe_depth_rewrite.pdf`
- `paper/workshop/figures/fig_grid_rewrite.pdf`
- `paper/workshop/figures/tab_grid_rewrite.tex`
- `paper/workshop/figures/tab_intervention_prompt_rewrite.tex` (main Table 2)
- `paper/workshop/numbers/intervention_prompt_comparison.json` (provenance and computed deltas)
- `paper/workshop/figures/tab_prompt_rewrite.tex` (appendix Table 4)
- `paper/workshop/figures/tab_trough_rewrite.tex`

The generator also leaves PNG previews beside the PDF figures for quick inspection.

## Build and verification

From the repository root:

```bash
.venv/bin/python paper/workshop/figures/make_rewrite_assets.py
cd paper/workshop
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

If the project virtual environment is unavailable, use a Python environment containing Matplotlib
and NumPy. The latest PDF build has 11 total pages: the main paper, conclusion, and start of the
required Limitations section fit through page 7; references and appendices follow. The workshop
budget recorded in `main.tex` is eight main-text pages, with references and appendices excluded.

The latest build passes the repository's ACL checker: 15 checks pass, none fail. Existing warnings
concern three abbreviated author-name entries (singh2025global, sun2024massive,
turner2023steering) and an unavailable `pdffonts` executable. No undefined references/citations or
overfull boxes. Figures are vector with embedded fonts. The latest paper was rendered for visual
QA, including the integrated table and appendix float placement. Re-run
`python3 .claude/skills/acl-paper/scripts/check_acl.py --build` and visually inspect the PDF after
any further material change. The ACL style files were not modified.

## Worktree state and precautions

- The original draft is recoverable from Git; `docs/workshop/rewrite_2026-09-07.md` records
  `a16b0cc` as the starting point.
- The current rewrite modifies most paper sections and `paper/references.bib` and adds generated
  rewrite assets. These changes belong to the user and must not be discarded.
- No commit was created during this chat.
- `tmp/` contains rendering and QA intermediates and is not part of the paper. Do not treat it as
  source material.
- Do not change `acl.sty` or `acl_natbib.bst`; they are vendored official style files.

## Remaining review targets

No known issue blocks submission, but the next session should continue the user's sentence-level
review. In particular:

- Read the abstract, introduction, and conclusion consecutively and remove any remaining repeated
  summary language.
- Check whether Figure 3's matrix and broken-axis panel remain comfortable at print size; retain
  the explicit grid structure even if typography or spacing is refined.
- Preserve the neutral tone around Zhao et al. Do not turn the tuned-estimand distinction into an
  accusation of undisclosed search or failed replication.
- Keep the probe claim scoped to linear decodability under the evaluated projections.
- Keep prompt/intervention comparisons descriptive because their output limits differ.
- Do not infer Qwen3 joint prompt metrics where per-response records are unavailable.
- The intervention grid is truncation-pressed for Telugu and Bengali; a matched-cap rerun would
  strengthen the claim but is not required for the current paper because the limitation is stated.

## Ready-to-paste prompt for the next account

> Continue revising the Multi-LLL 2026 workshop paper in this repository. First read
> `docs/workshop/CODEX_HANDOFF_2026-09-10.md`, then
> `docs/workshop/story_2026-09-05.md` and `docs/workshop/rewrite_2026-09-07.md`. Inspect the current
> dirty worktree without discarding any changes. The active source is `paper/workshop/main.tex` and
> the current artifact is `paper/workshop/main.pdf`. Preserve the narrative and scientific
> corrections recorded in those files, then continue from my newest feedback. Rebuild and visually
> inspect the PDF after edits.
