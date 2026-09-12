# Rewrite brief for a new Astra session

Date: 11 September 2026  
Workspace: `/Users/shaanilpunglia/Projects/LRD`  
Submission source: `/Users/shaanilpunglia/Projects/LRD/paper/workshop/main.tex`

This document consolidates a review of the current manuscript and the user's subsequent
editorial priorities. It is a brief for revising the paper, not a request to run experiments
or create a presentation. The paper itself was not edited while preparing this brief.

## 1. Task, constraints, and precedence

Revise the current workshop manuscript into a coherent, constructive, scientifically precise
paper with a clear contribution worth discussing at a workshop. Complete the rewrite, rebuild
the PDF, and verify the result. Use judgment to integrate the recommendations; do not turn the
paper into a checklist of reviewer objections.

The user has explicitly stated that **no further experiments are possible**. Only rewriting,
positioning, and presentation can change. Do not launch model inference, rerun benchmarks,
train probes, expand sweeps, or make completion depend on new empirical evidence. Existing
results may be inspected, and existing figures/tables may be reformatted or regenerated from
their saved inputs. No new empirical analysis is required by this brief. If a desired claim
cannot be supported by the existing evidence, narrow or remove the claim.

The user's latest additions are:

1. Strengthen the conclusion, potentially with future work.
2. Avoid unnecessarily tearing down Zhao et al.
3. Make the contribution compelling enough to deserve workshop presentation time.

These preferences and this brief update the older narrative instructions. In particular:

- Replace the older serial "geometry → erasure → utility" framing with distinct evaluation
  questions. Preserve the useful progression of experiments.
- Do not revive older descriptions of tuning as suspicious, gains as artifacts, or interventions
  as having no real-world utility.
- Future work is now welcome in the conclusion, as a focused research direction. The earlier
  preference against ending with a rerun checklist still applies.
- Preserve all existing uncommitted changes. Inspect the worktree before editing; do not reset
  or restore an earlier draft.
- Retain the selected title: **When More Correct Is Not More Multilingual: Evaluating
  Language-Subspace Interventions.**

Read this brief first, then the current manuscript and included sections. Consult these records
for implementation history and scientific corrections, resolving conflicts in favor of the
latest user instructions and this brief:

- [Previous handoff](/Users/shaanilpunglia/Projects/LRD/docs/workshop/CODEX_HANDOFF_2026-09-10.md)
- [Scientific corrections](/Users/shaanilpunglia/Projects/LRD/docs/workshop/rewrite_2026-09-07.md)
- [Historical narrative](/Users/shaanilpunglia/Projects/LRD/docs/workshop/story_2026-09-05.md)

Neither historical prose nor this review overrides the experimental artifacts on numerical
questions. Use existing source data to resolve discrepancies. The historical long version is
not the submission and should not replace the current draft.

## 2. Overall assessment and central thesis

The draft has a credible workshop contribution. The strongest behavioral result is that
**evaluating correctness together with target-language output changes the preferred intervention**.
The frozen-versus-retrained probe contrast provides a complementary methodological result:
substantial geometric capture and disruption of an existing readout can coexist with surviving
linear language decodability.

The rank-one positive result is an asset. It supports a constructive discussion about which
intervention succeeds under which objective. Do not explain it away or turn the paper into a
blanket negative verdict on language-subspace interventions.

Suggested central thesis, adaptable rather than mandatory wording:

> Language-associated geometry, surviving language decodability, and behavioral benefit require
> separate evaluation. In our Qwen2.5 intervention sweep, evaluating correctness together with
> target-language output changes the preferred configuration: the accuracy winner reduces joint
> accuracy, while a rank-one edit yields a modest joint gain.

The contribution should be an empirical evaluation of a motivated intervention family, with a
practical implication for how its success is measured. Avoid presenting DiffPCA or the conjunction
of two success criteria as a major algorithmic invention.

## 3. Reframe the three evaluation questions

The introduction currently claims to break an implication from geometry to erasure and then from
erasure to utility. The experiments do not establish erasure and subsequently test whether it
produces utility. They separately test local projection and generation interventions. Complete
erasure is also not necessary for a useful intervention.

Use three related questions:

1. **Geometry:** What translation-associated variation does the estimated span capture?
2. **Containment under projection:** What linearly decodable language information survives full
   orthogonal removal of that span?
3. **Behavior:** What happens to numerical correctness and target-language output under the
   evaluated generation edits?

Suggested introduction wording:

> We evaluate three distinct properties of language-subspace interventions: the variation they
> capture, the language information that survives their removal, and their effect on correctness
> in the target language.

Make the local-probe versus generation distinction explicit. Surviving decodability after a
single-layer cached-activation edit does not characterize every later state of an intervened
generation run, nor establish what information the model actually uses.

Primary targets:

- [Abstract](/Users/shaanilpunglia/Projects/LRD/paper/workshop/sections/abstract.tex)
- [Introduction](/Users/shaanilpunglia/Projects/LRD/paper/workshop/sections/introduction.tex)
- [Probes](/Users/shaanilpunglia/Projects/LRD/paper/workshop/sections/probes.tex)
- [Conclusion](/Users/shaanilpunglia/Projects/LRD/paper/workshop/sections/conclusion.tex)

## 4. Make the relationship to prior work constructive and precise

Zhao et al. supply the motivating hypothesis, an actionable intervention, and released code.
They already report response-language fidelity and acknowledge accuracy–fidelity trade-offs.
The present paper should explicitly credit those facts. Its contribution is the joint
response-level evaluation, the comparison of configurations under that objective, and the
diagnostic of surviving language decodability.

Suggested bridge:

> Building on Zhao et al.'s intervention framework and their analysis of language fidelity, we
> examine how geometric capture relates to surviving language decodability and how evaluating
> correctness jointly with target-language output changes the preferred intervention.

The conceptual distinction between containment and disentanglement also has prior work. Credit
Naowarat et al.; identify the present contribution as the concrete multilingual investigation and
its connection to behavioral evaluation.

Section 5.2 needs particular care. The inspected analyzer selects a coefficient pair per language
using a composite objective. That observation does not establish that every published result
was generated by that inspected revision. The current "The resulting aggregate is therefore…"
formulation is stronger than the caveat in the appendix.

Suggested replacement:

> The inspected analyzer produces language-wise tuned aggregates under a composite objective.
> Our experiments evaluate a fixed set of intervention configurations across languages, asking
> how their outcomes depend on the evaluation criterion.

Here "fixed" means a prespecified configuration procedure. Energy calibration can still yield
different coefficient magnitudes across languages. Do not imply every configuration uses one
identical coefficient pair for all languages.

Move most analyzer and reproduction discussion to the appendix, with a precise code revision
reference if recoverable from existing records. Consider a neutral subsection title such as
"Relationship to the published intervention." Do not imply undisclosed tuning, misconduct,
failed replication, or that the present fidelity losses explain Zhao's published gains. The
published Qwen2.5 row reports improvements in both accuracy and fidelity.

Sources checked during the review:

- [Zhao et al., camera-ready paper](https://arxiv.org/html/2505.15257v2), including the fidelity
  discussion in Appendix A and implementation details in Appendix F.
- [Naowarat et al., concept-representation framework](https://aclanthology.org/2026.conll-main.34/).

## 5. Define target language without implying an unissued instruction

The benchmark uses native demonstrations and a localized answer cue. The prompt controls replace
those cues with English or Chinese. The inspected prompt builder does not add an explicit
instruction requiring an answer in the original language, and the chat wrapper uses no system
override.

Output in the pivot language therefore need not violate an explicit user instruction. Define the
evaluation convention once:

> We treat the original problem language as the target output language, including when
> experimental prompt cues favor another language.

Use "target-language output" or "preserving the problem language" in empirical claims. Reserve
"requested language" for the motivating application in which a user actually requests that form
of assistance. The usefulness argument remains valid as a stated application objective.

Explain why joint accuracy adds information: separate averages of correctness and fidelity do
not identify how many individual responses satisfy both. Joint accuracy is that conjunction,
not the product of the two marginal averages. It is a task-specific success measure, not a
complete measure of multilingual ability, explanation quality, or all user preferences.

Relevant implementation:

- [Prompt construction](/Users/shaanilpunglia/Projects/LRD/src/prompts.py)
- [Chat wrapper](/Users/shaanilpunglia/Projects/LRD/src/corpus.py)
- [Prompt-control conditions](/Users/shaanilpunglia/Projects/LRD/scripts/e8_prompt_control.py)

## 6. Scope prompt comparisons and causal language

Replace claims that accuracy improves "by nudging" the model toward English with claims that
accuracy gains **accompany** response-language changes. The experiments do not establish that
language switching mediates the accuracy gain. Similar gain sizes also do not establish a shared
mechanism between prompting and activation edits.

Suggested summary:

> Modest accuracy gains can accompany substantial changes in response language under both
> activation edits and prompt pivots.

Keep prompt comparisons descriptive. Remove direct rankings such as "gains slightly more accuracy
than our grid winner" when protocols have different generation budgets. Their within-protocol
changes are useful context, but the table is not a controlled comparison of method superiority.

Translate-test uses existing benchmark translations. Present it as a reference condition under
changed input language, not an upper bound, an evaluated translation service, or a measure of a
complete multilingual assistance pipeline. Generated trace language does not establish the
language of internal computation.

The native-cue contrasts already in the appendix may inform the explanation if useful. They are
not a request for another experiment or for overstating what the existing contrasts identify.

## 7. Put interpretation-defining scope in the main text

Add a compact protocol paragraph or small scope table, using existing information:

- Principal models: Qwen2.5-7B-Instruct, Qwen3-8B, and DeepSeek-R1-Distill-Qwen-7B; all are Qwen-based.
- Complete 37-setting generation grid: Qwen2.5 only.
- Generation edits: every prompt token during prefill; edit hooks are removed before decoding.
- Probes: zero-shot final-prompt-token MGSM activations, with a local edit; generation uses eight shots.
- Grid output budget: 512 tokens. Baseline truncation is 78.8% in Telugu and 36.8% in Bengali.
- Prompt budgets differ: Qwen2.5 uses 1,024 tokens, and Qwen3/R1-Distill use 16,384 tokens.
- Qwen3 representation/probe analysis uses non-thinking mode; prompt analysis includes both modes.

Do not repeat all qualifications after each finding. But token truncation is too substantial to
appear only after readers have interpreted the lower-resource findings. Qualify conclusions as
being under the evaluated protocol or generation budget. A small change in truncation relative to
baseline does not remove high truncation shared by both conditions.

The six-model supplement uses a different intervention collection and is not an independent
replication of the complete grid.

## 8. Preserve the positive result and avoid unsupported rank interpretations

Report the rank-one joint gain directly and positively. Retain its uncertainty and the existing
limitations: it was selected on the evaluated benchmark, without independent confirmation;
bootstrap inference is approximate and the adjusted p-value is near the threshold. These limits
do not license dismissing the result as noise. In particular, variation among different rank-one
edits is not repeated null-run variability.

Rank varies at fixed reference coefficients, so changing rank also changes edit magnitude.
Better performance at rank one does not establish that the useful mechanism is intrinsically
one-dimensional. Replace "Rank tests whether the useful signal is concentrated or distributed"
with a narrower description:

> Rank varies the dimensionality of the edited span; its behavioral effect also depends on the
> resulting edit magnitude.

The grid is an unbalanced set of rank and dose slices, with fixed layer bands and a fixed ratio
between their coefficients. Dose is defined relative to each construction–operator's own
reference energy. Avoid exhaustive-search claims or treating the proportion of positive cells
as a general probability of success for arbitrary interventions.

Label 95% intervals as pointwise if they are unadjusted. Distinguish those intervals from the
Holm-adjusted p-values. Clarify the correction family without turning the results into a
statistical bookkeeping section. No new statistical computation is requested.

## 9. Make the paper worth discussing at a workshop

Presentation worthiness is a useful editorial test, not a guarantee of acceptance. A memorable
talk cannot substitute for a sound contribution, and a careful bounded result can be worth
presenting without a new state-of-the-art method. The aim here is a concrete finding that changes
how attendees interpret or evaluate interventions they may themselves use.

Build an audience-facing narrative from existing evidence:

1. **Motivation:** An activation edit can change both whether a solution is correct and the
   language in which it is delivered.
2. **Representation finding:** Two plausible subspace constructions show similar depth profiles,
   yet a retrained probe still recovers language after full projection.
3. **Behavioral finding:** The accuracy winner loses joint accuracy; a different, rank-one
   configuration improves it.
4. **Implication:** Evaluate the representation claim and the application outcome separately,
   and measure correctness and target-language output on the same response.

The main memorable numerical contrast is +2.95 accuracy / −8.80 joint for the accuracy winner,
versus +1.60 joint for the rank-one configuration, all on the eleven-language grid. Figure 2
provides the memorable diagnostic contrast between frozen and retrained probes. These should
anchor the story. Geometry motivates the comparison; the prompt analysis provides supporting
behavioral context rather than a competing main story.

Shorten the introduction's literature tour. Compress related representation work, reduce the MoE
routing discussion to brief context, and state the concrete findings earlier. Preserve the
geometry → probe → behavior reading order if it remains clear, but signal the destination in
the introduction. Do not spend most of the introduction setting up a disagreement with Zhao.

Give every main figure one immediately intelligible purpose. Improve captions and labels so a
reader can identify the finding without hunting through settings or internal experiment names.
Do not manufacture a motivating example or imply an illustrative output is an observed case.
No slide deck is requested in this task.

## 10. Strengthen the conclusion with focused future work

The conclusion should do three things: state what was learned, explain the practical implication,
and open one or two research directions that follow from it. Avoid another full section-by-section
summary and avoid ending with limitations or a list of experiments needed to finish the paper.

Suitable future directions include evaluating intervention selection under an explicit
target-language objective, and investigating which surviving language features are used during
generation rather than merely decodable. These are future research questions, not accomplishments
of this paper or requirements for the present revision.

Possible conclusion, to refine against the final manuscript:

> Language-subspace interventions connect a representational hypothesis to a behavioral goal,
> but each requires its own evidence. Across three Qwen-based models, two estimators show similar
> translation-capture profiles, while full local projection leaves language identity readily
> linearly decodable. In the Qwen2.5 sweep, the strongest accuracy gain reduces correctness in the
> target language, while a rank-one edit improves joint accuracy. Thus, the evaluation objective
> changes the preferred intervention. These findings motivate future work on selecting edits
> that preserve target-language output while improving correctness, and on identifying which
> surviving language features actually influence generation. Progress should be judged by both
> the representational claim an intervention supports and the response it delivers.

This is a starting point, not text to paste mechanically. Keep the final conclusion proportionate
to the paper and preserve the end-of-body LaTeX label.

## 11. Specific technical and presentation edits

| Location | Edit |
|---|---|
| Abstract | Replace "without containing language identity" with wording that says the span does not contain **all** linearly decodable language information. It can still contain language information. |
| Geometry | Similar capture-versus-depth curves do not establish matching subspace directions. Replace "find the same part of the network" with "show similar depth-dependent capture profiles." |
| DiffPCA | Preserve its actual objective: centered PCA on unit-normalized within-problem residuals. It is not the exact optimizer of held-out pairwise capture. |
| Activation-PCA | Keep it a structured high-variance control, not a proven content-only subspace. |
| Probe strength sweep | For 0 ≤ λ < 1, I − λUUᵀ is invertible, so linear separability is preserved in principle. Full projection at λ = 1 carries the substantive containment test. This is an interpretive clarification, not a new experiment. |
| Probe conclusion | Near-perfect retrained accuracy shows surviving linear decodability; it does not quantify all information remaining or its causal use. |
| Table 2 | Add the already available grid ΔJ alongside grid ΔA, or redesign the comparison so intervention columns do not visually privilege accuracy while prompt columns expose all metrics. Grid ΔF is also available. Do not invent missing joint scores. |
| Figure 3 | Retain the explicit configuration matrix. Clarify that positive colors indicate point estimates, not necessarily significant gains. Enlarge small labels if feasible, and keep dose/rank distinctions clear. |
| Table 1 | Clarify percentage versus percentage-point units and uncertainty conventions. Preserve the observed rank-one success. |
| Appendix | Name the language detector/package, document existing probe hyperparameters, and identify the inspected analyzer revision where available. Recover these from existing code or records; do not guess. |

Do not turn all the qualifications above into main-text caveats. Put each where it resolves the
relevant ambiguity with the least disruption to the argument.

## 12. Numerical and terminology safeguards

The following reproduce existing draft/artifact values; they are not new computations. Check
the underlying files if editing tables or prose.

**Qwen2.5 grid, eleven-language basis:**

| Configuration | Accuracy | Fidelity | Joint accuracy |
|---|---:|---:|---:|
| No intervention, absolute % | 62.80 | 99.82 | 62.62 |
| Mean-SVD orthogonal, rank 10, half dose, Δ points | +2.95 | −19.24 | −8.80 |
| Mean-SVD orthogonal, rank 10, reference, Δ points | +2.00 | −22.33 | −12.51 |
| Mean-SVD orthogonal, rank 1, reference, Δ points | +1.67 | −0.51 | +1.60 |

- Accuracy-winner 95% interval: +1.53 to +4.36 points.
- Rank-one joint 95% interval: +0.44 to +2.76 points; adjusted p = 0.045.
- All three positive macro joint changes occur at rank one; one survives the stated correction.
- None of the lower-resource pooled accuracy or joint gains survives the stated correction.

**Main prompt comparison, common nine-language basis:** exclude both English and Chinese.
Keep the grid configuration selected on all eleven languages fixed; do not reselect it on nine.
On this basis its deltas are +3.02 accuracy, −23.51 fidelity, and −11.33 joint points.
These intentionally differ from Table 1. Qwen2.5's Chinese prompt pivot is +3.42 accuracy and
−58.22 joint points on the same nine-language basis, under its own protocol and baseline.

The supplementary English-pivot table uses ten non-English languages. Do not silently mix these
averaging sets. Qwen3 prompt joint scores are unavailable; its published comparison row is thinking
mode, with no published non-thinking counterpart in the cited table.

Preserve reader-facing names: Mean-SVD (`\AlgOne`), DiffPCA, Activation-PCA. Keep internal result
identifiers unchanged. Define dose as an edit-energy target rather than a coefficient multiplier.

Useful existing sources:

- [Main asset generator](/Users/shaanilpunglia/Projects/LRD/paper/workshop/figures/make_rewrite_assets.py)
- [Comparison values and provenance](/Users/shaanilpunglia/Projects/LRD/paper/workshop/numbers/intervention_prompt_comparison.json)
- [Grid summaries](/Users/shaanilpunglia/Projects/LRD/paper/workshop/numbers/b8_grid.json)
- [Probe summaries](/Users/shaanilpunglia/Projects/LRD/paper/workshop/numbers/b6_probes.json)
- [Probe implementation](/Users/shaanilpunglia/Projects/LRD/scripts/e10_probe_erasure.py)
- [Scoring and uncertainty](/Users/shaanilpunglia/Projects/LRD/scripts/e8_joint_metric.py)

Historical generated commentary can contain interpretations superseded by the scientific
corrections, especially the suggestion that dispersion among rank-one edits is a noise floor.
Use numerical artifacts as evidence; do not inherit such commentary as an instruction.

## 13. Completion and verification

Work in the current submission sources. Do not modify the vendored ACL style files. Read and
apply the repository's [ACL paper skill](/Users/shaanilpunglia/Projects/LRD/.claude/skills/acl-paper/SKILL.md)
when editing and building. Current local submission instructions record an eight-page body
budget. Preserve `\label{end:body}` as the last line of the conclusion and measure the final
body length; do not rely on historical README page counts.

Recommended workflow:

1. Inspect the worktree and current sources; preserve the user's changes.
2. Revise the abstract, introduction, and conclusion together around the same bounded thesis.
3. Integrate the methods/results changes, including fair prior-work attribution and target-language
   definitions. Keep findings prominent and scope concise.
4. Adjust figures/tables only using existing inputs; regenerate any affected assets through their
   source generator rather than leaving generated files inconsistent.
5. Rebuild the paper, check citations/references and layout, and inspect the rendered PDF.
6. Report the substantive changes, validation results, and any actual unresolved inconsistency.

Build from `/Users/shaanilpunglia/Projects/LRD/paper/workshop`:

```bash
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

Run the repository checker from `/Users/shaanilpunglia/Projects/LRD`:

```bash
python3 .claude/skills/acl-paper/scripts/check_acl.py --build
```

The finished manuscript should let a reader answer: what the intervention family is, what the
three evaluations establish, why joint scoring changes the choice, what the positive result is,
and which future research direction follows. Its conclusion should not claim universal failure,
a demonstrated shared mechanism with prompting, or erased language identity.

## 14. Ready-to-paste prompt for the new session

> Please revise the workshop paper in `/Users/shaanilpunglia/Projects/LRD` using
> `/Users/shaanilpunglia/Projects/LRD/docs/workshop/REWRITE_BRIEF_2026-09-11.md` as the current
> rewrite brief. Read that file first, then the current submission at
> `/Users/shaanilpunglia/Projects/LRD/paper/workshop/main.tex` and its included sections. This
> brief updates earlier narrative instructions where they conflict. No further experiments
> are possible: improve the writing, positioning, and presentation using existing evidence
> only. Make the paper constructive toward Zhao et al., give it a clear contribution worth
> presenting at a workshop, and strengthen the conclusion with focused future research
> directions. Preserve the title, existing results, positive rank-one finding, and uncommitted
> work. Use editorial judgment to produce an integrated rewrite, then rebuild the PDF and
> perform the repository's ACL and visual checks. Please carry out the revision, rather than
> returning another plan or asking whether to begin.
