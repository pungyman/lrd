# Workshop paper — thoughts

**Written 2026-08-21.** Short, standing note. Supersedes nothing; the long salvage argument is
[`docs/workshop_proposal_and_plan.md`](workshop_proposal_and_plan.md), the run plan is
[`docs/experiments/E9_tradeoff_grid.md`](experiments/E9_tradeoff_grid.md), with the design
choices defended in [`E9_design_rationale.md`](experiments/E9_design_rationale.md).

## Claim

Causal intervention on a "language-specific subspace" — however the subspace is estimated
(Zhao Alg. 1, our DiffPCA) and however it is removed (orthogonal projection, LEACE, Wiener) —
**trades response fidelity for benchmark accuracy**. It does not buy accuracy. MGSM scores a
number and cannot see the trade, so the published gain is a metric artifact.

## The shape of the evidence

Not "our best arm loses". The claim is about the **whole family**: sweep the design space and
every point that gains accuracy sits left of the clean model on fidelity, and every point that
holds fidelity sits at or below it on accuracy. One figure carries this — per model, per
language, a dot plot in (fidelity, accuracy) with the untouched model as the reference dot and
six intervention families as six marker/colour classes, each spread over a small rank × λ grid
(the layer band is held at Zhao's schedule throughout). The paper's claim is the **shape of the
cloud**: no dot dominates the reference dot.

## Contributions

1. **A joint metric** (correct AND answered in the asked language) that makes the substitution
   visible, and the argument that it should be the default in multilingual evaluation.
2. **A family-level result, not an arm-level one**: 2 estimators × 3 operators × a rank × λ grid,
   so no reviewer can say we picked the wrong recipe or the wrong strength. The layer band stays
   at theirs — one fewer degree of freedom to be accused of exploiting.
3. **The prompt-level deflation**: "answer in English" is free, needs no representation claim,
   and is the baseline any accuracy gain must beat. Running now on Prajna (Qwen2.5-3B).
4. **A reproducibility note** on the reference implementation (λ selected on test; a layer-index
   permutation that applies the wrong layer's projector; hooks live during decode).

## What we do not claim

- Not that language information is absent from a low-rank subspace — only that removing it does
  not transfer reasoning across languages.
- Not that LEACE/Wiener are worse operators. They are *stronger* removers, which is exactly why
  they trade harder. The mechanism is the point, not a leaderboard.
- Not a causal-mediation claim. The oracle-patch ceiling and the DiD panel are supporting
  material (§7 of the long paper), not the headline.

## Falsifier, stated up front

A dot up-and-right of the reference dot — accuracy above clean *at* clean fidelity, on a
low-resource language, with overlapping-CI honesty — refutes the claim. gemma-2-2b is the one
model where this can happen, and it happens for a mundane reason: untouched, it already answers
low-resource prompts in English ~95% of the time, so the same knob runs backwards and *restores*
the target language. We report it as the mirror case, not as a counterexample.

## Register

Reporting, not advocacy. The interventions were ours to argue for — the original plan was an
operator-led win — and this is what the stricter metric did to it. Say that plainly once, then
stop.

## Venue

Multi-LLL 2026 (AACL-IJCNLP), evaluation angle: for anything learner-facing the response
language *is* the product. Deadline Sep 15 AoE. ARR is the fallback. Scope email still unsent.

## Open

- No dev/test split in the grid (deliberate — see the experiments doc). Must be stated as a
  limitation, not hidden.
- Decode engine provenance across models (open.md Q1) — settle before mixing new runs into the
  existing arms.
- Telugu exclusion may partly be a truncated-context artifact (open.md Q1.2).
