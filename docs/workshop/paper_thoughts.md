# Workshop paper — thoughts

**Written 2026-08-21.** Short, standing note. Supersedes nothing; the long salvage argument is
[`proposal_and_plan.md`](proposal_and_plan.md), the run plan is
[`tradeoff_grid.md`](tradeoff_grid.md), with the design choices defended in
[`design_rationale.md`](design_rationale.md) and the code notes in
[`implementation.md`](implementation.md).

## Claim

**Revised 2026-08-25, when the full E9 grid was read for the first time.** The claim used to be
that the intervention *trades* response fidelity for benchmark accuracy. The 37-arm sweep does not
support that, and the correct claim is stronger — see the next section for the numbers.

Causal intervention on a "language-specific subspace" — however the subspace is estimated
(Zhao Alg. 1, our DiffPCA) and however it is removed (orthogonal projection, LEACE, Wiener) —
**does not buy accuracy, and does not trade for it either: it degrades response fidelity and
accuracy together.** Where accuracy does move up, it moves because the model has switched to
answering in another language, and MGSM scores a number that cannot see the switch. The published
gain is a metric artifact.

## The shape of the evidence

Not "our best arm loses". The claim is about the **whole family** — 37 arms × 11 languages = 407
cells on Qwen2.5-7B, and **no dot dominates the reference dot** in any of them.

Two figures carry it, and they say different things.

`fig_tradeoff_grid` is the (fidelity, accuracy) cloud, one panel per language, six families over a
rank × λ grid with the layer band held at Zhao's schedule. It shows the **no-dominance** result.
What it does *not* show is a frontier, because there isn't one — that is the finding that killed
the old framing:

| what an arm does to both axes | arms (of 37) |
| --- | --- |
| spends fidelity, accuracy flat — **pays and gets nothing** | **17 (46%)** |
| loses fidelity *and* accuracy — **damage** | 13 (35%) |
| no-op on both | 5 (14%) |
| **trades** — accuracy up, fidelity down | **2 (5%)** |

Regress Δaccuracy on Δfidelity across all 407 cells and the slope is **+0.080 (r = +0.168)** —
*positive*, so the two fall together. A trade-off needs them to move in opposition. And more than
half the grid (53.8% of cells) never moves fidelity at all, with a median accuracy change of
−0.004: it simply does nothing.

The two arms that do land in the trade quadrant are worth naming, because of which two they are:
`alg1_proj` at rank 10, rungs 0.5 and 1.0 — **Zhao's published recipe and its half-dose
neighbour**. The published configuration is the one place in a 37-arm sweep where the advertised
effect appears at all, and it costs ~20 points of fidelity for ~2–3 points of accuracy.

`fig_dose_response` is the mechanism picture, and it is the one to lead with. Dose rung on x,
Δaccuracy and Δfidelity on y, one panel per family. In **all six families** both lines fall from
the lightest dose to the heaviest; in **none** does accuracy rise as fidelity is spent. A scatter
cannot show the absence of a frontier — absence has no shape — but a dose-response can.

## Contributions

1. **A joint metric** (correct AND answered in the asked language) that makes the substitution
   visible, and the argument that it should be the default in multilingual evaluation. Computed on
   the grid: **34 of 37 arms lose on it**, from −0.002 to −0.570. Of the three that do not, only
   one has a CI excluding zero, and it is the near-no-op discussed under the falsifier below.
2. **A family-level result, not an arm-level one**: 2 estimators × 3 operators × a rank × λ grid,
   so no reviewer can say we picked the wrong recipe or the wrong strength. The layer band stays
   at theirs — one fewer degree of freedom to be accused of exploiting.
3. **The prompt-level deflation**: "answer in English" is free, needs no representation claim,
   and is the baseline any accuracy gain must beat. Renumbered 2026-08-31 on job 297712 (all 11
   languages, 1024-token cap), macro-mean over `en_cot`'s ten languages: `en_cot` is **+0.018
   accuracy [+0.002, +0.034] for −0.590 fidelity**, joint −0.370, against the best intervention's
   +0.028 for −0.212 on that same ten-language basis. The two accuracy gains are indistinguishable —
   the earlier +0.040, which had the prompt beating the intervention outright, was the 2026-08-24
   pilot that Correction #5 rules out, and must not be quoted again.

   The deflation survives as something better, a mechanism rather than a scoreboard. The
   `*_nativecue` arms flip the answer cue with the pivot exemplars held fixed, and recover
   **+0.022** accuracy under *both* pivots ([+0.007, +0.037] en, [+0.009, +0.035] zh) at −0.406 /
   −0.262 fidelity, while pivot exemplars with a native cue buy nothing (−0.004 [−0.021, +0.012],
   no language significant). The gain *is* the substitution, and the prompt demonstrates it without
   touching a weight — which is the deflation the paper actually wants, since it makes the same
   point as contribution 1 with no subspace in the argument. Caveat to carry: `en_cot`'s two
   significant gains are `es` +0.064 (clean) and `te` +0.060 (18-point truncation gap — do not lean
   on it); the older "only German survives clean" is a superseded-run number.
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
