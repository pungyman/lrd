# Trade-off grid — design rationale

**Written 2026-08-21.** Why the [trade-off grid](tradeoff_grid.md) is shaped the way it is. One
section per choice a reviewer (or supervisor) will question. Nothing here is a run instruction.

## Why the layer band is not swept

Fixed at Zhao's schedule (mid-layer ablate + high-layer re-inject) in every arm. It is *their*
design choice, and leaving it alone keeps the sweep on the two things we actually contest — how
the subspace is estimated, and how hard it is removed. It is also one fewer degree of freedom we
can be accused of exploiting to manufacture the negative result.

## Why λ is dose-calibrated, and per language

Zhao et al. publish a **global** fixed λ. **No per-language λ is available** from the paper or the
released code — what their tuning provides is a selection rule run against the benchmark itself.
So there is nothing to inherit per language, and inventing a λ_ℓ and attributing it to them would
be wrong.

Instead: take the centre = their global fixed λ, measure its **dose** (relative change in the
residual stream) per language, and calibrate the other rungs against it. Dose needs no generation,
so the solve is a cheap CPU pre-pass off the activation cache; `dose` is already a logged column in
the existing searchlogs.

### Why the centre is anchored and the rungs are absolute

An earlier draft of this section asked for two things that cannot both hold at the centre. `dose` is
quadratic in a uniform rescale — `dose(αλ) = α²·dose(λ)` — so "the λ hitting k × *that language's
own* centre dose" solves to `α = √k` identically, i.e. **one λ for every language**. That keeps the
published anchor but delivers no cross-language comparability at all: it is exactly what raw λ
already gives. Conversely, making every rung an absolute cross-language dose target does deliver
"the same *size* of edit in bn as in de", but then the centre is no longer Zhao's published number
in any language.

We keep the anchor and match doses around it (**hybrid**):

- the **centre** is their global λ verbatim in every language — the grid's anchor stays a number we
  did not choose;
- the **0.5 / 1.5 / 2.0 rungs** each target one absolute dose, the rung multiple of the
  cross-language anchor (the geometric mean, since dose is a ratio, over the 11 languages of the
  centre dose at rank L−1). λ genuinely varies per language there.

The cost, which belongs in the caption rather than a footnote: the centre deliberately sits off its
own rungs' absolute dose scale. And a cell whose rescale hits the `[0.3, 3.0]` α clamp did not reach
its target; it is recorded as `lambda_source=..._clamped` and ringed in the figure rather than drawn
as if it had.

Our own E6 per-language dev selections go on the plot as annotated extra dots, never as the
centre, so the grid's anchor stays a number we did not choose.

## Why Alg1 × Wiener has no rank axis

The same *kind* of reason as the rank-10 cap below, found in the code rather than on paper.
`operators.wiener_edit(sigma_g="means")` estimates the language covariance as `Σ_g = FFᵀ` with
`F = Δ/√L`, and `Δ` — the centered language means — is `(d, L)` by construction. The function never
reads its `rank` argument. So the mean-span Wiener edit is pinned at rank L−1, and asking it for
`r=1` returns the `r=10` edit.

Left in, those cells would have been two more identical generations per language, drawn as three
coincident dots that read as a *flat rank response* for that family — a finding manufactured by a
duplicate. `operators.family_cell_absent` refuses them, and the grid is 37 arms rather than 39.

Consequence for the caption, same shape as the rank-32 note below: the Alg1 × Wiener family
contributes one point on the rank axis, not three, so it is absent from any rank comparison rather
than reading as a plateau.

## Why Alg1 stops at rank 10

Algebraic, not budgetary: Alg1's span is built from the L = 11 language means, so it has at most
10 dimensions. `r=32` does not exist there. DiffPCA has no such cap and carries the extra cell.

Consequence for the figure caption: the rank-32 DiffPCA dots have no Alg1 twin. The estimator
cross is matched at ranks 1/4/10 and unmatched above, so a rank-32 dot reads as "DiffPCA with more
room", never as evidence about the estimator comparison.

## Why the cross and not the factorial

With the band fixed, the full rank × λ factorial is 84 arms rather than the 252 it would have been
— no longer absurd, and it would buy a filled surface instead of a cross for ~2.2× the GPU cost.
Default is the cross because the claim is about the *shape* of the cloud, which a cross already
establishes. If the factorial is wanted, decide before launching: bolting cells on afterwards
leaves a half-filled grid that reads as cherry-picking.

## Why Qwen2.5-7B is the grid model

Its A1 arms are the paper's sharpest trade (+2.4 pp accuracy at 41% in-language, joint −25.1 pp),
so the grid is anchored to the cell the reader is already looking at. Two costs against the 3B:
roughly 2× the GPU time, and Prajna cannot reach S3, so its 33.1 GB `n=7500` cache must be
re-extracted there (the 3B's is also local).

## Why no dev/test split

Every dot is scored on all 250 problems. We are not *selecting* a setting, so there is nothing to
overfit to — a selection rule could only pick a point already on the plot — and using the full set
rather than a half tightens every per-dot CI by √2. Evaluating the whole grid on one set makes the
"no point dominates" reading harder for us, not easier.

Limitations to state, not bury:

- Per-dot CIs are wide; no multiplicity correction is claimed at dot level.
- The pooled numbers in the main table remain the ones with problem-cluster bootstrap CIs.
- **E9's n=250 dots do not share an evaluation set with the A1 n=125 dots.** E9 panels carry their
  own clean reference on 250, and the two are never plotted on one axis unlabelled.

## Why items are never the thing we cut

Halving n back to 125 would re-import the split we just dropped and widen every CI. Languages and
λ rungs are the cheap cuts; items are not.

## Why the reasoning tier stays cut

Greedy-vs-sampled is a decode-regime confound that weakens any tier-bridge claim, and the tier
costs more than 8 pages can carry. Extra models are non-thinking only. Stated as a limitation.
