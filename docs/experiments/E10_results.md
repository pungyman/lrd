# E10 — read-out: the subspace displaces language, it does not erase it

**Job 298249, `COMPLETED rc=0`, 17h24m on `cn41-l40`, read out 2026-08-31.** Design and the
rules for what counts as a result: [`E10_probe_erasure.md`](E10_probe_erasure.md). The single
artifact is `results/E10/Qwen2.5-7B-Instruct/E10_probe_erasure_Qwen2.5-7B-Instruct.csv`
(226 rows, 17.6 kB, no nulls), columns `layer, subspace, rank, lam, probe_kind, acc, acc_floor,
floor_measured, acc_over_floor, model_tag, trough_layer`. Figures:
`paper/workshop/figures/E10/fig_e10_{layer,rank,dose}_Qwen2.5-7B-Instruct.{png,pdf}`.

**The short version.** On its own terms the experiment answers its question and answers it
cleanly: language is *displaced*, not erased. But two properties of the run — a control that
fails to discriminate, and a probe pinned at ceiling — mean it does **not** yet license the
phrase "language-specific subspace" that beat 3 of the paper needs. Both are fixable, and
neither requires re-running the 17 hours. Details under *What this does not support*.

## What actually ran

Three slices, not a factorial, exactly as designed. A layer sweep at rank 10 / λ=1 across all 28
layers for `alg1` and `diffpca`; a rank ladder at the trough (L18, λ=1) over {1,2,3,5,10} for
`alg1` — capped at L−1=10 by construction — and over {1,2,3,5,10,20,50,100} for `diffpca`,
`random` and `pooled`; and a λ ladder at the trough over {0,0.25,0.5,0.75,1.0}. `clean` carries
one `retrained` row per layer and no `frozen` row, which is right: on unedited activations the
two probes are the same object.

`leace` and `wiener` are **absent**, as the design requires — the subspace column holds exactly
`{alg1, clean, diffpca, pooled, random}`. Nothing ran that was not designed.

Three things the design asked for are missing from the artifact, and one of them matters:

- **Per-language accuracy was never emitted.** The design's read-out section asks for it in as
  many words — "low-resource languages need not behave like the pool" — but there is no language
  column, no second file, and no per-language write in `scripts/e10_probe_erasure.py`. Everything
  below is pooled over all 11 languages. Given that `te` and `sw` are where every other result in
  this project diverges, this is the gap worth closing first.
- **`random` and `pooled` exist only at L18.** The layer sweep ran the two real operators and no
  controls, so every layer except the trough is uncontrolled — including L27, which is the layer
  the late-decodability question is asked at.
- **No dispersion.** The five folds are averaged into a point estimate with no standard deviation
  retained, so no single cell can be given an interval.

## The floor

Measured by label permutation at three layers, deliberately, because under permuted labels the
probe fits noise and the value does not move: **L0 0.093236, L18 0.086109, L27 0.090909**. The
remaining 25 layers inherit the mean of those three, 0.090085, flagged `floor_measured=False` —
so any row not at L0/L18/L27 is being read against an interpolation, not a measurement.

It lands where expected. Analytic chance for 11 languages is 1/11 = 0.090909; the three measured
values bracket it, and L27's is that number to six decimals. The pooled mean sits 0.9% below it.
Reading against the measured floor rather than 1/11 changes no conclusion here, but the trough's
floor is the lowest of the three, so using 1/11 everywhere would have slightly *understated* every
effect at L18.

## Clean decodability — and the first problem

Clean probe accuracy is **1.0000 at L18 and 1.0000 at L27**. It is also 1.0000 at all 26 other
layers, including layer 0.

That last fact is the tell. Layer 0 is essentially the token embedding, and a probe that separates
11 languages perfectly there is reading script and vocabulary identity, not any distributed
"language representation" the residual stream has built. Six of the eleven languages (bn, ja, ru,
te, th, zh) do not share a script with the others at all. The probe task, as posed, is close to
trivial.

## The headline — L18, rank 10, λ=1

Floor 0.086109 (measured), clean 1.0000.

| subspace | frozen | retrained | gap (retr − froz) | frozen − floor |
|---|---|---|---|---|
| `alg1` | 0.3575 | 1.0000 | **0.6425** | 0.2713 |
| `diffpca` | 0.4407 | 1.0000 | **0.5593** | 0.3546 |
| `pooled` | 0.3640 | 1.0000 | **0.6360** | 0.2779 |
| `random` | 1.0000 | 1.0000 | 0.0000 | 0.9139 |

**This is displacement, not erasure, and it is not close.** At λ=1 the projection zeroes the
in-subspace component exactly, so anything the retrained probe recovers is provably from outside
the subspace — and it recovers *everything*, 1.0000, while the frozen probe trained on clean
activations falls to 0.3575. Removing the rank-10 `alg1` subspace moves the activations far off
the clean decision boundary without removing the information: a fresh linear probe reads language
off the remainder perfectly. Both arms sit far above the 0.0861 floor, so neither is at chance,
and the "both at floor = erased" branch of the design is not what happened.

`random` is the control that works. A random rank-10 projection leaves the frozen probe at exactly
1.0000 — the collapse under `alg1` and `diffpca` is a real property of those subspaces and not an
artifact of deleting ten dimensions from a 3584-dimensional space.

## L27 — does language come back near the head

Floor 0.090909 (measured), clean 1.0000.

| subspace | frozen | retrained | gap |
|---|---|---|---|
| `alg1` | 0.6793 | 0.9993 | 0.3200 |
| `diffpca` | 0.5960 | 0.9993 | 0.4033 |

`random` and `pooled` **were not run at this layer**, so this table has no control and should be
quoted with that attached.

Directionally the answer is yes: frozen recovers from 0.3575 to 0.6793 for `alg1` and from 0.4407
to 0.5960 for `diffpca` between the trough and the head, which is the shape the design predicted —
output-language identity re-emerging near the head after a mid-layer edit. But the layer curve
behind those two endpoints is jumpy rather than smooth (`alg1` frozen: 0.0924 at L1, 0.8393 at
L15, 0.1687 at L21, 0.8898 at L26), and with no per-fold dispersion recorded there is no way to
say how much of that is signal. The endpoints support the claim; the curve does not yet support a
story about *where* along the stack it comes back.

## Rank ladder at the trough

The retrained probe is **1.0000 at every rank for every subspace**, including `diffpca` at rank
100. It cannot discriminate, so the informative arm is frozen:

| rank | `alg1` | `diffpca` | `pooled` | `random` |
|---|---|---|---|---|
| 1 | 0.9116 | 0.8178 | 0.9949 | 1.0000 |
| 2 | 0.4935 | 0.7862 | 0.9425 | 1.0000 |
| 3 | 0.5658 | 0.5291 | 0.8167 | 1.0000 |
| 5 | 0.6920 | 0.3665 | 0.5364 | 1.0000 |
| 10 | 0.3575 | 0.4407 | 0.3640 | 1.0000 |
| 20 | — | 0.4073 | 0.4276 | 1.0000 |
| 50 | — | 0.1825 | 0.2425 | 1.0000 |
| 100 | — | 0.1858 | 0.1818 | 1.0000 |

Against `random` at the same rank, every real operator is far below at every rank, and `random`
never moves at all — even at rank 100, where a hundred directions have been removed. Drop per
dimension removed at rank 10 is 0.0643 for `alg1`, 0.0559 for `diffpca`, 0.0636 for `pooled`, and
0.0000 for `random`; the per-dimension figure falls steadily as rank grows (`diffpca` 0.182 at
rank 1, 0.0081 at rank 100), so the first few directions carry most of the damage and the tail is
nearly free. Neither operator is monotone in rank — `alg1` rises from 0.4935 at rank 2 to 0.6920
at rank 5 before falling again — which is another place the missing fold dispersion is felt.

## λ ladder at the trough, rank 10

| λ | `alg1` | `diffpca` | `pooled` | `random` |
|---|---|---|---|---|
| 0.00 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| 0.25 | 0.9978 | 0.9982 | 0.9993 | 1.0000 |
| 0.50 | 0.7240 | 0.8175 | 0.8385 | 1.0000 |
| 0.75 | 0.5498 | 0.5295 | 0.4545 | 1.0000 |
| 1.00 | 0.3575 | 0.4407 | 0.3640 | 1.0000 |

(frozen; retrained is 1.0000 at every λ for every subspace.) λ=0 is a no-op and reads exactly
1.0000, which is the sanity check passing. The decline is strongly non-linear: a quarter of the
edit costs essentially nothing (0.9978), half costs a quarter of the accuracy, and the last
quarter is the most expensive step of the four. Whatever the frozen probe relies on survives
partial ablation nearly intact and gives way only as the projection approaches complete.

## What this does not support

Two things stand between this run and the sentence beat 3 wants to write.

**`pooled` does not discriminate.** The design named it as the control that would show the
language subspace is special — content directions, removed at the same rank, should hurt less.
They do not: `pooled` posts a gap of 0.6360 against `alg1`'s 0.6425, and across the rank ladder
the two track each other closely.

*This is not the struck caveat, and it must not be quoted as reinstating it.* The claim struck from
`paper_outline.md` on 2026-08-31 was that `pooled` sits **above** `alg1` on 17/28 layers in E3's
**rho** — an n=512 artifact that is 0/28 at n=7500. That strike stands and nothing here touches it;
these are different quantities (subspace capture there, frozen-probe damage here), and in the
direction the strike cares about E10 agrees, since `pooled` is *below* `alg1` on the headline cell.
The problem is not that `pooled` wins. It is that it loses by 0.0065 — a margin far too small for a
control whose job is to show that the language subspace is doing something a generic one cannot. On this evidence the frozen collapse is a property of removing
ten *structured, high-variance* directions, not of removing ten *language* directions. In fairness
to the operator, `pooled` here is a PCA over the pooled multilingual activations, and in a corpus
that is eleven translations of the same problems, language is plausibly the dominant axis of
variance — so `pooled` may be substantially a language subspace by another route rather than the
content-only foil the design assumed. Either reading leaves the same hole: as run, nothing here
separates `alg1` from a generic high-variance subspace.

**The probe is at ceiling.** `clean` is 1.0000 at all 28 layers and `retrained` is ≥0.9993 in all
127 of its cells. The "retrained recovers" half of the headline is therefore nearly tautological —
the probe cannot go below ceiling because the task is perfectly solvable from surface script — and
the entire gap is carried by the frozen arm. Displacement is still the right description of what
the numbers show, but the experiment as run cannot distinguish "the signal was displaced" from
"the task is too easy to be erased by removing ten directions".

The cheap fixes, in the order they would pay off: emit per-language accuracy from the existing
fits; run `random` and `pooled` across the layer sweep so L27 has controls; retain per-fold
dispersion; and consider a harder probe target — a language pair sharing a script, or a
script-matched subset — so the retrained arm has somewhere to fall. None of these needs the
17-hour job repeated; the first three are re-emissions of quantities the run already computed.

## Related

- [`E10_probe_erasure.md`](E10_probe_erasure.md) — the design, and why every reading is relative.
- [`E3_results.md`](E3_results.md) — the L18 trough this probes at.
- [`../workshop/paper_outline.md`](../workshop/paper_outline.md) — beat 3, which this feeds.
