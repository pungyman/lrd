# E10 — does ablation erase language, or only move it?

**Written 2026-08-29, design only. Nothing run.** The step that licenses the phrase
"language-specific subspace" before any intervention is reported — see
[`docs/workshop/paper_outline.md`](../workshop/paper_outline.md) beat 3.

## Claim under test

A linear probe decodes language from mid-layer activations. Ablate the subspace and it should
stop. If it does, the subspace carried the language signal.

**That is not the experiment**, because removing a rank-10 subspace built to separate language
means will drop a linear probe whatever it contains. Every reading here is relative — to a random
subspace at the same rank, to `pooled` (content directions), and to the empirical label-permutation
floor rather than the analytic 1/11.

## The design that gives it teeth

Two probes on the same edited activations:

| probe | trained on | asks |
|---|---|---|
| **frozen** | clean | did the edit push activations off the clean decision boundary? |
| **retrained** | ablated | is language still linearly decodable *at all*? |

**The gap between them is the result.** Frozen collapses while retrained recovers = the signal was
displaced, not erased — language substitution, in representation space, and a far stronger claim
than a before/after bar. Frozen alone would overclaim erasure, so it is never reported alone.

## Operators — projection only

`alg1` vs `diffpca`, both by orthogonal projection. **LEACE and Wiener are excluded from the
comparison by design**: LEACE at λ=1 provably leaves no linear probe above chance, so including it
measures its construction rather than the subspace. If a ceiling line is wanted later it can be
drawn and labelled as one, never as a competitor.

## Axes

- **layer** — all of them. Headline at the trough (7B: L18), but ρ climbs again near the head as
  output-language identity re-emerges, so late-layer decodability after a mid-layer edit is the
  interesting case, not a nuisance.
- **rank** — {1, 2, 3, 5, 10, 20, 50, 100}, `alg1` capped at L−1 = 10. Report the drop *per
  dimension removed*, against the random control at the same rank.
- **λ** — {0, 0.25, 0.5, 0.75, 1.0}. At λ=1 projection zeroes the in-subspace component exactly,
  so any surviving decodability is provably from outside the subspace.
- **controls** — `random` and `pooled` at every (rank, λ) an arm uses.

## Corpora — one transfer, not two

Fit the **subspace** on MATH (n=7500, the existing cache). Train *and* evaluate the **probe** on
MGSM, with `leave_problems_out_probe` grouping by problem index — the parallel translations of one
problem share content, and a naive split memorizes problems rather than learning language. If the
probe also trained on MATH, subspace transfer and probe transfer would be confounded and the drop
could not be attributed.

Reuses the MGSM activation cache that E3 Version B builds
(`scripts/e3_mgsm_acts.py`), so it costs nothing extra once that exists.

## Cost — start cheap

**Cheap (do this first).** Edit and probe at the *same* layer: pure linear algebra on cached
activations. CPU, no GPU, no re-extraction. Answers every question above as posed.

About **1,265** multinomial fits — ~105 arm cells × 2 probes × 5 folds, plus clean per layer
and the floor at three layers. **5–11 h** expected. The floor is deliberately not measured at
every layer: under permuted labels the probe fits noise, so it is ~1/L wherever it is taken,
and measuring all 28 would have tripled the job for a flat line.

**Expensive (second experiment).** Edit at the band, run the model forward, probe *downstream* with
hooks. GPU. This is where "does language come back by layer 27" lives, and the cheap run sizes it.

## Read-out

Probe accuracy against the permutation floor, per (layer, subspace, rank, λ, probe-kind), plus
per-language accuracy — low-resource languages need not behave like the pool. The headline number
is the frozen−retrained gap at the trough, rank 10, λ=1.

## Code

`scripts/e10_probe_erasure.py` (three slices, not a factorial — the full cross is ~4,500 cells),
`scripts/prajna/e10_prajna.sbatch` (phase `probe`), figures in
`paper/workshop/figures/make_figs_e10.py`. **No GPU**: the edit is applied analytically at the
probed layer, so this is linear algebra plus multinomial fits over two cached activation sets.
Pinned to `l40` — off `dgx` and `a40` where the E9 and E3 work sit.

**Blocked on the MGSM activation cache**, which the E3 `mgsmacts` phase builds. That phase fits on
an L40 too (Qwen2.5-7B in bf16 is ~15 GB against 48 GB), so the whole E10 line can stay off `dgx`.

## Related

- [`docs/modules/probe.md`](../modules/probe.md) — the probe and its leakage controls.
- [`E6_planb_operators.md`](E6_planb_operators.md), [`leace_wiener_explainer.md`](leace_wiener_explainer.md)
  — why LEACE's chance-level guarantee is definitional.
- [`E3_results.md`](E3_results.md) — the trough this probes at.
