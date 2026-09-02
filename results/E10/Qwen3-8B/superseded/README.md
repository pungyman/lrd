# Superseded — the L20-anchored probe run (job 300223)

Job 300223 was launched with the trough anchor **L20**, taken from the committed Qwen3-8B headline
CSV that CLAUDE.md Correction #8 later showed to be pre-`enable_thinking`. The current-cache trough
is **L21** (`results/shared/trough_Qwen3-8B.json`, seeded by `bed5ae6`).

That is not a labelling error. `scripts/e10_probe_erasure.py` computes the `rank` and `dose` slices
**only at the anchor**, so those two ladders exist at L20 and at no other layer, and no amount of
re-reading recovers L21. It is also not a small difference: `alg1` frozen at rank 10, lam 1 is
**0.112 at L20** against **0.243 at L21** — a factor of two, though both sit far below
R1-Distill's 0.946, so the cross-model conclusion is unaffected either way.

This file is kept because it is what actually ran, and because its L20 ladders are the only ones we
have at that layer. It lives in this subdirectory rather than beside the live CSV so that
`paper/workshop/figures/make_figs_e10.py`, whose glob is one level deep, does not render two
conflicting figure sets for the same model tag.

The `layer` slice here is anchor-independent and should reproduce in the L21 run; the `acc_floor`
column will shift slightly, because the floor is measured at {first, trough, last} and the trough
moves.
