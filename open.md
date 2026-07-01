# Open questions

Design decisions (n, models, dataset, split, sampling) are now recorded in
[docs/experiments/decisions.md](docs/experiments/decisions.md). Quick status:

- how many prompts / minimum n? -> **n = 512** for real runs (floor 150, smoke 32). [D3]
- L = 11 fixed; rank = L - 1 = 10. [D2]
- train/test split -> **50/50 on problems**, seeded. [D5]
- quality / diversity of samples -> **stratify by (level x type), seeded** (not first-n). [D4]
- which models for inference? -> **local ladder** Qwen2.5 {1.5B,3B,7B} + Qwen3 {1.7B,4B,8B}
  (<=8B fits 26GB MPS); 14B-32B + Gemma/Llama + reasoning models go on a **remote GPU**. [D7]
- math dataset -> **keep for now**; watch Phase-3 accuracy floor effects (maybe add MGSM). [D1]

Still open / action items:
- implement the stratified sampler + persist chosen indices with the cache. [D4]
- secure a remote GPU before the 14B-32B / reasoning-model tier. [D7]
- Qwen3 thinking vs non-thinking: which tokens do we extract activations from? [decisions.md]
- `none` vs `alg1` are redundant as E3/E4 candidates — decide whether to prune. See below.

## `none` vs `alg1`: redundant candidate subspaces (revisit)

In E3 the `none` and `alg1` rows are bit-identical to 4 sig figs (`rho` = 0.3640 @ 7B,
0.5344 @ 1.5B, layer 14). They are *different constructions* but produce almost the same
subspace at **every** rank tested (10/9/7/5/3):

- `none` = plain PCA of mean-centered language means (top-r left sing. vecs of `W - wc·1^T`).
- `alg1` = paper Algorithm 1: same centered SVD, then a pseudo-inverse-refined anchor
  `wc_new` and a re-deflation before the final SVD (`subspace.build_language_subspace`).

Measured `projector_distance(alg1, none)` ≈ **2.5e-3** (real, not float noise — same in
float64), i.e. the anchor refinement is ~a no-op for the *subspace*. So `rho` (basis-invariant)
is identical at reported precision. The refinement only changes the **anchor vector** `M_a`
(the translation origin), which E3's subspace metric ignores but E1/E2 steering/swap use — that
is why they coincide here but not there.

Why it's currently kept (don't delete blindly):
1. The two identical rows *are* the numerical confirmation of the "PCA unification" (H4:
   Algorithm 1 ≡ centered-mean PCA at the subspace level). `none` is the falsifiable control.
2. Pruning touches `CANDIDATE_NAMES` → E3 **and** E4 (pairwise projector matrix),
   `tests/test_candidates.py`, the notebook color map, the docs' population×centering grid,
   and needs both models re-run.

Decision for later — pick one:
- (a) keep in code, collapse to one row in the E3 table with a note (leanest display, keeps the
  cross-check);
- (b) drop `none` from `CANDIDATE_NAMES` entirely (leanest set, loses the unification check);
- (c) leave as-is (identical rows are the intended confirmation).

//

- the prompt tokens vs. generated tokens intervention detail
- subspace.py: algo 1 implementation, line 24, and also, line 10
