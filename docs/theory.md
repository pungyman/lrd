# Theory

This page explains the math behind `mlrs_clean`: what the **language subspace** is, how
Algorithm 1 builds it from activations, and what the probe / ablation / swap / control
experiments measure. Implementation lives in
[subspace.py](../src/mlrs_clean/subspace.py), [intervene.py](../src/mlrs_clean/intervene.py),
and [controls.py](../src/mlrs_clean/controls.py).

## Background

Zhao et al. observe that, in a multilingual LLM, the residual stream encodes two things that
can be partly disentangled: **what** is being reasoned about (content) and **which language**
it is being expressed in (language identity). They hypothesize that language identity lives
in a low-dimensional **language subspace** of the residual stream, and that projecting it out
("ablation") or replacing it ("swap") changes the surface language while largely preserving
the reasoning.

`mlrs_clean` reimplements that machinery against a parallel multilingual MATH corpus: the
same problems translated into \(L = 11\) languages (`bn, de, en, es, fr, ja, ru, sw, te, th, zh`),
so any activation difference at a fixed problem index is attributable to language, not content.

## The mean matrix \(W\)

For each language \(\ell\) we collect the model's final-token residual-stream vector at a
chosen layer for \(n\) parallel prompts, then average to a per-language **mean activation**
\(m_\ell \in \mathbb{R}^d\) (\(d = d_{\text{model}}\)). Stacking these as columns gives

\[
W = [\,m_1 \mid m_2 \mid \dots \mid m_L\,] \in \mathbb{R}^{d \times L}.
\]

This is exactly [`language_means`](modules/subspace.md): mean over the sample axis per
language, stacked column-wise. Because content is held fixed across the parallel prompts, the
spread of the columns of \(W\) is dominated by language.

## Algorithm 1 — the two-step SVD

The goal is an orthonormal basis \(M_s \in \mathbb{R}^{d \times r}\) (with `rank` \(r = L - 1\)
by default) whose span is the language subspace. A naive top-\(r\) SVD of the centered \(W\)
mixes the **shared centroid** (a content/anchor direction common to all languages) into the
basis. Algorithm 1 removes that anchor in a second pass. Implemented as
[`build_language_subspace`](modules/subspace.md):

1. **Anchor estimate.** \(w_c = \tfrac{1}{L} W \mathbf{1}\) — the mean of the language means
   (the common centroid).
2. **First SVD.** Center and decompose: \(W - w_c \mathbf{1}^\top = U S V^\top\). Take
   \(W_s = U_{:, :r}\) and \(\Gamma = V_{:, :r} S_{:r}\).
3. **Best-fit reconstruction.** \(\widehat{W} = w_c \mathbf{1}^\top + W_s \Gamma^\top\) —
   the rank-(\(r{+}1\)) reconstruction of the language means.
4. **Refine the anchor.** Recompute the anchor that the reconstruction implies via a
   pseudo-inverse: \(w_c' = (\widehat{W}^{+})^\top \mathbf{1}\), normalized so
   \(\lVert w_c' \rVert^2 = 1\)-ish (`wc_new /= (wc_new**2).sum()`).
5. **Deflate and re-SVD.** \(\widehat{W} - w_c' \mathbf{1}^\top = U_2 S_2 V_2^\top\); the
   **language subspace** is \(M_s = U_{2,\,:, :r}\).

The two-step refinement matters: it pins down the anchor \(w_c'\) self-consistently so the
returned \(M_s\) captures *between-language variation* rather than the dominant shared
centroid. The torch implementation is checked against a verbatim numpy reference
[`build_aligner`](modules/subspace.md) (ported from
`mlrs/src/main_multilingual_space.py`) to guard against drift.

> All of this runs on CPU in fp32 (`LINALG_DEVICE`) because `torch.linalg.svd` on MPS is
> unreliable. See [config](modules/config.md).

## The projector

Once you have \(M_s\), the orthogonal projector onto the language subspace is

\[
P = M_s M_s^\top \in \mathbb{R}^{d \times d},
\]

implemented as [`projector`](modules/subspace.md). \(P\) is invariant to the choice of basis
(any rotation of \(M_s\) within its span gives the same \(P\)), which makes it the right
object for comparing subspaces.

## Interventions

Given an activation \(h \in \mathbb{R}^{d}\) (or a batch), the two core edits live in
[intervene.py](../src/mlrs_clean/intervene.py):

- **Ablation** removes the language component:
  \[
  \text{ablate}(h) = h - (h M_s) M_s^\top = (I - P)\,h.
  \]
- **Swap** (paper Eq. 3') strips the source-language coordinates, then recenters from the
  source mean \(\mu_s\) to the target mean \(\mu_t\):
  \[
  \text{swap}(h) = \text{ablate}(h) - \mu_s + \alpha\,\mu_t.
  \]
  \(\alpha\) scales the injected target-language mean (1.0 = full swap).

These are applied in-flight via residual-stream forward hooks on the decoder blocks
([`interventions`](modules/intervene.md)), so they affect both the prompt pass and every
generation step.

## Controls — what would falsify "M_s encodes language"

A subspace that changes behavior is only meaningful relative to a null. [controls.py](../src/mlrs_clean/controls.py)
provides three baselines (see [controls](modules/controls.md)):

- **Haar-random subspace** — a generic rank-\(r\) direction set with no language structure.
  Tests whether the *dimensionality* alone explains an effect.
- **Pooled-PCA subspace** — top-\(r\) high-variance directions of the language-collapsed
  activations: generic content directions, language-agnostic. Tests whether *high variance*
  alone explains an effect.
- **Permuted-label subspace** — shuffle which language each sample belongs to, then rebuild
  via the same two-step SVD. Tests whether the construction would "find" a subspace even when
  language labels are meaningless.

If the real \(M_s\) drives effects (probe accuracy, language flips) far beyond all three
nulls, the language-subspace hypothesis survives.

## How the probe fits in

The probe ([probe.py](../src/mlrs_clean/probe.py)) measures **how decodable language is** from
activations — before and after an intervention. The subtlety is leakage: parallel
translations of the same problem share content, so a naive split lets the probe memorize
problems. Hence the leakage-free tools — group cross-validation by problem
([`leave_problems_out_probe`](modules/probe.md)), content residualization
([`residualize_problem`](modules/probe.md)), and an empirical chance floor from label
permutation ([`shuffled_label_floor`](modules/probe.md)). See [probe](modules/probe.md).
