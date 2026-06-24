# Why DiffPCA Is PCA on Problem-Residualized Activations

This note explains the mathematical step behind DiffPCA more slowly than
`shared_methods.md`.

The main claim is:

> The rank-`r` subspace that captures the most within-problem translation-vector
> energy is exactly the rank-`r` PCA subspace of the problem-residualized
> activation matrix.

This is an exact linear-algebra fact. It is separate from the weaker claim that
DiffPCA and Algorithm 1 target similar language structure under an additive
model.

## 1. Setup

Assume we have `n` parallel problems and `L` languages.

For problem `i` and language `l`, let the activation be:

\[
h_i^l \in \mathbb{R}^d
\]

For the same problem translated into two languages `s` and `t`, the per-prompt
translation vector is:

\[
v_i^{s \to t} = h_i^t - h_i^s
\]

E3 asks: given a rank-`r` subspace projector `P`, how much of these translation
vectors does `P` capture?

\[
\sum_i \sum_{s,t} \|P(h_i^t - h_i^s)\|^2
\]

DiffPCA is designed to find the projector `P` that maximizes this quantity.

## 2. What `residualize_problem` Does

For each problem `i`, define the mean activation across its `L` translations:

\[
\bar h_i = \frac{1}{L}\sum_{k=1}^L h_i^k
\]

Then define the within-problem residual:

\[
r_i^l = h_i^l - \bar h_i
\]

This is exactly what `residualize_problem(X, problem_idx)` computes: for each
problem group, subtract the mean row of that group from every row in the group.

The purpose is to remove the part shared by all translations of the same
problem. Since those rows are translations of the same math problem, the shared
mean is treated as the problem/content component.

## 3. Residualization Does Not Change Translation Vectors

This is the first key point.

For any two languages `s` and `t` for the same problem:

\[
r_i^t - r_i^s
= (h_i^t - \bar h_i) - (h_i^s - \bar h_i)
= h_i^t - h_i^s
\]

So:

\[
h_i^t - h_i^s = r_i^t - r_i^s
\]

Subtracting the problem mean does not change any within-problem translation
vector. It only changes the coordinate representation of the individual
activation points.

This is why residualization is allowed: it removes content from the individual
points while preserving the pairwise language differences we care about.

## 4. The Pairwise Objective

Now rewrite the E3 capture objective using residuals:

\[
\sum_i \sum_{s,t} \|P(h_i^t - h_i^s)\|^2
=
\sum_i \sum_{s,t} \|P(r_i^t - r_i^s)\|^2
\]

Focus on one fixed problem `i`. To reduce clutter, define:

\[
z^l = P r_i^l
\]

Then the within-problem contribution is:

\[
\sum_{s,t} \|z^t - z^s\|^2
\]

We now use the pairwise squared-distance identity:

\[
\sum_{s,t} \|z^t - z^s\|^2
= 2L\sum_l \|z^l\|^2 - 2\left\|\sum_l z^l\right\|^2
\]

This is just the result of expanding each squared distance:

\[
\|z^t - z^s\|^2
=
\|z^t\|^2 + \|z^s\|^2 - 2\langle z^t, z^s\rangle
\]

When we sum over all ordered pairs \((s,t)\), each \(\|z^l\|^2\) appears \(L\) times as the first term and \(L\) times as the second term, giving \(2L\sum_l \|z^l\|^2\). The cross term becomes:

\[
2\sum_{s,t}\langle z^t, z^s\rangle
=
2\left\langle \sum_t z^t, \sum_s z^s \right\rangle
=
2\left\|\sum_l z^l\right\|^2
\]

Here is why the second term disappears.

The residuals are centered within each problem:

\[
\sum_l r_i^l
=
\sum_l (h_i^l - \bar h_i)
=
\sum_l h_i^l - L\bar h_i
= 0
\]

Therefore:

\[
\sum_l z^l
=
\sum_l P r_i^l
=
P\sum_l r_i^l
=
P\,0
= 0
\]

So the identity becomes:

\[
\sum_{s,t} \|P(r_i^t - r_i^s)\|^2
= 2L\sum_l \|P r_i^l\|^2
\]

Now sum over problems:

\[
\sum_i \sum_{s,t} \|P(h_i^t - h_i^s)\|^2
=
2L\sum_i\sum_l \|P r_i^l\|^2
\]

The factor `2L` is constant. Therefore maximizing the original pairwise
translation-vector objective is equivalent to maximizing:

\[
\sum_i\sum_l \|P r_i^l\|^2
\]

## 5. Why This Is Exactly PCA

Let `R` be the matrix whose rows are all residuals:

\[
R =
\begin{bmatrix}
(r_1^1)^\top \\
\cdots \\
(r_i^l)^\top \\
\cdots
\end{bmatrix}
\]

The quantity:

\[
\sum_i\sum_l \|P r_i^l\|^2
\]

is the total squared energy of the residual matrix after projecting onto the
rank-`r` subspace `P`.

That is the PCA objective:

> Choose the rank-`r` subspace that preserves the maximum squared projected
> variance/energy of the data.

### Why no extra centering is needed

Standard PCA centers the data first, so that the projected squared energy it
maximizes is genuinely the projected *variance* (second moment about the mean)
rather than the raw second moment about the origin. Here that centering is
already done: `R` is mean-zero by construction.

Within each problem the residuals sum to zero:

\[
\sum_l r_i^l = \sum_l (h_i^l - \bar h_i) = \Big(\sum_l h_i^l\Big) - L\bar h_i = 0
\]

and therefore the global mean is automatically zero too, since it is just the
average of the per-problem means:

\[
\frac{1}{NL}\sum_i \sum_l r_i^l
= \frac{1}{N}\sum_i \underbrace{\Big(\tfrac{1}{L}\sum_l r_i^l\Big)}_{=\,0}
= 0
\]

So `R` already has zero global mean, and \(\sum_i\sum_l \|P r_i^l\|^2\) is the
variance objective exactly — subtracting the global mean again would subtract
zero.

The centering that matters here is the **per-problem** centering (subtracting
\(\bar h_i\)), not a single global mean. That is deliberate: \(\bar h_i\) is the
per-problem "content" component, and removing it per problem isolates the
cross-language translation directions while leaving the pairwise differences
\(h_i^t - h_i^s\) untouched (section 3). A single global centering would *not*
have this property — it would leave each problem's content offset in the data.

Thus the optimizer is given by the top `r` right singular vectors of `R`, or
equivalently the top `r` PCA components of the residualized activations.

That is DiffPCA:

```python
R = residualize_problem(X, problem_idx)
M_s_diff = PCA(n_components=r).fit(R).components_.T
```

## 6. A Tiny Intuition Example

Suppose there is one problem and three languages.

The three activations are:

\[
h^1,\ h^2,\ h^3
\]

Their problem mean is:

\[
\bar h = \frac{h^1+h^2+h^3}{3}
\]

The residuals are:

\[
r^1=h^1-\bar h,\quad r^2=h^2-\bar h,\quad r^3=h^3-\bar h
\]

These residual vectors form a centered triangle around zero.

The pairwise translation vectors are the triangle edges:

\[
h^2-h^1,\quad h^3-h^1,\quad h^3-h^2
\]

But those same edges are:

\[
r^2-r^1,\quad r^3-r^1,\quad r^3-r^2
\]

So asking for a subspace that captures all pairwise translation edges is the
same as asking for a subspace that captures the centered cloud of residual
points. PCA is exactly the method that captures the maximum energy of that
centered cloud.

## 7. Relation to Algorithm 1

The equivalence above does not say DiffPCA and Algorithm 1 are always the same.
It says DiffPCA is the exact optimizer of the per-prompt translation-capture
metric.

Algorithm 1 is different. It builds a subspace from language means:

\[
m_l = \frac{1}{n}\sum_i h_i^l
\]

It therefore sees only `L` mean points, one per language.

DiffPCA sees all `nL` residualized instance points:

\[
r_i^l = h_i^l - \bar h_i
\]

Under a strict additive model:

\[
h_i^l = c_i + g_l + \epsilon_i^l
\]

where `c_i` is problem content and `g_l` is language identity, residualization
gives:

\[
r_i^l
= h_i^l - \frac{1}{L}\sum_k h_i^k
\approx
g_l - \bar g
\]

So every problem contributes roughly the same centered language offsets. In that
case, DiffPCA and mean-based constructions should recover nearly the same
language span.

But if the model has content-by-language interaction:

\[
h_i^l = c_i + g_l + q_{i,l} + \epsilon_i^l
\]

then DiffPCA can capture systematic directions in `q_{i,l}`. Algorithm 1 mostly
cannot, because those directions may average away in the language means.

This is why E4 compares them:

- If DiffPCA and Algorithm 1 are nearly collinear, the instance-level
  construction adds little beyond language means.
- If DiffPCA differs and improves held-out translation capture, it found
  language variation that mean-only methods miss.
- If DiffPCA captures more translation variance but harms reasoning when
  ablated, then translation-capture optimality and intervention quality are not
  the same objective.

## 8. The Core Point

DiffPCA is not introduced because PCA is convenient. It is introduced because,
after centering each problem's parallel translations, PCA is mathematically the
rank-`r` solution to:

\[
\text{capture as much within-problem translation-vector energy as possible.}
\]

The residualization step removes shared problem content. The PCA step then finds
the directions that explain the remaining language-contrast energy.
