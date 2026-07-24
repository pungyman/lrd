# LEACE and Wiener interventions, from first principles

This note starts from the inference-time edit

\[
h' = h - \lambda f(h)
\]

and explains what \(f\) means for orthogonal projection, LEACE, and Wiener
shrinkage.

The shortest useful distinction is:

- **Orthogonal projection:** remove everything geometrically inside a chosen
  subspace.
- **LEACE:** remove exactly the part required to destroy a chosen linear
  association, while changing the activation as little as possible.
- **Wiener:** estimate how much of the activation is likely to be the unwanted
  latent component, then subtract that estimate.

LEACE is therefore an **erasure problem**. Wiener is an **estimation problem**.
Their formulas look similar because both produce linear, covariance-aware
functions of \(h\), but they solve different optimization problems.

---

## 1. Common setup

Work at one layer and suppress the layer index. Treat activations as column
vectors \(h\in\mathbb{R}^d\). Let

\[
x = h-\mu,\qquad \mu=\mathbb{E}[h].
\]

Centering matters. LEACE and Wiener act on \(x\), then preserve the pooled mean:

\[
h' = h-\lambda A(h-\mu).
\]

At \(\lambda=1\),

\[
h'=\mu+(I-A)x.
\]

By contrast, the repository's ordinary hard-projection intervention is

\[
h'=h-\lambda PP^\top h,
\]

where the columns of \(P\) are an orthonormal subspace basis. It acts on the
raw, uncentered activation. Thus some empirical differences between the hard
projection and LEACE/Wiener come from **centering as well as operator
geometry**.

Three separate objects should not be conflated:

1. **Target:** what variation is considered language-related?
2. **Operator:** how should that target be removed?
3. **Strength \(\lambda\):** how far should the chosen operation be applied?

A subspace by itself fully specifies an orthogonal projector. It does **not**
fully specify LEACE or Wiener:

- LEACE additionally needs the activation covariance \(\Sigma\).
- Wiener additionally needs a decomposition into language-signal covariance
  and nuisance covariance.

---

## 2. Orthogonal projection as the reference point

Let \(B\in\mathbb{R}^{d\times r}\) be an orthonormal basis for a target
subspace \(\mathcal{S}\). The orthogonal projector is

\[
P_{\mathcal S}=BB^\top.
\]

The edit is

\[
f_{\text{orth}}(h)=P_{\mathcal S}h.
\]

At \(\lambda=1\),

\[
h'=(I-P_{\mathcal S})h.
\]

The geometry is Euclidean:

- split \(h=h_{\parallel}+h_{\perp}\);
- delete \(h_{\parallel}\);
- retain \(h_{\perp}\);
- the retained and deleted parts meet at \(90^\circ\) under the usual dot
  product.

Its attenuation spectrum is binary:

\[
\text{gain removed} =
\begin{cases}
1,&v\in\mathcal S,\\
0,&v\perp\mathcal S.
\end{cases}
\]

Every direction in the chosen span is treated as completely unwanted. The
operator does not ask whether a direction is high-variance, predictable from
other coordinates, weakly language-related, or heavily mixed with content.

---

## 3. LEACE: erase a linear association with the smallest edit

### 3.1 What is the actual target?

Let's start with what we want to achieve: **linear guardedness**. This means we want to edit the activations so that a linear classifier (a probe) cannot guess the language better than random chance.

How does a linear classifier tell English and French apart? It looks at the average English activation (\(m_{\text{en}}\)) and the average French activation (\(m_{\text{fr}}\)), and draws a line between them. If we want to blind the classifier, we have to collapse all these language-specific averages so they sit exactly on top of each other at the global average (\(\mu\)).

Mathematically, let \(z\) be a label encoding the language. The matrix that captures how activations shift depending on the language is the cross-covariance:

\[
C=\operatorname{Cov}(x,z).
\]

In a balanced dataset, the columns of \(C\) span the exact same directions as the centered language means:

\[
\Delta =
\begin{bmatrix}
m_1-\mu & \cdots & m_L-\mu
\end{bmatrix}.
\]

This is why the repository uses \(\Delta\) directly. The columns of \(\Delta\) are the directions the linear probe uses to cheat.

Suppose we edit the centered activation \(x\) by subtracting some linear transformation \(A\):

\[
x' = x - Ax = (I-A)x.
\]

To achieve linear guardedness, the edited activations \(x'\) must have zero correlation with the language labels \(z\):

\[
\operatorname{Cov}(x',z)=0.
\]

Because covariance is linear, \(\operatorname{Cov}(x',z) = (I-A)\operatorname{Cov}(x,z) = (I-A)C\). So our requirement becomes:

\[
(I-A)C=0
\qquad\Longleftrightarrow\qquad
AC=C.
\]

In plain English: the operator \(A\) must completely capture and remove the directions (\(C\)) where the language means differ.

There are infinitely many matrices satisfying \(AC=C\). LEACE chooses the one
with minimum expected squared displacement:

\[
\min_A\ \mathbb{E}\lVert Ax\rVert_2^2
\qquad \text{subject to}\qquad AC=C.
\]

This is the source of the name **LEAst-squares Concept Erasure**.

### 3.2 Why whitening appears

Let

\[
\Sigma=\operatorname{Cov}(x).
\]

Introduce whitened coordinates

\[
y=\Sigma^{-1/2}x.
\]

Then

\[
\operatorname{Cov}(y)=I.
\]

In \(y\)-space, a unit in every direction represents one standard deviation of
natural activation variation. Large raw coordinates no longer dominate merely
because they have large scale.

The concept directions in whitened coordinates are

\[
D=\Sigma^{-1/2}C.
\]

Let

\[
Q=\operatorname{orth}(D),
\qquad P_D=QQ^\top.
\]

Now the operation is simple:

1. whiten \(x\) into \(y\);
2. orthogonally project \(y\) onto the whitened concept span;
3. delete that component;
4. unwhiten back to the original coordinates.

The removed component is

\[
f_{\text{LEACE}}(h)
=
\Sigma^{1/2}P_D\Sigma^{-1/2}(h-\mu).
\]

Define

\[
A_{\text L}
=
\Sigma^{1/2}P_D\Sigma^{-1/2}.
\]

The intervention is

\[
h'=h-\lambda A_{\text L}(h-\mu).
\]

This is exactly the structure implemented by `leace_edit`:

\[
U=\Sigma^{1/2}Q,\qquad
V=\Sigma^{-1/2}Q,\qquad
A_{\text L}=UV^\top.
\]

### 3.3 A compact derivation of the minimum-edit solution

The expected edit energy is

\[
\mathbb{E}\lVert Ax\rVert^2
=\operatorname{tr}(A\Sigma A^\top)
=\lVert A\Sigma^{1/2}\rVert_F^2.
\]

Set

\[
G=A\Sigma^{1/2},
\qquad D=\Sigma^{-1/2}C.
\]

The guarding constraint \(AC=C\) becomes

\[
GD=\Sigma^{1/2}D.
\]

The minimum-Frobenius-norm matrix satisfying this equation is

\[
G^*=\Sigma^{1/2}DD^+.
\]

Because \(DD^+=P_D\),

\[
A^*
=G^*\Sigma^{-1/2}
=\Sigma^{1/2}P_D\Sigma^{-1/2}.
\]

Thus whitening is not an arbitrary preprocessing trick. It falls directly out
of the constrained least-squares problem.

### 3.4 Why the projection is oblique in raw coordinates

\(A_{\text L}\) is idempotent:

\[
A_{\text L}^2=A_{\text L}.
\]

It is therefore a genuine projector. But generally

\[
A_{\text L}^\top\ne A_{\text L},
\]

so it is not an orthogonal projector under the ordinary Euclidean dot product.
It is orthogonal under the covariance-adjusted inner product

\[
\langle u,v\rangle_{\Sigma^{-1}}=u^\top\Sigma^{-1}v.
\]

Equivalently, LEACE projects onto the raw concept span along the null space

\[
\{v:C^\top\Sigma^{-1}v=0\}.
\]

The deleted and retained components therefore need not meet at a Euclidean
right angle. This is the meaning of **oblique** here.

### 3.5 A two-dimensional example

Suppose the concept mean difference points along the first coordinate,

\[
C=e_1,
\]

but the natural covariance is

\[
\Sigma=
\begin{bmatrix}
1 & \rho\\
\rho & 1
\end{bmatrix}.
\]

The two raw coordinates are correlated. Ordinary projection removes

\[
f_{\text{orth}}(x)=
\begin{bmatrix}
x_1\\
0
\end{bmatrix},
\qquad
x'_{\text{orth}}=
\begin{bmatrix}
0\\
x_2
\end{bmatrix}.
\]

LEACE instead removes

\[
f_{\text{LEACE}}(x)=
\begin{bmatrix}
x_1-\rho x_2\\
0
\end{bmatrix},
\qquad
x'_{\text{LEACE}}=
\begin{bmatrix}
\rho x_2\\
x_2
\end{bmatrix}.
\]

The quantity \(x_1-\rho x_2\) is the part of \(x_1\) not predictable from
\(x_2\). LEACE deletes that residual but preserves the harmless,
covariance-predicted part \(\rho x_2\).

For example, if \(\rho=0.8\) and \(x=(2,1)\):

- orthogonal projection removes \((2,0)\);
- LEACE removes only \((1.2,0)\);
- both erase the relevant mean contrast;
- LEACE moves the point less.

This example captures the main intuition: **do not delete an entire raw
coordinate when only its concept-specific residual must be deleted**.

### 3.6 What LEACE guarantees—and what it does not

At \(\lambda=1\), with the full cross-covariance span:

\[
\operatorname{Cov}(h',z)=0.
\]

For categorical language labels, all fitted language means coincide. Under the
usual linear guardedness result, no affine least-squares predictor can recover
the concept from the edited representation on the fitting distribution.

Important limits:

- It removes **linear** concept information, not every nonlinear trace.
- The exact guarantee is on the distribution used to estimate the moments.
- Held-out data can retain decodability because estimated moments do not
  generalize perfectly.
- Rank truncation loses exact guardedness unless the retained rank still spans
  all of \(C\).
- Injecting an arbitrary basis \(B\) gives a **LEACE-style oblique erasure of
  that basis**. Exact erasure of language follows only if \(B\) contains the
  language cross-covariance span.
- At \(0<\lambda<1\), erasure is partial. At \(\lambda=1\), it is complete.
  Since \(A_{\text L}\) is a projector, \(\lambda>1\) reflects the removed
  component rather than erasing more.

---

## 4. Wiener: estimate the language component, then subtract it

### 4.1 The generative viewpoint

Wiener starts from a different question. Model a centered activation as

\[
x=g+n,
\]

where

- \(g\) is the latent language component we want to remove;
- \(n\) is everything else we want to preserve.

In the repository's random-effects notation,

\[
h_i^\ell
=
\mu+c_i+g_\ell+q_{i\ell}+\varepsilon_{i\ell},
\]

so

\[
n=c_i+q_{i\ell}+\varepsilon_{i\ell}.
\]

Let

\[
\Sigma_g=\operatorname{Cov}(g),
\qquad
\Sigma_n=\operatorname{Cov}(n),
\qquad
\Sigma_x=\Sigma_g+\Sigma_n,
\]

assuming \(g\) and \(n\) are uncorrelated.

The task is not “find a map that guarantees no language remains.” It is:

> From the observed mixture \(x\), what is the best linear estimate of the
> hidden language contribution \(g\)?

Write the estimate as

\[
\hat g=Kx.
\]

Choose \(K\) to minimize

\[
\min_K\ \mathbb{E}\lVert g-Kx\rVert^2.
\]

### 4.2 Deriving the Wiener gain

The optimal linear-estimation error must be uncorrelated with the observation:

\[
\mathbb{E}\left[(g-Kx)x^\top\right]=0.
\]

Therefore

\[
\operatorname{Cov}(g,x)-K\operatorname{Cov}(x)=0.
\]

Because \(x=g+n\) and \(g\) is uncorrelated with \(n\),

\[
\operatorname{Cov}(g,x)=\Sigma_g.
\]

Hence

\[
K\Sigma_x=\Sigma_g,
\]

and

\[
K
=
\Sigma_g\Sigma_x^{-1}
=
\Sigma_g(\Sigma_g+\Sigma_n)^{-1}.
\]

The intervention removes the estimate:

\[
f_{\text{Wiener}}(h)
=
K(h-\mu),
\]

\[
h'
=
h-\lambda K(h-\mu).
\]

No Gaussian assumption is needed for this to be the best **linear** estimator.
If \(g\) and \(n\) are jointly Gaussian, it is also the actual conditional
expectation:

\[
Kx=\mathbb{E}[g\mid x].
\]

Without Gaussianity, calling it a posterior mean is shorthand; “LMMSE estimate”
is the precise statement.

### 4.3 The scalar case: the whole idea in one number

Suppose

\[
x=g+n,
\qquad
\operatorname{Var}(g)=\sigma_g^2,
\qquad
\operatorname{Var}(n)=\sigma_n^2.
\]

Then

\[
K
=
\frac{\sigma_g^2}{\sigma_g^2+\sigma_n^2}.
\]

Define the signal-to-noise ratio

\[
s=\frac{\sigma_g^2}{\sigma_n^2}.
\]

The gain is

\[
K=\frac{s}{1+s}.
\]

Thus:

- \(s\gg1\): \(K\approx1\), so almost all of that component is confidently
  attributed to language and removed;
- \(s=1\): \(K=1/2\), so only half is removed;
- \(s\ll1\): \(K\approx0\), so the ambiguous component is mostly preserved.

At \(\lambda=1\), the centered activation left after intervention is

\[
x'=(1-K)x=\frac{1}{1+s}x.
\]

Wiener is therefore a confidence-weighted subtraction.

### 4.4 The multidimensional geometry

In several dimensions, signal and nuisance need not align with the raw
coordinate axes. First whiten the nuisance:

\[
u=\Sigma_n^{-1/2}x.
\]

The whitened language covariance is

\[
S=\Sigma_n^{-1/2}\Sigma_g\Sigma_n^{-1/2}.
\]

Diagonalize it as

\[
S=U\operatorname{diag}(s_j)U^\top.
\]

Each \(s_j\) is a language-to-nuisance ratio. Equivalently, these are the
generalized eigenvalues in

\[
\Sigma_g v_j=s_j\Sigma_n v_j.
\]

In the nuisance-whitened eigen-coordinates, Wiener removes mode \(j\) with gain

\[
k_j=\frac{s_j}{1+s_j}.
\]

So Wiener is a bank of dimmer switches:

\[
0\le k_j<1.
\]

It strongly removes high-confidence language modes and gently edits modes in
which language is entangled with content or noise.

The matrix \(K\) need not be symmetric in raw Euclidean coordinates. Like
LEACE, its clean geometry appears only after a covariance-based change of
coordinates. Unlike LEACE, it is generally not a projector:

\[
K^2\ne K.
\]

Applying it twice continues to shrink the component.

### 4.5 What \(\lambda=1\) means for Wiener

For LEACE, \(\lambda=1\) means complete linear erasure.

For Wiener, \(\lambda=1\) means subtract one full **estimate** of language:

\[
x'=x-\hat g.
\]

It does not mean that the target span is zeroed. Mode \(j\) is multiplied by

\[
1-\lambda\frac{s_j}{1+s_j}.
\]

At \(\lambda=1\), this is \(1/(1+s_j)\), which is nonzero for finite \(s_j\).
To zero that one mode would require

\[
\lambda=\frac{1+s_j}{s_j},
\]

and different modes require different values. Consequently there is no single
special “reflection wall” at \(\lambda=1\) for Wiener.

### 4.6 How the repository estimates the covariances

For the native mean-target Wiener edit, the implementation uses the parallel
problem-by-language design:

\[
\Sigma_g
\approx
\frac{1}{L}\Delta\Delta^\top,
\]

where \(\Delta\) contains centered language means.

It estimates:

- \(\Sigma_c\) from per-problem means;
- \(\Sigma_\varepsilon\) from residuals after removing both problem and
  language means;
- \(\Sigma_x\approx\Sigma_g+\Sigma_c+\Sigma_\varepsilon\).

The resulting gain is

\[
K
=
\Sigma_g
(\Sigma_g+\Sigma_c+\Sigma_\varepsilon)^{-1}.
\]

Because \(\Sigma_g\) has rank at most \(L-1\), the edit is low-rank even though
the denominator is full-dimensional.

When a DiffPCA basis is injected, the basis alone still does not define a
Wiener filter. The implementation assigns signal energy to each injected
direction using its residual-covariance energy, constructs a corresponding
\(\Sigma_g\), and then computes the gain. Thus the
`diffpca`-basis-plus-Wiener cell is not as pure a fixed-span operator swap as
the LEACE cross: it also introduces a particular signal-covariance model.

### 4.7 What Wiener guarantees—and what it does not

Wiener guarantees a minimum mean-squared error **linear estimate** of \(g\)
under the fitted second moments.

It does not guarantee:

- coincident language means after editing;
- chance-level language probes;
- idempotence;
- exact removal of any chosen subspace;
- correct separation if the random-effects model is badly misspecified.

Its advantage is precisely its refusal to force exact erasure when the data say
a direction is only partly attributable to language.

---

## 5. LEACE and Wiener side by side

### LEACE asks

> What is the smallest affine edit that makes the representation linearly
> uncorrelated with language?

Its answer is

\[
A_{\text L}
=
\Sigma^{1/2}
P_{\Sigma^{-1/2}C}
\Sigma^{-1/2}.
\]

Properties:

- constrained erasure;
- binary deletion in whitened coordinates;
- idempotent;
- exact linear guardedness at full rank and \(\lambda=1\);
- depends on total covariance and concept cross-covariance.

### Wiener asks

> Given that language and content are mixed, what part of this activation is
> most likely to be language?

Its answer is

\[
K
=
\Sigma_g(\Sigma_g+\Sigma_n)^{-1}.
\]

Properties:

- latent-component estimation;
- graded deletion in generalized signal-to-noise coordinates;
- not idempotent;
- no exact guardedness guarantee;
- depends on separate signal and nuisance covariance models.

### Their common structure

Both are centered, covariance-aware affine edits:

\[
h'=h-\lambda A(h-\mu).
\]

Both may look oblique in raw coordinates. Both can be stored in low-rank
factored form. Both avoid treating raw Euclidean scale as intrinsically
meaningful.

Their disagreement is philosophical as much as algebraic:

- LEACE says: **satisfy erasure exactly, then minimize collateral movement**.
- Wiener says: **minimize estimation error, even if some language remains**.

---

## 6. A useful progression of mental models

### Mental model 1: knife, covariance-aware knife, dimmer bank

- Orthogonal projection is a **knife in raw space**.
- LEACE is a **knife in whitened space**.
- Wiener is a **dimmer bank in signal-to-noise space**.

### Mental model 2: delete, residualize, estimate

- Orthogonal projection: delete coordinates along a span.
- LEACE: residualize the concept association while preserving correlated
  structure that need not be removed.
- Wiener: estimate the unwanted latent source and subtract the estimate.

### Mental model 3: three optimization problems

Orthogonal projection:

\[
\min_{x'\perp\mathcal S}\lVert x-x'\rVert^2
\quad\text{for each point}.
\]

LEACE:

\[
\min_A\mathbb{E}\lVert Ax\rVert^2
\quad\text{subject to}\quad
\operatorname{Cov}((I-A)x,z)=0.
\]

Wiener:

\[
\min_K\mathbb{E}\lVert g-Kx\rVert^2.
\]

The first finds the nearest point outside a subspace. The second finds the
smallest population-level edit satisfying an erasure constraint. The third
finds the best estimate of an unobserved component.

---

## 7. Reading \(\lambda\) correctly

The same \(\lambda\) does not represent the same dose across these operators.

For any operator \(A\),

\[
h'-h=-\lambda A(h-\mu),
\]

so expected squared edit magnitude scales as

\[
\lambda^2\mathbb{E}\lVert A(h-\mu)\rVert^2.
\]

But the unit-strength energy

\[
\mathbb{E}\lVert A(h-\mu)\rVert^2
\]

can differ by orders of magnitude between projection, LEACE, and Wiener.
Therefore:

- equal \(\lambda\) is not equal intervention dose;
- \(\lambda=1\) has operator-specific semantics;
- behavioral comparisons should report actual edit energy as well as tuned
  \(\lambda\).

Sign still has the common interpretation:

- \(\lambda>0\): subtract the operator's selected component;
- \(\lambda=0\): identity;
- \(\lambda<0\): add or amplify the selected component.

---

## 8. Small sanity checks

These are useful when implementing or inspecting an operator.

For LEACE at full rank:

\[
A_{\text L}^2\approx A_{\text L},
\]

\[
(I-A_{\text L})C\approx0,
\]

and fitted class means should coincide after a \(\lambda=1\) edit.

For Wiener:

\[
K\Sigma_x\approx\Sigma_g,
\]

its generalized gains should lie near

\[
\frac{s_j}{1+s_j},
\]

and high-SNR planted language components should shrink more than low-SNR
components.

For both:

- \(\lambda=0\) must be exactly the identity;
- displacement must scale linearly with \(\lambda\);
- measured edit energy must scale quadratically with \(\lambda\).

---

## 9. Final takeaway

If a language subspace has already been constructed, orthogonal projection says:

> Everything in this span is language; delete it.

LEACE says:

> Delete only what must be deleted to eliminate the fitted linear language
> association, accounting for the natural covariance of activations.

Wiener says:

> A direction can be partly language and partly content. Estimate the
> language-owned fraction from its signal-to-noise ratio and remove only that
> fraction.

That is why LEACE can remove the same fitted linear information with much less
movement than a raw orthogonal projection, and why Wiener is usually gentler
still but does not promise complete erasure.

## References and repository links

- Belrose et al., [LEACE: Perfect linear concept erasure in closed
  form](https://arxiv.org/abs/2306.03819).
- [`E6_planb_operators.md`](E6_planb_operators.md) — experiment design.
- [`E6_results.md`](E6_results.md) — observed probe and edit-energy behavior.
- [`E7_diffpca_x_operator.md`](E7_diffpca_x_operator.md) — crossing subspace and
  operator.
- [`../../src/operators.py`](../../src/operators.py) — repository
  implementation.
- [`../../tests/test_operators.py`](../../tests/test_operators.py) — synthetic
  sanity checks.
