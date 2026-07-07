# E5 — Hyperparameter search: the three levers and the tuning protocol

The intervention has design choices that are **not** trivial to set, and the paper's own results
turn on them (its Fig. 3 sweeps ablation strength; its Fig. 4 sweeps the intervention layer). This
doc specifies the three levers E5 tunes, the search that finds a good setting, and — most
importantly — the **data discipline** that keeps the reported numbers honest. It is the tuning
companion to the [E5 spec](E5_multibench_intervention.md) and
[benchmarks.md](../modules/benchmarks.md).

> **The one rule that protects publication.** Levers are chosen on a benchmark **dev** split and
> frozen before touching the **test** split. `M_s` is built on the **construction corpus** (parallel
> MATH), never on any benchmark. These are the three data roles of
> [E5 §2](E5_multibench_intervention.md#2-subspace-construction-corpus-and-the-three-data-roles);
> the search only ever sees construction + dev.

## The three levers

| Lever | What it controls | Range | Where it lives |
|---|---|---|---|
| **1. rank `r`** | dimensionality of the language subspace | `{10, 15, 20, 30, 50, 100}` (DiffPCA); Alg1/`none` pinned at `L−1=10` | [`candidates.diffpca_subspace`](../modules/candidates.md) already takes arbitrary `rank` |
| **2. \(\lambda\) schedule** | per-layer ablation / re-injection strength | two bands; grid below | `InterventionSpec.lam` ([benchmarks.md §5](../modules/benchmarks.md#5-modular-intervention-machinery)) |
| **3. angular vs raw** | DiffPCA PCA objective | `{angular, raw}` | `candidates.diffpca_subspace(..., angular=)` |

### Lever 1 — rank

Algorithm 1 and `none` are **structurally capped** at \(r \le L-1 = 10\) (11 language means →
rank ≤ 10). DiffPCA has no such ceiling — `residualize_problem(X)` has rank up to
\(\min(n(L-1), d)\) — so rank is a *free, testable* variable **only for DiffPCA**
([E4 §2](E4_diffpca_subspace.md#2-construction-diffpca)). This is E5's H5 and E4's Phase 4, now
scored on behavior instead of probes.

- Sweep `r ∈ {10, 15, 20, 30, 50, 100}` on held-out problems (the `n=512` MATH cache supports
  stable fits to ~250, per D3).
- The **rank-matched (r=10)** Alg1-vs-DiffPCA comparison is the fair head-to-head; higher-rank
  DiffPCA is reported **separately** (never silently mixed — E4 §5), as a curve vs the r=10 Alg1
  baseline (Fig E5.3).
- **Read-out:** accuracy climbing past 10 ⇒ multilingual-reasoning benefit uses >\(L-1\)
  dimensions (language leaks into content×language interaction Alg1 cannot reach); a plateau ⇒ the
  structural cap is right and Alg1 is the correct cheap default.

### Lever 2 — the per-layer \(\lambda\) schedule (the hard one)

The paper does **not** use a single \(\lambda\) at a single layer. It uses a **per-layer** subspace
with **two bands of opposite sign** — positive (ablate, remove language) at middle layers, negative
(re-inject, add language back) at higher layers — because removing language mid-network helps
reasoning but the top layers must *keep* language or output fluency collapses (theory.md →
[*Scope of the intervention*](../theory.md#scope-of-the-intervention-which-tokens-and-which-layers);
the paper's `r1-7b_mgsm.sh` ablates layers 10–19 at strength `{0,.1,.2,.3}` and re-injects 20–27 at
`{0,-.1,-.2,-.3}`). The edit is \(\hat h = h - \lambda\, M_s M_s^\top h\), so \(\lambda<0\)
amplifies.

**Parameterization (keep it low-dimensional so the search is tractable).** Instead of a free
\(\lambda\) per layer (combinatorial), use **four numbers**:

\[
(\ell_{\text{mid}}^{\text{start}},\ \ell_{\text{mid}}^{\text{end}},\ \lambda_{\text{mid}}>0)\quad\text{and}\quad
(\ell_{\text{high}}^{\text{start}}=\ell_{\text{mid}}^{\text{end}},\ \ell_{\text{high}}^{\text{end}}=L_{\max},\ \lambda_{\text{high}}\le 0).
\]

- **Band placement** is *seeded from geometry, not guessed*: put the ablate band around each
  model's E3 mid-network \(\rho\) **trough** (where language and content are maximally entangled —
  L16 @1.5B, L25 @3B, L18 @7B; [E3_results](E3_results.md)), and the re-inject band above it toward
  the head. This turns the paper's fixed layer indices into a **per-model, geometry-informed**
  choice — a legitimate improvement lever.
- **Strength grid** (paper-adjacent): \(\lambda_{\text{mid}} \in \{0.1, 0.2, 0.3, 0.4, 0.5\}\),
  \(\lambda_{\text{high}} \in \{0, -0.1, -0.2, -0.3\}\). (\(\lambda=0\) high = ablate-only, i.e. no
  re-injection — an important ablation of the re-injection idea itself.)
- **Search** the four-number space by **coordinate / greedy** descent on the dev metric, not full
  grid: (i) fix bands from the trough, sweep \(\lambda_{\text{mid}}\) (ablate-only); (ii) fix best
  \(\lambda_{\text{mid}}\), sweep \(\lambda_{\text{high}}\); (iii) optionally nudge band edges ±2
  layers. A couple of dozen dev evals per model, not thousands. This operationalizes the user's
  "what collection of \(\lambda\)s optimizes reasoning" as a small, defensible search rather than a
  brute-force sweep.
- Report the paper's fixed schedule as a labeled baseline so "our geometry-placed schedule beats
  the fixed one" is a measurable claim (H4).

### Lever 3 — angular vs raw DiffPCA

DiffPCA can fit its PCA on **L2-unit-normalized** residual rows (`angular=True`, the shipped
default) or on **raw** residuals (`angular=False`) —
[`candidates.diffpca_subspace`](../modules/candidates.md).

- **Angular is mandatory on massive-activation models** (Qwen2.5-7B: dims 458/2570 run ~1000–
  15000× the median; raw PCA then chases a few giant-norm prompts and DiffPCA collapses *below*
  Alg1 — E3 §methods addendum). **Screen every model** with
  `extract.print_massive_activation_report` before trusting any raw fit.
- **On clean models** (1.5B/3B, no massive activations) raw is admissible and the two nearly
  coincide; treat angular-vs-raw as a **labeled condition** and default to angular everywhere for
  cross-model comparability.
- Alg1/`none`/pooled are mean-based and unaffected; this lever is DiffPCA-only.

## Search protocol (how the levers are chosen)

```
for model in ladder:                      # Qwen2.5 {1.5B,3B,7B}, Qwen3 {1.7B,4B,8B}
  build per-layer M_s(alg1) and M_s(diffpca, r, angular) from parallel MATH   # construction role
  for benchmark in {MGSM, M-MMLU, XWinograd}:
    dev, test = split_dev_test(load_benchmark(...))        # data roles: dev != test
    place lambda bands from this model's E3 rho trough
    # tune on DEV ONLY:
    lambda_mid*   = argmax_dev  accuracy(ablate-only sweep)
    lambda_high*  = argmax_dev  accuracy(reinject sweep | lambda_mid*)
    (diffpca) r*  = argmax_dev  accuracy(rank sweep | lambda*)          # H5 curve kept in full
    freeze spec* = InterventionSpec(subspaces, lam*, scope="prompt_only")
    # report on TEST ONLY:
    record run_eval(..., spec=None)   as clean
    record run_eval(..., spec=spec*(alg1))   and   run_eval(..., spec=spec*(diffpca))
```

- **Metric.** Mean accuracy on the dev split (the reported metric on test). For MGSM also track
  **output-language fidelity** (`scoring.script_dom`/`detlang`) so the search does not buy accuracy
  by collapsing output language — a good \(\lambda_{\text{high}}\) keeps both (E5 §7).
- **Budget.** Generation is the expensive axis: tune on a **seeded subsample** (`n_gen ≈ 100–200`,
  D6) of the dev split, reuse the *same* subsample across subspaces for paired comparison. The
  likelihood benchmarks (M-MMLU, XWinograd) are cheaper (no decoding) so can use more items.
- **Paired reporting.** Alg1 vs DiffPCA on identical test items; paired bootstrap CIs over items
  (`geometry.bootstrap_ci`), effect sizes not just p-values ([shared_methods §7](shared_methods.md#7-statistical-protocol)).
- **Scope parity.** All tuning and reporting at `scope="prompt_only"`; `all_steps` is a separate
  labeled follow-up (E5 §4), tuned/reported under the same discipline if run.

## Controls (construction-corpus robustness)

These defend the E5 §2 "estimate on MATH, apply to benchmark" decision against the domain/register
confound:

1. **Alternative construction corpus.** Rebuild `M_s` from a **task-neutral** parallel corpus
   (**FLORES-200** sentences) and/or **MGSM-parallel** (its 250 parallel problems + 8 exemplars),
   re-run the frozen search, and show the benchmark gains **survive** (accuracy deltas correlate
   across corpora). If a MATH-fit `M_s` and a FLORES-fit `M_s` give the same benefit, the subspace
   is language, not math register.
2. **Transfer check (no generation).** Confirm the MATH-fit `M_s` still removes language on
   **benchmark** activations: run the [E4 Phase-2 probe frontier](E4_diffpca_subspace.md#phase-2--disentanglement-probes-no-generation)
   (`probe.leave_problems_out_probe` vs `probe.shuffled_label_floor`) on activations extracted from
   benchmark prompts, not MATH. Language decodability should still drop under ablation on the new
   domain.
3. **Null anchors carry over.** Keep `random` and `pooled` (content) subspaces from the E3/E4
   ladder as floors, so any benchmark gain is read against "dimensionality alone" and "variance
   alone" ([shared_methods §6](shared_methods.md#6-baseline-ladder)).

## What this hands to the results write-up

- A frozen `InterventionSpec` per (model, benchmark) with its provenance (construction corpus,
  dev-tuned levers) recorded, so the test numbers are reproducible.
- The rank curve (H5), the \(\lambda\)-schedule frontier vs the paper's fixed schedule (H4), and
  the angular-vs-raw robustness — the three levers each become a figure/row rather than an
  unexplained constant.
- The construction-corpus controls, so the headline "task-general language subspace" claim is
  backed, not asserted.

## Related
- [E5 spec](E5_multibench_intervention.md) — hypotheses and phases these levers serve.
- [benchmarks.md](../modules/benchmarks.md) — `InterventionSpec`, the harness, dev/test splitting.
- [E4 spec](E4_diffpca_subspace.md) / [E4_results](E4_results.md) — rank (Phase 4), angular fit,
  and the massive-activation guardrail.
- [E3_results](E3_results.md) — the mid-network \(\rho\) troughs used to place the \(\lambda\) bands.
- [decisions.md](decisions.md) — sample sizes (D3), generation budget (D6), model ladder (D7).
