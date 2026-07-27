# Results presentation plan — storytelling with data for AAAI

A design brief for the results section of the AAAI submission. It fixes the figure/table
architecture *before* the numbers land, so the containers are built to carry the claims. Companion
to `sections/method.tex` (which already spends one float, the 2×3 design table). Drop-in LaTeX
skeletons are embedded per float.

---

## 0 · The problem, stated plainly

You have **five axes** (language, model, rank, operator, span) and **four metrics** (accuracy,
response fidelity, reasoning fidelity, dose). You cannot show all of them. The entire craft is
deciding, *per float*, what each axis does — and there are only five things an axis can do:

| verb | meaning | when to use |
|---|---|---|
| **SHOWN** | its own visual dimension (an axis, a set of curves, table columns) | it *is* the finding of this float |
| **FACETED** | small multiples, one panel per value | the finding *differs across* its values (and you must see the difference) |
| **AGGREGATED** | mean / pooled over it | it's nuisance variation for this claim |
| **REPRESENTED** | one representative value in main text, the rest in appendix | one value is legible and the appendix backstops cherry-pick |
| **FIXED** | held constant | it's not part of this claim (state the held value in the caption) |

**The one governing principle:** *the encoding must match the logical structure of the claim.*
Two examples that drive every decision below — (a) the ρ-trough claim is "both estimators trough at
the **same** layer," which is only visible if the two curves **share an axis**, so you overlay, you
do not facet; (b) the operator claim is "more accuracy at **no cost to** fidelity," which is
inherently 2-D, so it is a **scatter in (Δacc, Δfidelity) space**, not a bar chart of accuracy.

**Second principle — never let accuracy be read without its fidelity cost adjacent.** The Method's
"What Counts as Success" section makes fidelity a first-class criterion; the presentation must make
it structurally impossible to read an accuracy gain without seeing what it did to the output
language. In tables, fidelity goes in-cell (parentheses). In figures, it's a paired panel or an
axis. **If space gets tight, cut a whole float — never the fidelity co-report.**

---

## 1 · The spine: four beats, six floats

Your narrative sequence is right. Here is the float that carries each beat, and the axis verdict
that makes it fit AAAI's two columns and ~7 pages.

| # | float | beat | H | model axis | language axis | headline claim |
|---|---|---|---|---|---|---|
| — | `tab:design` *(reused from Method)* | 0 · framing | — | FIXED | FIXED | the 2×3 span×operator factorial — every results float reads a **row, a column, or the crossed diagonal** of this table |
| 1 | `fig:geometry` | 1 · geometry | H1 | REPRESENTED (+3-model overlay) | AGG (a) / SHOWN (b) | a low-rank language subspace exists, both estimators **trough at the same layer**, DiffPCA dominates *by construction* |
| 2 | `fig:span-scale` | 2 · span at scale | H2 | **SHOWN** (13-model ladder = y-axis) | 3-tier pools | the span advantage **turns on at 7B+**, concentrated low-resource; **fidelity is protected at every scale** |
| 3 | `tab:perlang` | 2 · grounded | H2/H4 | REPRESENTED (1× 7B+) | **SHOWN** (11 cols, tiered) | per-language numbers at the operating point; tuned schedule **beats Zhao's fixed** one |
| 4 | `fig:rank` | 3 · rank | H3 | **FACETED** (small vs 7B+) | AGG + low-pool overlay | rank is a knob **only DiffPCA has**; the `r=10 = L−1` line is where the mean span structurally stops |
| 5 | `fig:operator` | 4 · operators + cross | H4/H5 | REPRESENTED (1× 7B+) | AGG + low-pool | operators rise **straight up** from projection (acc↑, fidelity flat); the cross verdict is a clean CI-based IUT |

Six floats is the AAAI ceiling. Two **designated release valves** to reach five are in §6 — decide
them now, not in a late scramble.

**Why the model axis is treated differently in each float** (this is the subtle part, and it's
deliberate): spend the model axis *only where scale is the finding*. On `fig:span-scale` the whole
point is the 1.5B→14B crossover, so all 13 models go on the y-axis. On `fig:rank` the *shape*
(climb vs plateau) is scale-dependent, so you facet two contrasting models. Everywhere else
(geometry, per-language table, operator scatter) one representative model is legible and the
appendix ladder kills the cherry-pick charge — so REPRESENT.

---

## 2 · Float-by-float specification

Each spec gives the panel structure, the per-axis verdict, why this form beats the obvious
alternative, a draft caption, and a LaTeX skeleton. Captions reuse your `\DiffPCA{}`, `\AlgOne{}`,
`\LEACE{}`, `\Wiener{}`, `\Shrink{}` macros.

---

### Float 1 — `fig:geometry` (double column) · Beat 1 · H1

**Claim.** A low-rank, linear language-identity subspace exists; both estimators trough at the same
mid-network layer (a property of the *translation vectors*, not the estimator); DiffPCA captures
uniformly more at every depth **by construction** (framed so it can't be dismissed as circular).
This motivates *where* and *what* to cut — it is not yet a behavioral win.

**Panels (one row).**
- **(a) ρ vs depth.** One line plot, x = normalized depth 0–1, y = mean ρ over all 55 language
  pairs. **Two overlaid curves** — DiffPCA solid, mean-span dashed — for one representative model.
  The measured trough is a shaded vertical band with the ablate/re-inject bracket drawn beneath the
  axis. A faint 3-model spaghetti overlay (small/mid/large) behind the bold pair shows the trough
  *recurs across scale*.
- **(b) ρ by language pair.** Lower-triangular **11×11 heatmap** of DiffPCA ρ at the trough layer,
  rows/cols ordered High→Mid→Low so the 4×4 low-resource block (bn/sw/te/th) is a **boxed corner**.

**Axes.** LANGUAGE: (a) AGGREGATED over 55 pairs, (b) SHOWN both heatmap axes, tier-ordered.
MODEL: REPRESENTED (1 bold + 3 faint). SPAN: SHOWN in (a) as the two curves, FIXED to DiffPCA in
(b). RANK: FIXED r=10. OPERATOR: N/A (pre-intervention geometry). METRIC: ρ only.

**Why this form.** Overlay, don't facet — the load-bearing claim is *same trough layer*, visible
only on a shared axis; faceting would leave only "DiffPCA sits higher," the secondary point. The
tier-ordered heatmap is the least-ink way to render 55 pairs and make the low-resource block pop
(55 bars would be unreadable and lose the block structure). Both instructive views share one
double-column float because neither is the headline.

**Draft caption.**
> **Geometry of the language-identity subspace, before any intervention.** *(a)* Captured fraction ρ
> of held-out translation vectors vs depth for \DiffPCA{} (solid) and the mean span (dashed) at
> matched rank $r{=}10$ on [model]; both trough at the same mid-network layer (shaded) — the depth of
> maximal language–content entanglement, which seeds each model's ablate band (bracket). \DiffPCA{}
> dominates at every depth *by construction*. Faint curves are three further models: the trough
> recurs across scale. *(b)* Per-pair \DiffPCA{} ρ at the trough layer, ordered by resource tier; the
> boxed low-resource block is captured least, previewing where the intervention has most to recover.
> This figure motivates *where* to intervene; it is not a headline result.

```latex
\begin{figure*}[t]
  \centering
  \begin{subfigure}[t]{0.52\textwidth}
    \includegraphics[width=\linewidth]{fig/geometry_rho_depth.pdf}
    \caption{$\rho$ vs.\ depth (overlaid estimators; shared trough shaded).}
    \label{fig:geometry-a}
  \end{subfigure}\hfill
  \begin{subfigure}[t]{0.44\textwidth}
    \includegraphics[width=\linewidth]{fig/geometry_rho_pairs.pdf}
    \caption{$\rho$ by language pair at the trough layer (tier-ordered).}
    \label{fig:geometry-b}
  \end{subfigure}
  \caption{Geometry of the language-identity subspace, before any intervention. \dots}
  \label{fig:geometry}
\end{figure*}
```

---

### Float 2 — `fig:span-scale` (single column) · Beat 2 · H2 + the fidelity sleeper

This is the paper's **central empirical claim** and the climax. It carries *two* findings, not one:
the accuracy story (turns on at scale) **and** the fidelity-protection story (the actual small-model
result). Do not let the second become a passive checkmark — see the emphasis note below.

**Panels (two, juxtaposed, shared model y-axis).** y-axis = the **13-model ladder in scale order**,
blocked non-thinking (7) then reasoning (6), reasoning distinguished by glyph.
- **Panel A — accuracy.** Paired **Δacc (diffpca − alg1)** at r=10 with problem-cluster bootstrap
  CIs. **Three tier-pooled markers per model** (High / Mid / Low-resource) so the monotone-down-the-
  gradient structure is visible — not two pools. A vertical zero reference. **Behind each row, a
  faint reference bar = pooled (diffpca − clean)**, so a near-zero span-delta is read against the
  nonzero absolute recovery over clean, and never misread as "nothing happened."
- **Panel B — fidelity.** Paired **Δresponse-fidelity** on the same y-axis (overall pool), **plus a
  distinct marker for Δreasoning-fidelity on the 6 reasoning models.** The small-scale fidelity-
  protection win and the reasoning/non-reasoning asymmetry are the *headline* here.

**Axes.** LANGUAGE: 3-tier pools in A (exposes gradient; distinguishes low-resource-specific from
weakly-monotone), overall in B; full per-language → `tab:perlang` + appendix. MODEL: **SHOWN**
(ladder = axis; scale and the reasoning split *are* the finding). SPAN: SHOWN as the plotted
contrast; absolute-vs-clean as the faint bar. RANK: FIXED r=10. OPERATOR: FIXED (hard projection
both arms). METRIC: acc (A) + response & reasoning fidelity (B), co-located so no Δacc is readable
without its fidelity cost.

**Why this form.** Putting MODEL on the axis of one forest makes the entire scale story legible in a
single sweep and costs **one single-column float** instead of a 13-panel grid — the key economy that
lets the most expensive axis be SHOWN. Two juxtaposed panels (not a twin-axis plot) keep accuracy
and fidelity on honest independent scales while sharing model rows for cross-reading. Three tier
markers, not two, are what separate "low-resource-specific" from "weakly monotone."

**Editorial emphasis (my addition, from the critic's gap-5).** Because H2 accuracy is *predicted to
fail* at 1.5B/3B (the partial run confirms Δ≈−0.020), the **fidelity-protection result may be the
real small-model finding**: alg1 fidelity 0.684 vs diffpca 0.991 at 1.5B. Give Panel B a one-line
in-figure annotation at the small-model rows ("DiffPCA preserves the output language where the mean
span collapses it") so this reads as a *claim*, not a guardrail that merely passed. This is what
rescues the left end of the ladder from a hostile "it doesn't work at 1.5B" screenshot.

**Draft caption.**
> **Span head-to-head across scale, matched rank $r{=}10$, MGSM test, hard projection both arms.**
> *(A)* Paired accuracy delta \DiffPCA{} $-$ mean span with problem-cluster bootstrap 95\% CIs, per
> model (non-thinking above, reasoning below; ascending scale); three markers per model pool High,
> Mid, and low-resource languages; the faint bar behind each row is the absolute recovery over clean.
> The advantage straddles zero at 1.5B/3B — H2's pre-registered fail-branch — and clears it at 7B+,
> monotone down the resource gradient. *(B)* Response fidelity (all models) and reasoning-trace
> fidelity (reasoning models, distinct marker): accuracy is never bought by answering in English, and
> at small scale \DiffPCA{} actively protects the output language where the mean span degrades it.
> Full per-language, per-model detail in Tab.~\ref{tab:perlang-full}.

```latex
\begin{figure}[t]
  \centering
  \includegraphics[width=\linewidth]{fig/span_scale_forest.pdf}
  \caption{Span head-to-head across scale \dots (A) $\Delta$accuracy; (B) $\Delta$fidelity.}
  \label{fig:span-scale}
\end{figure}
```

---

### Float 3 — `tab:perlang` (single column) · Beat 2 grounded · H2/H4 + Zhao replication

The single most reviewer-legible artifact (they pattern-match Zhao's Table 1 first) and the only
natural home for **three things the forest hides**: the clean baseline (absolute anchor), the
"we beat Zhao's fixed schedule" row, and per-language fidelity in-cell.

**Structure.** Zhao-Table-1 clone. **Rows:** `clean`, `alg1_paperfixed` (Zhao's hand-set schedule,
depth-scaled), `\AlgOne{}` (mean span, tuned), `\DiffPCA{}` (tuned), and one gentle operator
(`\LEACE{}`) as a bridge to Beat 4. **Columns:** 11 languages grouped High | Mid | Low, then AVG and
a pooled Low-resource column. Each cell = accuracy with **response fidelity in parentheses**;
best-per-column bold; **daggers mark per-language (diffpca − alg1) deltas whose cluster-bootstrap CI
excludes zero.** One representative non-forced 7B+ model.

**Axes.** LANGUAGE: **SHOWN** (columns, three tiers + AVG + Low pool) — the one main-text float at
full tier resolution. MODEL: REPRESENTED (1× non-forced 7B+; full 13-model version →
`tab:perlang-full`). SPAN/SCHEDULE/OPERATOR: SHOWN as rows. RANK: FIXED r=10. METRIC: acc in-cell +
parenthetical response fidelity; reasoning fidelity footnoted if the representative reasons.

**Why it stays in main text.** It grounds `fig:span-scale`'s abstraction in concrete numbers at the
point where the method works, and it is the credibility bridge: *we reproduce Zhao **and** our
trough-seeded tuned schedule beats their fixed one* — while Zhao tuned λ on test and we tune on dev.
The cherry-pick objection to one model is answered by the all-13 forest + the appendix full table.

**Draft caption.**
> **Per-language MGSM accuracy (response fidelity in parentheses) at $r{=}10$ for [7B+ model], test.**
> Rows: clean; \texttt{alg1\_paperfixed} (the reference fixed ablate/re-inject schedule, depth-
> scaled); mean span (\AlgOne{}) and \DiffPCA{}, both geometry-placed and dev-tuned; and \LEACE{}.
> AVG is the unweighted mean over 11 languages; Low pools bn/sw/te/th. Daggers: per-language
> \DiffPCA{}$-$\AlgOne{} deltas whose cluster-bootstrap CI excludes zero. Both tuned spans beat clean,
> the tuned schedule beats the fixed baseline, the \DiffPCA{} margin concentrates in the low-resource
> columns, and fidelity is preserved throughout.

```latex
\begin{table}[t]
  \centering\small
  \setlength{\tabcolsep}{3pt}
  \caption{Per-language accuracy (response fidelity) at $r{=}10$, [7B+ model].}
  \label{tab:perlang}
  \begin{tabular}{l *{7}{c} c c}  % 7 high/mid langs + 4 low collapse as needed
    \toprule
     & \multicolumn{4}{c}{High} & \multicolumn{3}{c}{Mid} & AVG & Low \\
    \cmidrule(lr){2-5}\cmidrule(lr){6-8}
    arm & en & de & \dots & ru & \dots & zh & & (bn/sw/te/th) \\
    \midrule
    clean            & \dots \\
    alg1\_paperfixed & \dots \\
    \AlgOne{}        & \dots \\
    \DiffPCA{}       & \dots \\
    \LEACE{}         & \dots \\
    \bottomrule
  \end{tabular}
\end{table}
```
*(Tier membership — which of the 11 go in High/Mid/Low — is yours to set from the resource
distribution; the low-resource pool is fixed to bn/sw/te/th per the design.)*

---

### Float 4 — `fig:rank` (double column) · Beat 3 · H3

The conceptual payoff: rank is a **free knob only DiffPCA has**, and the `r=10 = L−1` vertical line
is where the mean span *structurally stops*. Make that ceiling visible, not merely asserted.

**Panels.** Small-multiple strip of **two representative models** (one small → plateau/decline; one
7B+ → climb), each a **two-panel stack** on a shared **log-scaled rank x-axis** over
{1,2,3,5,8,10,15,20,30,50,100}: top = accuracy, bottom = response fidelity. On each:
- the DiffPCA curve (all-lang mean) **plus a lighter low-resource-pool curve**, with bootstrap CI band;
- the **per-rank re-tuned Haar-random-direction floor** as a shaded ribbon (the direction-specificity
  control — DiffPCA must clear it, un-dose-handicapped);
- the mean-span arm as a **horizontal reference segment terminating at r=10** (the ceiling it cannot cross);
- a **bold vertical rule at r=10 labeled "mean-span cap (L−1)"**;
- a distinct marker at the **dev-selected r\*** (1-SE rule), separate from any test-argmax.

**Axes.** RANK: SHOWN (log-x). SPAN: SHOWN (DiffPCA swept, mean-span terminal segment, random floor).
MODEL: **FACETED** (2 models spanning the scale-dependent finding; full 13 → appendix). LANGUAGE:
AGGREGATED (all-11 mean) + low-resource overlay. OPERATOR: FIXED (hard projection; rank is never
swept for operators/crosses). METRIC: acc (top) + response fidelity (bottom) on shared x.

**Why this form.** Stack acc over fidelity on a **shared x** (not a twin y-axis, which lets a reader
silently rescale the guardrail). Log-x matches the geometric grid so the {30,50,100} tail doesn't
dominate the ink. Small-multiples because **climb-vs-plateau IS the finding** — one model would
average away the very divergence that is the result. The vertical cap line makes the mean span's
structural ceiling visible instead of asserted.

**Disjunctive-headline watch (write both branches now).** The claim is "climbs past r=10 **or**
cleanly plateaus, both informative." If everything plateaus, the r=10=L−1 cap line must carry the
float as "the cheap default was right." Draft the caption so it doesn't over-promise a climb the
data may not deliver.

**Draft caption.**
> **Re-tuned rank sweep, MGSM test, λ re-tuned per rank on dev.** Top: accuracy; bottom: response
> fidelity, vs \DiffPCA{} rank for a small model (plateau/decline) and a 7B+ model (climb); lighter
> curves pool the low-resource languages. The shaded ribbon is the per-rank re-tuned random-direction
> floor \DiffPCA{} must clear; the vertical rule at $r{=}10$ is the mean-span structural cap $L{-}1$,
> which no mean-difference estimator can cross (its accuracy is the segment ending there); the star is
> the dev-selected $r^\star$ (1-SE rule), never chosen off the test curve. A climb past $r{=}10$ means
> language identity occupies more than $L{-}1$ directions; a clean plateau vindicates $L{-}1$ as the
> cheap default — both are informative. Fidelity is flat across ranks. Full ladder in
> Fig.~\ref{fig:rank-full}.

```latex
\begin{figure*}[t]
  \centering
  \includegraphics[width=\textwidth]{fig/rank_sweep_two_models.pdf}
  \caption{Re-tuned rank sweep \dots small model (plateau) vs 7B+ (climb); $r{=}10$ cap line.}
  \label{fig:rank}
\end{figure*}
```

---

### Float 5 — `fig:operator` (double column) · Beat 4 · H4 + H5

The landing beat. **H4 and H5 get strictly separate panels** — cramming the cross verdict into the
scatter is the failure mode every reviewer flagged.

**Panel A (H4) — the free-lunch scatter.** 2-D scatter for one representative non-forced 7B+ model:
x = **Δresponse-fidelity** vs the hard-projection incumbent (`\AlgOne{}`), y = **Δaccuracy** vs
`\AlgOne{}`, each arm at its best λ under the G3 fidelity guard. One glyph per arm (`alg1` at origin,
`diffpca`, `leace`, `wiener`, the two angular crosses, `\Shrink{}`); glyph shape = operator/span
family; **marker size = dose**; bootstrap cross-hairs = bidimensional CIs. A bold vertical guide at
Δfidelity=0 marks "**up = more accuracy, no fidelity cost**." `\Shrink{}` sits near the origin —
"remove language, not that-much energy."

**Panel B (H5) — the cross verdict.** A compact **verdict-colored forest** for this model: each cross
read against **both parents** (cross − diffpca-projection, *span held*; cross − native operator,
*operator held*) with CIs, each row color-coded by the IUT verdict **compounds / redundant /
interferes / indeterminate**. The full (model × cross × language) matrix → appendix.

**Axes.** OPERATOR: SHOWN (glyphs in A, rows in B; incl. `\Shrink{}`). SPAN: FIXED at mean span for
the pure-operator points in A; SHOWN in B (the cross injects DiffPCA; the two parents differ in span
vs operator). LANGUAGE: AGGREGATED (overall + low-resource as a light second layer); full →
appendix. MODEL: REPRESENTED (1× 7B+; full ladder → appendix). RANK: FIXED r=10 (every arm rank-
matched, so the contrast turns only the operator/span). METRIC: **accuracy (y) and fidelity (x)
simultaneously** — H4's whole claim in one glance; **dose as marker size** (defuses the 10–40×
energy confound in-figure).

**Why this form.** H4 is inherently 2-D — an arm's value *is* its joint (Δacc, fidelity) position —
so a scatter states it without a second chart; grouped accuracy bars would hide the fidelity axis
entirely. Dose-as-size answers the edit-energy confound inside the same view; `\Shrink{}` is the
labeled point that separates removing *language* from removing *energy*. H5 gets its own panel so
that the **likely null reads as a deliberate IUT result** (both parent CIs drawn, verdict color-
coded) rather than a broken figure — honoring "a null is a result" *visually*.

**Two watch-items.** (1) **Overload is the universal risk** — if Panel A reads busy it fails; keep
dose/`\Shrink{}` to the one representative model and resist adding language facets. (2) **Dose-as-
size is pre-attentively weak** — a dose-fixated reviewer may still raise the confound, so the
`\Shrink{}` control must be a *visible labeled point near the origin*, and the acc-vs-dose frontier
must exist in the appendix (`fig:dose-frontier`) as the explicit fallback.

**Draft caption.**
> **Operator axis and cross, [7B+ model], best λ under the fidelity guard.** *(A)* Each arm's paired
> change vs the hard projection in the accuracy ($y$) $\times$ response-fidelity ($x$) plane; marker
> size $=$ dose. \LEACE{}, \Wiener{}, and the \DiffPCA{}-cross arms rise vertically — more accuracy at
> no fidelity cost — while the energy-matched \Shrink{} control sits at the origin: the gain removes
> language, not that much energy. *(B)* Each cross vs **both** parents (same span through a worse
> operator; same operator on a worse span), CI-based intersection-union: beating both $=$ *compounds*,
> matching its best parent $=$ *redundant*, below a parent $=$ *interferes*. A null is reported as a
> result. Full 13-model $\times$ 11-language verdict matrix, raw crosses, and Holm family in
> Tab.~\ref{tab:cross-verdict}.

```latex
\begin{figure*}[t]
  \centering
  \begin{subfigure}[t]{0.56\textwidth}
    \includegraphics[width=\linewidth]{fig/operator_scatter.pdf}
    \caption{H4: $\Delta$acc vs $\Delta$fidelity; size $=$ dose; \Shrink{} at origin.}
  \end{subfigure}\hfill
  \begin{subfigure}[t]{0.40\textwidth}
    \includegraphics[width=\linewidth]{fig/cross_verdict_forest.pdf}
    \caption{H5: each cross vs both parents, verdict-colored.}
  \end{subfigure}
  \caption{Operator axis and cross \dots}
  \label{fig:operator}
\end{figure*}
```

---

## 3 · Appendix floats (the audit layer)

Every "representative" or "pooled" main-text choice is backstopped here, so the cherry-pick and
aggregation charges die. These also **house the four claims the incremental story would otherwise
drop** (marked ★).

| label | backs | contents |
|---|---|---|
| `tab:perlang-full` | span-scale, perlang, operator | full **13-model × 11-lang** accuracy(fidelity) ledger, one Zhao-Table-1 block per model, every headline arm; forced models annotate absent raw arms as the guardrail, not a gap |
| `fig:geometry-full` | geometry | ρ-vs-depth overlaid small-multiples for all 13 models (trough + DiffPCA dominance generalize; document any 0.6·depth fallback); pair heatmaps for a small **subset** only (depth curves already carry trough-universality) |
| `fig:rank-full` | rank | full 13-model grid of the two-panel rank unit, with random floor, `r=10=L−1` line, r\* and dev-argmax, low-resource resolution; shows honestly where flat vs climbing |
| `tab:cross-verdict` | operator | full operator×span×language×model **IUT ledger** with both parent Δ+CIs, dose, and **Holm-corrected p / reject flags**; forced-model raw cells hatched "not built by design" |
| ★ `tab:angular-vs-raw` | span-scale, perlang | paired `diffpca − diffpca_raw` across the 9 non-forced models + the massive-activation ratios that **force angular** on 4 models — the raw-collapse-below-Alg1 finding as a *result*, backing the scale-invariant-fitting paragraph |
| ★ `fig:zhao-clones` | geometry, operator | the two literal reference sensitivity shapes on TEST at frozen λ\*: **Fig-3 clone** (acc + response + reasoning fidelity vs signed strength −0.4..+0.4) and **Fig-4 clone** (same vs ablate-band start layer, trough marked) — banks replication credibility so main text spends its Fig-3/Fig-4-shaped slots on *your* novel rank/operator extensions |
| ★ `fig:dose-frontier` | operator | acc-vs-dose frontier per operator (gentle operator dominating = the stronger equal-dose statement) + `\Shrink{}` failing to reproduce the gain; the opt-in `E6_LADDER_K=4` supplement for a dose-fixated reviewer |
| ★ `tab:confirmatory-stats` | span-scale, rank, operator | the Holm step-down family (raw + adjusted p, reject flags) with the **iid CI reported beside each cluster CI** so the parallel-design effect is visible; the r\* (1-SE) provenance; the dev-tuned/test-reported discipline that separates this from Zhao's tune-on-test λ |

The four ★ appendix items close the critic's "homeless claims" — the paper-fixed *we-beat-Zhao* row
(lives in `tab:perlang` main), the angular-vs-raw / massive-activation collapse, the absolute-vs-
clean recovery (the faint bar in `fig:span-scale` + the clean row in `tab:perlang`), and reasoning
fidelity (Panel B of `fig:span-scale` + the green curve in `fig:zhao-clones`). None is fatal alone,
but omitting all four would collapse the arc to a bare diffpca-vs-alg1 story and lose the
replication-and-extension framing the Method sets up.

---

## 4 · The representative-model rule (pre-register it)

Three floats REPRESENT one model. A reviewer reads curation unless you state a rule **fixed before
test** in the caption. Recommended slate:

> **⚠️ Superseded by §8.3 (2026-07-24).** Once results landed, **Llama-3.1-8B was excluded** for
> language-coverage; the primary anchor is now **Qwen2.5-7B** with **gemma-2-2b** the operator
> showcase. The pre-results reasoning below is kept for the record only.

- **Primary (7B+, non-forced): `Llama-3.1-8B-Instruct`.** 86× massive ratio → angular *default*, not
  forced, so the **raw-DiffPCA / raw-cross story stays visible in main text**; non-reasoning → clean
  greedy paired deltas. Anchors `tab:perlang`, `fig:operator`, and the bold curves in `fig:geometry`.
  *(Note: a forced model like Qwen2.5-7B would make the raw-span story invisible — the representative
  choice interacts with the angular-vs-raw gap, so this is not free.)*
- **Small-scale contrast: `Qwen2.5-1.5B-Instruct`.** The pre-registered H2/H3 fail-branch (partial
  run Δ=−0.020) — the plateau/decline arm of `fig:rank` and a faint curve in `fig:geometry`.
- **Reasoning surface: one reasoning model** carrying reasoning-fidelity in `fig:span-scale` B and
  the green curve in `fig:zhao-clones`. **Open choice** — see §6.

State it in-caption as, e.g., *"the primary representative is the largest non-forced non-reasoning
model on the ladder, fixed before test."*

---

## 5 · The narrative, in one paragraph (for your intro-to-results)

> Beat 1 (`fig:geometry`) establishes the object — overlaid ρ-vs-depth curves prove a low-rank
> subspace both estimators trough at the same layer, and the tier-ordered heatmap previews that the
> low-resource block is captured least; the reader leaves knowing *where* (the trough → the two-band
> schedule) and *what* (low-resource) the paper acts on, with DiffPCA's higher ρ framed "by
> construction" so it can't be waved away as circular. Beat 2 carries the central claim twice: the
> `fig:span-scale` forest puts the 13-model ladder on the y-axis so the scale crossover — null at
> 1.5B/3B, positive at 7B+, monotone down the resource gradient — lands in one glance, with the
> fidelity panel promoted from guardrail to the *actual small-model finding* (DiffPCA protects the
> output language); `tab:perlang` then grounds it in concrete numbers at the operating point and is
> the one place clean, the "beat-Zhao" row, and in-cell fidelity live. Beat 3 (`fig:rank`) delivers
> the `r=10 = L−1` payoff across a small-vs-large facet because climb-vs-plateau *is* the scale-
> dependent finding. Beat 4 (`fig:operator`) closes on the free-lunch operator claim (arms rise
> straight up from projection, `\Shrink{}` at the origin) and, in a strictly separate panel, the
> CI-based compound/redundant/interfere verdict, built so a likely null reads as a deliberate result.

---

## 6 · Decisions to lock before you build

**Two release valves** (to drop 6→5 if the page count bites — decide the priority now):
1. Demote `fig:geometry` to appendix (it's "instructive, not headline") — cost: orphans the trough-
   motivation throughline.
2. Fold `tab:perlang` into `tab:perlang-full` and let `fig:span-scale` carry Beat 2 alone — cost:
   loses the clean anchor, the paper-fixed "beat-Zhao" row, and in-cell fidelity from main text.

I'd take valve 1 before valve 2 — the per-language table earns its place three times over. **Do not
cut the fidelity panels or the clean reference to save space; cut a whole float instead.**

**Open choices (recommendation first):**
- **Reasoning representative** — `Qwen3-8B` (scale-matched to the Llama-8B primary → cleaner cross-
  family comparison) *vs* `R1-Distill-Qwen-14B` (top-of-ladder bookend, but angular-forced → no raw
  arms). Pick before test; state the rule.
- **`fig:rank` model count** — two (small plateau + large climb; recommended) vs three (add a
  reasoning model to show the reasoning tier's rank behavior).
- **`fig:span-scale` Panel A tiers** — three tier markers (recommended; exposes the gradient) risks
  overplotting at 13 rows × 2 panels; fall back to overall+low with a Mid annotation only if it
  reads busy.
- **`fig:geometry` (b)** — raw DiffPCA ρ vs a **DiffPCA−mean-span difference** heatmap; use the
  difference version if raw ρ reads flat/uniform.
- **Dose ladder** — whether to spend the opt-in `E6_LADDER_K=4` run at all; `fig:dose-frontier` only
  materializes if enabled. The headline H4 read is deliberately "more accuracy, dose-matched or not,"
  so this is a conditional strengthening for a dose-fixated reviewer, not required.

---

## 7 · Build order (practical)

Build the containers with synthetic/placeholder data first so the layout survives contact with real
numbers, in this order (cheapest signal → most load-bearing):

1. `fig:geometry` — you have ρ from P1 (`E3_headline_by_layer_*` + `trough_*.json`); no eval needed.
2. `tab:perlang` + `fig:span-scale` — from `E5_phase3_diffpca_paired_*` / `E6_phase2_paired_*`
   (`correct`, `response_fidelity`, `reasoning_fidelity`) once the ladder lands.
3. `fig:rank` — from `E5_phase3_rankcurve{,_perlang}_*` + `rankfloor` + `rstar`.
4. `fig:operator` — from `E6_phase2_{agg,paired,crossverdict}_*` (dose column is already there).
5. Appendix floats last — they're pure consumers of the same CSVs.

Every metric this plan asks for already exists as a column in the E7 artifacts (per
`E7_execution_flow.md` §5–6); nothing here requires a new run beyond the optional dose ladder.

---

# 8 · Reality check against `results-formatted/` (greedy tier) — the plan, revised

The first real results landed in `results-formatted/` (2026-07-24) for **5 greedy / non-reasoning
models**, of which **3 are valid** — gemma-2-2b, Qwen2.5-3B, Qwen2.5-7B — each with `H2H.csv`,
`operator.csv` (pooled high/low Δ-vs-alg1 + bootstrap CIs), `crossverdict.csv`, `rank_sweep.csv`
(gemma + Qwen2.5-7B), and rendered geometry figs (E3.1 ρ-vs-layer, E3.3 lang×layer heatmap).
**Llama-3.1-8B and Mistral-7B are excluded** (2026-07-24): their official language coverage omits
most benchmark languages, so the translation-vector subspace was estimated over languages the models
do not natively process and is unreliable (te floored to 0; Llama's "operators hurt" reversal is a
subspace-noise artifact, not a real counterexample). **Telugu (te) is dropped** from the
low-resource pool (floored / out-of-coverage on several models) — the low pool is now **bn/sw/th**.
This section records what the data says and **how the architecture above must change.** The reasoning
tier and the recommended-sampling variants (`results-recommended/`) are still pending.

## 8.1 · What the data says (per hypothesis)

| H | plan assumed | data (greedy tier) | verdict |
|---|---|---|---|
| **H1** geometry | subspace real, shared trough, DiffPCA dominates | E3.1/E3.3 confirm it on all 3 valid models | ✅ holds |
| **H2** DiffPCA ≥ mean-span | turns on at 7B+, low-resource | pooled `diffpca−alg1` low-res: **only Qwen2.5-7B +0.060 (CI excl 0)**; others incl 0; DiffPCA *hurts* high-res (gemma −0.043) | ⚠️ **mostly wash**, 1 clean win |
| **H3** rank climbs past r=10 | climb ⇒ >L−1 dims | **optimum at r≤5**; nothing climbs past 10 | ↩️ **plateau branch** — cap not binding, low-rank suffices |
| **H4** operators > projection | acc↑ no fidelity cost | **Wiener beats alg1 low-res on all 3** (gemma **+0.156**, Qwen2.5-7B +0.054, Qwen3B +0.054); LEACE on 2/3 (gemma, Qwen2.5-7B) | ✅ **the robust win, no counterexample** (fidelity unverified) |
| **H5** crosses compound | compound / redundant / interfere | **1 of 100 cells compounds** (Qwen2.5-7B/bn, D×Wiener beats both parents +0.14/+0.16); all others interfere or indeterminate | ↩️ **near-null**, one striking exception |

**The narrative reframe (author's decision, 2026-07-24): lead with operators.** The whitened
operator (Wiener/LEACE) low-resource recovery is the robust positive result; the DiffPCA *span* is
demoted to a geometry/supporting contribution; H3 (low-rank) and H5 (near-null) are honest
dissection findings, not failures. The one place *everything* fires — DiffPCA span win, operator
win, **and** the sole compounding cell — is **Qwen2.5-7B on Bengali**, which becomes a natural
case-study anchor.

## 8.2 · Revised float architecture (operator-led)

| # | float | was | now |
|---|---|---|---|
| 1 | `fig:geometry` (H1) | beat 1 | **unchanged** — reuse E3.1/E3.3 PNGs; still opens on "the subspace is real" |
| 2 | **`fig_operator`** (H4) | beat 4 | **promoted to the hero** — arm×model×{high,low} forest vs alg1, CIs, hollow=null. Built: `paper/figures/fig_operator.pdf` |
| 3 | `tab_perlang` (H2) | beat 2 | **supporting** — Qwen2.5-7B per-lang acc; the span head-to-head grounded, with te floored flagged. Built: `paper/figures/tab_perlang.tex` |
| 4 | **`fig_rank`** (H3) | beat 3 | **reframed** — small-multiples, peak≤5, r=10=L−1 line; "rank freedom past the cap buys nothing." Built: `paper/figures/fig_rank.pdf` |
| 5 | **`fig_crossverdict`** (H5) | operator Panel B | **its own float** — verdict heatmap, the single green cell visible; "a null is a result." Built: `paper/figures/fig_crossverdict.pdf` |

The `fig:span-scale` 13-model forest is **deferred** — the ladder is only 5 non-reasoning models and
the accuracy Δ is mostly null, so a scale-crossover forest would over-promise; revisit when the
reasoning tier lands. The (Δacc, Δfidelity) **scatter cannot be built** — no per-arm fidelity (§8.4).

## 8.3 · Representative-model switch (important)

The plan named **Llama-3.1-8B primary — but Llama is excluded** (§8 intro: it does not natively
support most benchmark languages, so its subspace is noise). Revised slate:
- **Operating-point / span anchor: `Qwen2.5-7B`** — the only model where H2 low-resource is
  significant and where operators + the lone compounding cell all fire. Caveat: angular-forced, so
  no raw arms (its `operator.csv` has 6 rows, no raw crosses) — a limitation to state, not hide.
- **Operator showcase: `gemma-2-2b`** — the most dramatic low-resource operator lift (+0.14/+0.16).
- **Breadth: `Qwen2.5-3B`** — the third valid model; also shows the Wiener low-resource lift, so the
  operator win is consistent across the whole valid tier (no counterexample to explain away).

> **Consistency call (resolved 2026-07-24).** The "does the model natively support the language" test
> that removed Llama was applied to **Mistral-7B** too (Euro-centric; te floored, bn/sw very low) — it
> is **excluded**. **Telugu (te) is dropped** from the low-resource pool (now **bn/sw/th**). gemma
> keeps real (non-floored) low-resource accuracy, so its showcase result is not a coverage artifact.
> One residue: the pooled `operator.csv` low-resource CIs were bootstrapped over bn/sw/te/th and
> **cannot be re-pooled to bn/sw/th from the exports** (no per-language operator accuracies) — the
> per-language table and cross-verdict drop te cleanly, but the pooled operator forest needs a
> re-aggregation (§8.4, checklist P0). te is floored on Qwen2.5-7B, so its removal only *strengthens*
> those deltas.

## 8.4 · Blocking gaps before any float is final

1. **Fidelity is almost entirely missing** — only an 11-lang mean in `rank_sweep.csv`. Every
   "weld fidelity to accuracy" element and the fidelity-protection sleeper are **unbuildable** from
   these exports. This is the #1 blocker (see `results_data_checklist.md`).
2. **Pooled operator forest still includes te.** te is now dropped from `tab_perlang` and
   `fig_crossverdict` (per-language, trivially), but `operator.csv`'s pooled low-resource CIs were
   bootstrapped over bn/sw/te/th and **cannot be re-pooled to bn/sw/th from the exports** (no
   per-language operator accuracies). `fig_operator`'s low panel therefore carries a $\ddagger$
   caveat; **needs a re-aggregation export** (`operator.csv` re-run with the low pool = bn/sw/th).
   te is floored on Qwen2.5-7B, so the re-pool only *strengthens* the deltas.
3. **Rank figure lacks controls** — no random-direction floor, no r\*, no CIs, no per-language /
   low-resource overlay; the mean is still over 11 langs (incl. te). The current `fig_rank` is honest
   but thin.
4. **No reasoning tier / reasoning fidelity** — 3 valid non-reasoning models only; the scale-ladder
   and reasoning-split stories are not yet tellable.
5. **Provenance to confirm** — whether these are the test split (assumed; operator CIs suggest so)
   and the per-language n.

## 8.5 · Generated artifacts (this pass)

- `paper/figures/make_figs.py` — regenerates everything from the CSVs.
- `paper/figures/fig_operator.{pdf,png}` · `fig_rank.*` · `fig_crossverdict.*` · `tab_perlang.tex`.
- `paper/sections/results.tex` — honest results prose (operator-led; nulls reported as results).
- `paper/results_data_checklist.md` — the exact missing exports to finalize the section.
