# Workshop paper — "language substitution"

Draft for the workshop submission described in
[`docs/workshop_proposal_and_plan.md`](../../docs/workshop_proposal_and_plan.md).
Kept separate from the AAAI project in `paper/` so neither clobbers the other.

**Venue not yet fixed.** `main.tex` is deliberately venue-neutral (plain `article`); nothing in
`sections/` uses a template-specific command, so switching to the ACL style is a preamble edit.

## Two versions

- **`main.tex` + `sections/` — the short version** (current target). The page-limited body
  (abstract → conclusion) **ends on page 4**, verified from `main.aux`. `main.tex` now renders two-column 10pt at approximately ACL geometry
  (16 x 24.7 cm text block, 0.6 cm gutter) so the page numbers you see are the ones that count;
  swap in the venue's own `.sty` when the venue is fixed. Limitations, ethics, references and the
  appendix sit after the conclusion and, by ACL convention, outside the limit — confirm the venue
  follows that convention before relying on it.
- **`main_long.tex` + `sections_long/` — the 8-page version** it was cut from (~5.7k words),
  kept for a venue with more room or for the archival/arXiv copy.

Cut in two passes, 5.7k → 2.65k → 1.9k words. What moved: `background` folded into `setup`; the
bound section (931 words) became one paragraph at the end of `selection`, with the oracle patch,
clamp factorial and difference-in-differences all in the appendix; Table 1 to the appendix; the
`shrink` control dropped from Figure 1 (still named in the text); operator formulas replaced by
one-line descriptions. Nothing that carries a claim was removed — only supporting detail and
methodological hedging.

## State (2026-08-18)

| § | file | status |
|---|---|---|
| abstract | `sections/abstract.tex` | drafted |
| 1 Introduction | `sections/introduction.tex` | drafted |
| 2 Setup | `sections/setup.tex` | drafted (background folded in) |
| 4 Results (joint metric) | `sections/results.tex` | drafted — from A1 |
| 5 Selection / frontier | `sections/selection.tex` | drafted — from B1; test-side B2 pending |
| 6 Prompt control | — | **pending C3 (GPU)** |
| 5 Conclusion | `sections/conclusion.tex` | drafted |
| Appendix | `sections/appendix.tex` | Table 1 + oracle bound + clamp factorial + DiD |
| 8 Reproducibility note | — | **pending D1/D2 (GPU)** |
| 9 Limitations + ethics | `sections/limitations.tex` | drafted |

The two pending sections (§ prompt control, § reproducibility note) are GPU-gated. Adding both to
the 4-page version would need roughly 600 words of further cuts, or a move to the 8-page variant.

## Register (second pass, 2026-08-18)

The first draft read as an internal memo rather than a paper. Four things were wrong and are now
fixed; do not reintroduce them.

1. **It cited nothing** — zero citations against a 16-entry `references.bib`, referring to the work
   under examination as "the original work". Now cited throughout, and the method is named.
2. **Section titles asserted conclusions** ("The gains are language substitution", "It is not the
   tuning"). Now `Introduction / Experimental setup / Results / Analysis / Conclusion`.
3. **Meta-commentary about its own honesty** ("that is the honest reading", "the counterweight to
   our own claim", "the argument rests on…"). Removed. Findings are reported, not defended.
4. **Reviewer-dialogue and rhetorical questions** ("The obvious objection is… the criticism might
   dissolve", "Would a better subspace help?"). Rewritten as statements.

Em-dash asides were the surface symptom of (3) and (4) and mostly went with them.

## Layout notes (do not undo these)

- The per-language table is a `table*`, not a `table`: six columns of `0.90 (0.90)` cells overflow
  a single 7.6 cm column by 171 pt.
- Both `figure*` floats are declared one section **earlier** than the text discussing them. A
  full-width float can only sit at the top of a page, so it has to be queued before that page
  starts filling. They currently land on pages 3 and 4 against references on page 2.
- `\dbltopfraction` and friends are relaxed in `main.tex` for the same reason.
- Figure 1's legend is derived from the arms actually plotted. Hard-coding it advertised an
  "energy-matched control" mark that no longer appears.
- Figure 2 uses **shared** axis labels (`supxlabel`/`supylabel`), not per-axis ones: a two-line
  per-row y-label collides between rows once the bottom margin is tightened. Its y-limit is
  deliberately below the data minimum, reserving a clear band for the per-panel annotation, which
  also carries an opaque backing.
- No em-dashes anywhere. They were the surface tic of the memo register; if a rewrite reintroduces
  them it is probably reintroducing the asides too.

## Regenerating the floats

Every number in a figure or table is generated from `results/E8/` — none are typed by hand.

```bash
python scripts/e8_joint_metric.py                      # A1 -> joint_*.csv
python scripts/e8_lambda_reselect.py                   # B1 -> lambda_reselect_*.csv
python scripts/e8_glotlid_rescore.py                   # A2 -> glotlid_*.csv (needs models/glotlid)
python paper/workshop/figures/make_figs_e8.py          # fig_joint, fig_frontier
python paper/workshop/figures/make_table_e8.py         # tab_perlang.tex
cd paper/workshop && pdflatex main.tex && pdflatex main.tex
```

## Claims that still need their experiment

`sections/selection.tex` closes by predicting that fidelity-locked strengths land at or below the
unmodified model on test (B2). If B2 contradicts it, that paragraph and the §5 quote box must
change — they are the only forward-looking claims in the draft.
