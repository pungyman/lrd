# Workshop paper — "language substitution"

Draft for the workshop submission described in
[`docs/workshop_proposal_and_plan.md`](../../docs/workshop_proposal_and_plan.md).
Kept separate from the AAAI project in `paper/` so neither clobbers the other.

**Venue not yet fixed.** `main.tex` is deliberately venue-neutral (plain `article`); nothing in
`sections/` uses a template-specific command, so switching to the ACL style is a preamble edit.

## State (2026-08-18)

| § | file | status |
|---|---|---|
| abstract | `sections/abstract.tex` | drafted |
| 1 Introduction | `sections/introduction.tex` | drafted |
| 2 Background | `sections/background.tex` | drafted |
| 3 Setup | `sections/setup.tex` | drafted |
| 4 Results (joint metric) | `sections/results.tex` | drafted — from A1 |
| 5 Selection / frontier | `sections/selection.tex` | drafted — from B1; test-side B2 pending |
| 6 Prompt control | — | **pending C3 (GPU)** |
| 7 The bound | `sections/bound.tex` | drafted — from the existing estimator panel |
| 8 Reproducibility note | — | **pending D1/D2 (GPU)** |
| 9 Limitations + ethics | `sections/limitations.tex` | drafted |

13 pages at single-column 11pt ≈ 6.5–7 pages two-column; ~5.7k words. Adding §6 and §8 puts it
at roughly the 8-page limit, so `bound.tex` and `limitations.tex` are the trim candidates.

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
