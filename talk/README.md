# Multi-LLL 2026 talk: Beyond Accuracy

The deck is `BeyondAccuracy_MultiLLL2026_talk.pptx`: 25 slides (the last, an untimed reference list), from motivation through the subspace
derivations and the capture, remove and improve results to limitations and future directions. Its notes
budget 16:00 for the 17-minute slot. `WITH_RESULTS=1` adds back the older takeaway and scope slides. It is the copy submitted to the program chair, so it has no backup
slides. Building with `WITH_BACKUP=1` appends eight untimed backup slides for a personal Q&A copy. Building with
`PRESENTING=1` writes `BeyondAccuracy_MultiLLL2026_talk_PRESENTING.pptx`, the copy to run in Presenter View: the
same slides, with notes cut down to a time cue, the script and the Q&A bullets (no sources or drafting remarks).
Keep it for yourself; send the program chair the plain build. Building with `PUBLIC=1` writes `BeyondAccuracy_MultiLLL2026_slides.pptx`, the copy
for the public website: notes are the spoken script only, with no time cues, Q&A prep, sources or drafting remarks. It is a draft for a
first review pass, generated rather than hand-built, so that every chart stays traceable to a
released file. Small wording or layout fixes can be made directly in PowerPoint. Changes to a chart
or a number should go through the build, or the next rebuild will silently overwrite them.

## Where the numbers come from

`build/prep_data.py` reads only the public release (github.com/pungyman/BeyondAccuracy) and writes
`build/deck_data.json`. Each slide's notes end with a SOURCES line naming the CSV or JSON behind it.
The build refuses to run if the counts the prose depends on change: 37 arms, 12 with an accuracy
gain, 3 with a joint gain, and capture ranges of 41–61% (MATH) and 24–46% (MGSM). If a release file
changes, re-run the script and re-read the affected slide's notes. Do not edit the JSON by hand.

## Rebuilding

From the repo root, with a checkout of the public release at `$REL`:

```bash
python3 -I talk/build/prep_data.py "$REL" talk/build/deck_data.json
python3 -I talk/build/make_equations.py        # needs pdflatex (newtx) and pdftocairo
(cd talk/build && npm install pptxgenjs@3.12.0)
NODE_PATH=talk/build/node_modules PPTX_SKILL=<pptx skill dir> node talk/build/build_deck.js
python3 -I talk/build/postprocess_charts.py talk/BeyondAccuracy_MultiLLL2026_talk.pptx talk/build/chart_styles.json
```

`postprocess_charts.py` needs `lxml`. It applies what pptxgenjs cannot express: per-series dash and
marker styles, gaps in scatter series, and scatter tick labels at the plot edge. The build script
prints a per-slide timing table, comparing word counts with each slide's budget.

## Deliberate choices worth revisiting

- Slide 11's Swahili responses are invented for teaching and labeled as such on the slide. The
  public release ships aggregates only, so it contains no real response to show.
- The LoRA remark from the planning recording is not on any slide. It appears only as a bracketed
  optional line in slide 16's notes, because it comes from separate co-author work
  (`origin/lrl-math-mech`), not from this paper.
- Slide 15 reports the lower-resource pool next to the 11-language headline (+1.40, CI −0.80 to
  +3.60). The talk opens on low-resource languages, and the significant +1.60 holds only when the
  pool is all 11 languages.
- The derivation slides' equations are LaTeX-rendered images (`build/eq/`), not editable PowerPoint
  equations. Each image's alt text carries its LaTeX; edit `make_equations.py` and rebuild to change one.
