# Paper figures

Place only final, publication-ready figure assets in this directory. The paper
uses `\graphicspath{{figures/}}`, so figure references must not depend on paths
outside `paper/`.

Prefer vector PDF for plots and diagrams. Use high-resolution PNG only when a
vector source is unavailable. Figure PDFs are exempted from the `*.pdf` ignore
rule in `paper/.gitignore` (which exists for LaTeX build output) and are
committed.

Assets here track the current best evidence, not the final paper: `make_figs.py`
regenerates the whole set from `results-formatted/`, and the open gaps are listed
in `../results_data_checklist.md`. Do not hand-edit generated assets, and do not
add one-off pilot outputs that `make_figs.py` does not produce.
