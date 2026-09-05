# Numbers the paper quotes

One script per beat of [`docs/workshop/story_2026-09-05.md`](../../../docs/workshop/story_2026-09-05.md),
each writing a `.json` (everything it computed) and a `.md` (the part a human reads) beside itself.
Both are committed.

The point is that **no number reaches the LaTeX except through a file in here**. The failure this
directory exists to prevent has already happened twice in this paper: an n=512 figure quoted out of
`E3_results.md` prose into an n=7500 context, and a 256-token-cap pilot number carried into a
1024-cap section. Prose about results is not a source for results.

Each script names its input CSVs and the CLAUDE.md Corrections entry that bears on them, in its
module docstring. Run them from the repo root.

| script | beat | inputs |
|---|---|---|
| `b5_geometry.py` | B5 -- capture of held-out translation vectors | `results/E3/<tag>/E3_rank_sweep_{math,mgsm}_<tag>_n7500.csv` |
| `b6_probes.py` | B6 -- frozen and retrained language probes | `results/E10/<tag>/E10_probe_erasure_<tag>.csv` |
| `b8_grid.py` | B8 -- the intervention grid at the operating point | `results/E9/<tag>/E9_grid_dots_<tag>.csv`, `results/E9/joint_{perlang,pooled}_<tag>.csv` |
| `b9_prompt_control.py` | B9 -- the prompt control against the intervention | `results/E8/<tag>/E8_promptctl_table_<tag>.csv`, `results/E8/promptctl_agg_<tag>.csv` |

When a run lands that changes an input, re-run the script and commit the regenerated pair; do not
hand-edit either output.
