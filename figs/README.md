# Experiment scratch figures

Notebook output, **not** paper assets — the paper's figures live in
[`paper/workshop/figures/`](../paper/workshop/figures/) and are styled for print.

Deliberately flat. Each notebook writes here through its own
`fpath(stem) -> FIG_DIR / f"{stem}_{TAG}.png"` helper, so filing these into subdirectories would
mean editing every notebook — and the notebooks are re-executed on Prajna, where a path change is
a job failure at the end of a long run. The prefix is the index instead:

| prefix | notebook | what |
|---|---|---|
| `E3.1_rho_vs_layer` | `04_E3_residuals` | ρ vs layer at **fixed rank 10** — predates rank being an axis. For ρ vs layer *vs rank*, use `paper/workshop/figures/E3/`. |
| `E3.2_pair_heatmap` | `04_E3_residuals` | per-pair ρ at three depths. The bright en/zh cross at the trough is here. |
| `E3.3_perlang_heatmap` | `04_E3_residuals` | per-language ρ vs layer (mean over the 10 pairs touching that language). |
| `E3.4_mean_vs_perprompt` | `04_E3_residuals` | mean steering vector vs per-prompt residual — the H4 gap. `alg1`'s mean-vec line is 1.0 by construction. |
| `E4.*` | `06_E4_*` | DiffPCA geometry, frontier, λ and per-language accuracy (1.5B). |
| `E5.*` | `08_E5_*`, `09_E5_figures` | Figure-1 clone, low-resource, rank curve, λ frontier. |

The model tag is the suffix; `_n<N>` where present is the construction-corpus size. **Always take
a number from the CSV at the matching `n`, never from a figure or from prose** — the `n=512` and
`n=7500` curves differ enough to have caused two documented corrections.
