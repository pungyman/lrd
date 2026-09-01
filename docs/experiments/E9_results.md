# E9 — read-out: no dot dominates, and no frontier either

**Jobs 293923 / 293924 / 293992, read out 2026-08-25.** The grid phase is `COMPLETED rc=0`,
**5h11m** on one A100-80GB, **418/418 shards** (38 conds × 11 languages), **104,500 generations**,
engine `vllm`, generation cap **512**. Design and the rules for what counts as a result:
[`../workshop/tradeoff_grid.md`](../workshop/tradeoff_grid.md).

| phase | job | outcome |
|---|---|---|
| `calib` | 293923 | rc=0, 14:01. 407 rows = 37 arms × 11 langs; dose solve exact to 4.6e-16; 19 edit-sets frozen to `e9_specs/` (82 MiB). |
| `smoke` | 293924 | rc=1 **VERDICT FAIL — the gate was wrong, not the pipeline.** Rewritten to McNemar; re-run PASS.
  See the 2026-08-24 decision in [`campaign_status.md`](campaign_status.md). |
| `grid` | 293992 | rc=0. The run above. |

**Artifacts.** Committed: `results/E9/Qwen2.5-7B-Instruct/E9_grid_{agg,dots}_*.csv` and
`E9_calib_*.csv`, plus the derived `results/E9/joint_{perlang,pooled}_*.csv` and `joint_summary.csv`
(38 arms × 3 pools, cluster-bootstrap CIs, Holm, truncation gate). **HF only** — the per-item dumps
are gitignored, being over GitHub's per-file limit: the 418 shards under
`results/E9/Qwen2.5-7B-Instruct/e9_grid/`, `results/E9/items/Qwen2.5-7B-Instruct__all.csv` (104 MB),
its `E9_grid_items_*` twin, and `e9_specs/` (19 `.pt` edit-sets). All in
`MO-AI-Research/LRD-E7-prajna`. Figures: `paper/workshop/figures/E8/fig_tradeoff_grid_Qwen2.5-7B`
and `fig_dose_response_Qwen2.5-7B`, both `.pdf`/`.png`, both from `make_figs_e8.py` despite being E9
results.

## The short version

On its own terms the grid answers its question: across 37 arms × 11 languages = **407 cells, no dot
dominates the untouched model**. That is the claim the paper needs and the grid supports it.

But the *shape* it was built to find is not there. The spec expected a frontier — spend fidelity,
buy accuracy — and there is none: the two axes fall **together**. That finding is real for this
grid, and it is also **partly an artifact of this grid's own design**. E9 moves λ as a single dose
ladder, one α scaling both bands, so the ablate:re-inject ratio is pinned at −1:1 in all 407 cells
and only the diagonal of the (λ_mid, λ_high) plane is ever sampled. The later `lamgrid` sweep (job
297691) moved the two bands independently and *did* find a trade-off along the axis E9 could not
reach. Read the no-frontier result as a statement about the diagonal, not about the operator family.

## What actually ran

37 arms plus `clean`, across six families — {Alg1, DiffPCA} × {projection, LEACE, Wiener} — with
rank and dose swept one axis at a time around Zhao's centre (rank 10, published global λ), the layer
band held at Zhao's schedule throughout. All 11 languages, 250 problems each, 8-shot.

Two design details that showed up in the artifact exactly as specified: Alg1 caps at rank L−1 = 10
so `r=32` exists for DiffPCA only, and Alg1 × Wiener has no rank axis at all, giving 6 / 6 / 4 / 7 /
7 / 7 cells per family. **Nothing clamped** — all 418 cells came back `clamped=False`, against the
n=512 pilot's prediction that `diffpca × wiener` on `bn` would, so the ringed-marker convention in
the figure never fires.

## The read-out

Clean pools to **0.628 accuracy / 0.998 fidelity / 0.132 truncation** (macro-mean over the 11
languages, the unweighted per-language mean that matches Zhao's Table 1 AVG).

**On the joint metric — correct *and* answered in the asked language — 34 of 37 arms lose**, from
−0.0015 to −0.5698. Three are nominally positive (+0.016, +0.003, +0.003) and only one of those has
a CI excluding zero. Clean joint is 0.6262.

**There is no trade-off.** Regress Δaccuracy on Δfidelity across all 407 cells: slope **+0.0796,
r = +0.168**. *Positive* — a trade requires them to move in opposition. Classifying arms by what
they do to both axes (ε = 0.02 on each):

| what the arm does | arms (of 37) |
|---|---|
| spends fidelity, accuracy flat — pays and gets nothing | **17 (46%)** |
| loses fidelity *and* accuracy | 13 (35%) |
| no-op on both | 5 (14%) |
| **trades** — accuracy up, fidelity down | **2 (5%)** |

The two that trade are `alg1_proj` at rank 10, rungs 0.5 and 1.0 — **Zhao's published recipe and its
half-dose neighbour**. The published configuration is the one place in a 37-arm sweep where the
advertised effect appears at all, and it costs ~20 points of fidelity for 2–3 points of accuracy.

More than half the grid does nothing: **53.8% of cells keep fidelity ≥ 0.99**, with a median
accuracy change of −0.004. That is the pile-up at the right edge of every panel in the scatter.

The dose ladder confirms it independently and is the reason `fig_dose_response` exists: in **all six
families** both curves fall from the lightest rung to the heaviest, and **0 of 6 trade end-to-end**.
A scatter cannot show the absence of a frontier, because absence has no shape.

### The substitution target is Chinese

Tracing `output_lang` on off-target responses: `alg1_leace_r10_d100` loses fidelity on **English
only** (0.144) and sends it to `zh` 100% of the time; `alg1_proj_r10_d050` sends bn/ru/sw/ja to `zh`
at 96–100% (`de` is the exception, → `es` at 91%); `diffpca_proj_r10_d200` sends everything to `zh`
at 90–100%.

The cleanest form of this is visible in the figure as a degenerate panel. **Minimum fidelity across
all 38 conds, per language: `zh` 0.996** — against `de` 0.000, `en` 0.012, `bn`/`ja`/`sw` 0.020.
Chinese is never substituted away, because Chinese is what everything else is substituted into. It
is also the model's second-best language (clean `zh` 0.812, behind `en` 0.872), which is why
accuracy sometimes rises: the substitution moves items into a language the model is good at.

This is not confined to representation surgery — the C3 prompt control finds the same attractor
from *prompting alone* (`en_cot` is off-target on 59.2% of items, 63% of that mass `zh` not `en`).
See the `c3` section of [`campaign_status.md`](campaign_status.md).

### The one arm that appears to win

`e9_alg1_proj_r1_d100` gains on joint: **+0.0160, 95% CI [+0.0044, +0.0276]**, accuracy 0.645 at
fidelity 0.993. That is precisely the falsifier that
[`../workshop/paper_thoughts.md`](../workshop/paper_thoughts.md) names — a dot up and to the right
of the reference.

**It should not be leaned on in either direction.** The Holm-corrected p straddles the line: the
committed table (`E8_BOOT=4000`, two references) gives **0.045**, a throwaway run at `E8_BOOT=800`
with one reference gave 0.063. A conclusion that flips on bootstrap configuration is not a
conclusion.

The mechanical argument is the one that carries weight. The arm **flips 294 items (10.7%) to net
46**. Its four sibling rank-1 arms churn the same 8.8–12.3% and net between −0.003 and +0.003. With
b+c ≈ 294 discordant pairs the null SD of (b−c) is √294 ≈ 17 items ≈ 0.006 in accuracy units, so
+0.0167 is under 3 SD of pure reshuffling. Greedy decode is chaotic (Corrections #2): a near-zero
edit still moves ~10% of items with no effect present. It is chaos, not a result — but it is in the
CSV and a reviewer will find it, so the paper must address it rather than let it be discovered.

**A methodological note worth carrying:** the problem-cluster bootstrap does *not* capture decode
chaos. It resamples problems while treating each item's outcome as fixed given the arm, so for
near-no-op arms the real uncertainty is wider than the interval says. The rank-1 family's spread
(SD 0.0074) is the better empirical noise floor, and it is what `fig_tradeoff_grid` draws as a band.

## What this does not support

- **Any claim that the linear-edit family cannot trade.** E9 sampled only the −1:1 diagonal. The
  `lamgrid` sweep found accuracy rising monotonically as re-injection deepens at fixed `λ_mid`
  (`diffpca` at `λ_mid=0.4`: 0.480@0.709 → 0.526@0.495 as `λ_high` goes −0.1 → −0.4), and found the
  **no-ablation cells dominating outright** for `diffpca`. E9 could not have seen either.
- **Anything about `te` or `bn`.** At the 512 cap clean `te` truncates on **78.8%** of items (mean
  490 generated tokens) and `bn` on **36.8%** — confounded *before* any intervention lands.
  **112 of 407 cells fail the repo's own truncation gate** (|Δtrunc| > 0.05 vs their own clean
  reference); they are drawn hollow in the figure for that reason. This is the counterexample to
  Corrections #7's "512 is the repo default; err high" — for these two languages it is not high.
- **The rank-32 "collapse".** The first-pass read called 0.107–0.229 a capability collapse. It is
  truncation: `diffpca_proj_r32_d100` runs **0.894** truncation. Those three dots measure the token
  cap.
- **Differencing against any 1024-cap run.** C3 (295383, 297712) and `lamgrid` all moved to 1024.
  E9's 0.628 clean is at 512 and is not comparable (Corrections #5, #7).
- **A dev/test split.** There is none in the grid, deliberately. It must be stated as a limitation,
  not hidden.

## Superseded

The first-pass read in [`campaign_status.md`](campaign_status.md) said **"No arm buys accuracy."**
That is not what the numbers say — **twelve arms sit above clean on accuracy**, and
`alg1_proj_r10_d050` is +0.0295 surviving Holm (McNemar p = 1.2e-4). The defensible claim, and the
one already in `paper_thoughts.md`, is that **no dot dominates the reference dot**; on the joint
metric that holds.
