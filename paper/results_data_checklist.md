# Results data checklist — what's missing to finalize the section

Status of `results-formatted/` (greedy, non-reasoning tier; **3 valid models**: gemma-2-2b,
Qwen2.5-3B, Qwen2.5-7B — Llama-3.1-8B and Mistral-7B excluded for language-coverage; Telugu dropped
from the low-resource pool, now bn/sw/th; see §8) against the floats in
`results_presentation_plan.md` §8. Ordered by how much it blocks a publishable results section.

## P0 — blockers (a claim in the paper currently cannot be evidenced)

- [ ] **Per-arm, per-language response fidelity.** Present only as an 11-lang *mean* in
  `rank_sweep.csv`. Needed for: the "operators raise accuracy **at no cost to fidelity**" half of H4
  (the entire point of the operator claim), the fidelity-protection reading, and fidelity-in-cell in
  `tab_perlang`. **Export:** a `fidelity` column alongside `accuracy` for every arm × language in
  `H2H.csv` and `operator.csv` (i.e. `evaluate.aggregate`'s `response_fidelity`). Until this lands,
  `fig_operator` and `tab_perlang` are accuracy-only and the headline claim is half-supported.
- [ ] **Re-pool the operator matrix over bn/sw/th (te excluded).** Telugu is now dropped everywhere
  it can be computed per-language (`tab_perlang`, `fig_crossverdict`), but `operator.csv`'s pooled
  low-resource Δ + bootstrap CIs were computed over bn/sw/te/th and **cannot be re-pooled from the
  exports** (no per-language operator accuracies). **Action:** re-run the aggregation with the
  low-resource pool = bn/sw/th and re-export `operator.csv`; then `fig_operator`'s low panel drops its
  $\ddagger$ caveat. te is floored on Qwen2.5-7B, so this only *strengthens* the deltas. (Also worth
  a `H2H.csv`/`operator.csv` per-language accuracy export so any pool can be re-derived downstream.)

## P1 — needed for the floats as designed

- [ ] **Rank-sweep controls.** `rank_sweep.csv` is a single mean curve. `fig_rank` wants: the
  per-rank re-tuned **random-direction floor**, the dev-selected **r\***, per-rank **CIs**, and a
  **low-resource-pool** overlay. **Export:** `rankcurve` with `acc_random`, `rankfloor_perlang`,
  `rstar`, and a low-pool column (the artifacts nb08 §4/§4a already define).
- [ ] **Per-language CIs for H2H.** `H2H.csv` has point deltas only; `tab_perlang` daggers and any
  per-language significance claim need the paired bootstrap CI per language (not just the pooled
  high/low CIs in `operator.csv`).
- [ ] **`alg1_paperfixed` row.** The "we beat the reference fixed schedule" claim (nb07) is absent
  from these exports. **Export:** the `alg1_paperfixed` condition per language into `H2H.csv` so it
  can be a row in `tab_perlang`.
- [ ] **Dose column** on operator arms (`operator.csv`) — to defuse the 10–40× edit-energy confound
  in `fig_operator`'s caption / an appendix dose-frontier. Currently not present.

## P2 — needed to tell the scale / breadth story

- [ ] **The reasoning tier** (Qwen3-1.7B/4B/8B, GLM-Z1-9B, R1-7B/14B) and their **reasoning
  fidelity**. Without them there is no 13-model ladder and no reasoning/non-reasoning split, so the
  deferred `fig:span-scale` scale-crossover forest stays deferred.
- [ ] **Recommended-sampling variants** (`results-recommended/`, per the folder README) — to confirm
  the greedy-tier reads are not decode-artifacts.
- [ ] **Geometry CSVs (E3 ρ) for figure regeneration.** Only rendered PNGs are in the folders. To
  rebuild `fig:geometry` with a multi-model trough overlay or the 11×11 pairwise heatmap, export the
  per-(layer, pair) ρ table.

## P3 — provenance to confirm (not missing, just unverified)

- [ ] Confirm these are the **test** split (assumed; the operator bootstrap CIs suggest so) and the
  per-language **n** (125 test items?).
- [ ] Confirm the `operator.csv` low pool's exact membership (bn/sw/te/th as exported) — needed to
  size the re-pool above.

---

### What is already sufficient (no action)

- H1 geometry (E3.1 / E3.3 renders) — enough for `fig:geometry` on all 3 valid models.
- H4 operator **accuracy** deltas with CIs (`operator.csv`) — enough for `fig_operator` acc panel
  (low pool still te-inclusive; see P0 re-pool).
- H3 rank **accuracy** curves (`rank_sweep.csv`, gemma + Qwen2.5-7B) — enough for `fig_rank` (thin).
- H5 cross verdicts (`crossverdict.csv`) — enough for `fig_crossverdict` (te column dropped).
- H2 per-language **accuracy** (`H2H.csv`) — enough for `tab_perlang` (acc-only, te row dropped).
