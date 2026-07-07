# Study design decisions (E3 / E4)

Resolves the open questions in [`open.md`](../../open.md): which models, which dataset,
how many prompts (minimum `n`), the train/test split, and sample quality/diversity.
Decision-record style: each entry has the **decision**, the **why**, **alternatives**, and any
**action items**. Companion to [shared_methods.md](shared_methods.md) (which these refine).

## Summary

| Question | Decision |
|---|---|
| Dataset | **MATH** parallel corpus — keep for now (geometry/probe). Watch floor effects for Phase-3 accuracy. |
| Languages | **L = 11**, fixed (`bn de en es fr ja ru sw te th zh`) — matches the paper. |
| Sample size `n` | **Extract once at `n = 512`.** Floor for estimation = 150; smoke tests = 32. |
| Sampling | **Stratified-by-(`level`×`type`), shuffled with a fixed seed** — not first-`n`. |
| Train/test split | **50/50 on problems**, seeded. (60/40 only if Phase-4 high-rank DiffPCA looks noisy.) |
| Generation (Phase 3) | **Subsample `n_gen ≈ 100–200`** held-out problems; full `n` is for extraction/geometry. |
| Models (local, 26 GB MPS) | Scaling ladder ≤ ~8B bf16: **Qwen2.5-Instruct {1.5B, 3B, 7B}** + **Qwen3 {1.7B, 4B, 8B}**. |
| Models (remote GPU) | **14B / 32B** + cross-family (**Gemma**, **Llama-3.1-8B**) + paper's reasoning models. |

---

## D1 — Dataset: keep MATH for now

**Decision.** Keep the parallel **MATH** corpus (`data/parallel_multilingual_math/`, 7500
index-aligned problems per language). Fields available per record: `translated_prompt`,
`level` (`Level 1`–`5`), `type` (7 subjects), `outcome` (gold answer), `solution`.

**Why.** E3 and E4 Phase-0/2/4 are *representation-geometry* and *probe* experiments — they only
need parallel prompts and forward-pass activations. MATH is parallel, index-aligned, and has gold
answers + difficulty/subject metadata, which is everything those phases require.

**Caveat / watch-list.**
- MATH is hard and **Level-5-heavy** (2304/7500 are Level 5). For **Phase-3 generation accuracy**
  — especially small models on low-resource languages (`sw te th bn`) — expect **floor effects**
  that could wash out the "disentanglement helps multilingual accuracy" signal. The paper got that
  signal on **MGSM** (grade-school math), which is easier.
- **Action item (later, not now):** if Phase-3 accuracy floors out, add **MGSM** as a second
  behavioral corpus for the accuracy story while keeping MATH for geometry.

**Resolution (E5).** This is now scoped: MATH stays the **subspace-construction corpus** (it is
parallel and index-aligned, which the subspace estimate requires), while the **behavioral accuracy
story moves to the paper's own benchmarks** — **MGSM** (grade-school math, easier, parallel over
all 11 languages), **M-MMLU** (Global-MMLU, 10 of our languages), and **XWinograd** (5). E4
Phase-3's floor effects at 1.5B on MATH are exactly why: MGSM is the right accuracy corpus, and it
is the primary vehicle for the low-resource claim. See
[E5_multibench_intervention.md §3](E5_multibench_intervention.md#3-benchmarks-and-language-coverage-call-the-gaps-out).
Note the coverage gaps: no single M-MMLU variant covers Thai, and XWinograd covers no low-resource
language — so the low-resource reasoning result lives on MGSM (and partly M-MMLU).

## D2 — Languages: L = 11, fixed

**Decision.** Keep the 11 languages already wired in `config.LANGS`. They match the paper exactly
(high-resource `en es fr de zh ja ru`; medium `th te`; low `bn sw`) and fix `rank = L − 1 = 10`.
No decision needed; recorded for completeness.

## D3 — Sample size `n`: extract once at 512

**Decision.** Do the real extraction runs at **`n = 512`** (→ `n_train = n_test = 256` at a 50/50
split). Use **`n = 150`** as the documented floor for E3 / the rank-10 head-to-head, and **`n = 32`**
for smoke tests only. The corpus has 7500 parallel problems, so 512 is not dataset-limited.

**Why these numbers (what actually binds).** Subspace *estimation* is not the bottleneck — it is
satisfied very early:

- **Alg1 / `none`** estimate a rank-10 subspace from `L = 11` language means; each mean averages
  `n_train` problems, so `n_train ≳ 30–50` already gives stable means.
- **DiffPCA (rank 10)** fits PCA on problem-residualized instances. Residualizing removes one dof
  per problem, leaving `L − 1 = 10` effective rows per problem → **effective sample size ≈
  `n_train × 10`**. Even at `n = 150` that is ~750 rows for a 10-dim fit (~75× oversampling).

So the floor of `n = 150` is comfortable for everything in **E3** and the **rank-10 E4 head-to-head**
(this is also why `shared_methods` says `n ≈ 100–200`). What actually pushes us to 512 is two
*downstream* needs:

1. **E4 Phase-4 high-rank DiffPCA** sweeps ranks `{10,15,20,30,50,100,…}` up to
   `r_max = min(n(L−1), d)`. A stable rank-`r` PCA wants ~10× oversampling:
   `n_train × 10 ≥ 10 × r` ⇒ `n_train ≳ r`. `n = 512` (`n_train = 256`) supports ranks up to ~250
   without the high-rank estimates becoming noise. `n = 150` only reaches ~r ≈ 75 safely.
2. **Tight CIs on sliced comparisons.** Bootstrap CIs scale ~`1/√n_test`. The load-bearing tests
   slice further — paired Alg1-vs-DiffPCA deltas, **per-language low-resource** accuracy (H4) — so
   more held-out problems keep those sub-cell CIs usable. `n_test = 256` is ~1.8× tighter than 75.

**Cost.** Extraction is forward-pass-only (last token), `n × L = 512 × 11 = 5632` prompts per model
— cheap and cached to disk (`data/activations/acts_<model>_n512_<sample>-s<seed>.pt`), so it is a
one-time cost reused by E3, E4 Phase-0/2/4. The expensive axis is generation (see D6), which we
subsample.

**Alternatives considered.** `n = 200` (paper-adjacent, enough for rank-10 + modest Phase-4) — fine
if disk/compute is tight, but caps the rank sweep early. `n = 1000+` — diminishing returns; only
worth it if Phase 4 wants ranks > 250.

## D4 — Sampling strategy: stratify, don't take first-`n`

**Decision.** Select the `n` problems by **stratified sampling over (`level` × `type`)** with a
**fixed seed**, instead of the current first-`n` slice.

**Why.** `corpus.load_parallel` currently takes `data[0:n]` (`src/corpus.py`). The MATH file is not
shuffled and is skewed (Level 5 ≈ 31%, Algebra ≈ 23%), so a first-`n` slice can over/under-represent
difficulty levels and subjects — exactly the "quality/diversity" worry in `open.md`. Stratifying
guarantees the train and test splits both span the difficulty/subject range, which matters for: the
per-language/per-pair structure in E3 (H3), the content probe in E4 Phase-2 (predicting subject /
answer bucket needs subject spread), and avoiding a difficulty-confounded train/test split.

**Status: implemented.** `corpus.stratified_indices` / `corpus.select_problem_indices` do
proportional (largest-remainder) `level × type` sampling, wired through
`load_parallel(..., indices=)` and `extract.load_or_extract_acts`. **Stratified is now the
`Config` default** (`sample="stratified"`, `strata_keys=("level","type")`, seeded by
`Config.seed`); `sample="first"` keeps the legacy slice. Index-alignment across the 11 languages
is preserved (one selection reused for all), and the chosen indices + labels are persisted in the
activation cache's `…​.meta.json` sidecar (`extract.load_acts_meta`). The activation cache key now
encodes sampling + seed (`acts_<model>_n<n>_<sample>-s<seed>.pt`), so legacy first-`n` caches are
never silently reused as if stratified.

## D5 — Train/test split: 50/50 on problems

**Decision.** **50/50** split on *problem indices* (never let a problem's 11 translations straddle
the split), seeded — as the E3 notebook already does (`split_problems(n, frac=0.5)`).

**Why.** 50/50 balances two competing needs: DiffPCA (esp. high-rank, Phase 4) wants enough *train*
problems to estimate; the bootstrap wants enough *test* problems for tight CIs. At `n = 512` both
sides get 256, which is plenty for each. Splitting on problems (not rows) is required so the held-out
evaluation is leakage-free (`shared_methods` §7).

**Alternative.** 60/40 or 70/30 (more train) — only adopt if Phase-4 *high-rank* DiffPCA estimates
look unstable on held-out data; the cost is wider test CIs. Keep 50/50 as the default "fair fight".

## D6 — Generation budget (Phase 3): subsample

**Decision.** Run **generation** (E4 Phase 3 swap/ablate behavior) on a **subsample of
`n_gen ≈ 100–200`** held-out problems, not the full `n_test = 256`.

**Why.** Generation is the only expensive axis (multi-token decode × 11 languages × α sweep ×
models). Extraction/geometry uses the full `n`; behavior does not need it, and 100–200 problems give
adequate per-language accuracy CIs. Keep the subsample seeded and stratified (D4) so it stays
representative, and reuse the *same* subsample across subspaces/models for paired comparisons.

## D7 — Models

**Hard constraint.** This machine is **Apple Silicon / MPS with ~26 GB unified memory**
(`get_device()` prefers MPS). In bf16 that caps locally-runnable models at roughly **≤ 8B**
(7B/8B ≈ 14–16 GB weights + activations + OS is tight but works with small batches; **14B ≈ 28 GB
does not fit**; 27B/32B and MoE 30B-A3B are far out of range). **Quantization is discouraged** for
this study — it perturbs the residual stream we are measuring; if ever used, treat it as a separate,
labeled condition, not a drop-in for the bf16 models.

**Decision — local scaling ladder (runs on this Mac).**
A clean within-family size axis, all instruction-tuned, all multilingual, all ≤ 8B:

- **Qwen2.5-Instruct:** `1.5B` (current default), `3B`, `7B`
- **Qwen3 (Instruct / Thinking):** `1.7B`, `4B`, `8B`

This subsumes the paper's non-reasoning set (Qwen2.5 3B/7B, Qwen3 1.7B/4B/8B) and gives two parallel
ladders (Qwen2.5 vs Qwen3) to ask "does the language subspace sharpen with scale / with a newer base?"

**Decision — remote GPU (defer until a box is available).**
For the large/reasoning models and cross-family replication, rent a GPU (single A100/H100 is enough
for ≤ 32B); do **not** attempt these on the Mac:

- **Scale-up, same family:** Qwen2.5-`14B`/`32B` or Qwen3-`14B`/`32B`.
- **Cross-family generalization:** **Gemma-2-27B-it** (or Gemma-3-27B-it) and **Llama-3.1-8B-Instruct**
  — Llama-3.1-8B is small enough to *also* run locally for a cheap cross-family check.
- **Reasoning models (paper parity):** DeepSeek-R1-Distill 7B/14B, GLM-Z1-9B, QwQ-32B (thinking).

**Corrections to the `open.md` draft.** The draft listed "Qwen 1.5B, 3.5B, 7B, 30B; Gemma 27B":
- **"3.5B" does not exist** — nearest are Qwen2.5-`3B` or Qwen3-`4B` (use one of these).
- **"30B" / "Gemma 27B" are not locally feasible** on 26 GB MPS (need quantization, which confounds
  the geometry) — move them to the remote-GPU tier.

**Why this set.** (1) Matches the paper for replication; (2) a clean parameter-scaling axis within a
family; (3) a cross-family check (Gemma/Llama) so findings aren't Qwen-specific; (4) every "local"
model is feasible in bf16 on this hardware; (5) keeps reasoning vs non-reasoning as a labeled axis.

**Practical note.** The pipeline is already model-agnostic: `n_layers` and `d` come from the
activations, `mid = n_layers // 2`, `rank = L − 1`, and the random floor `rank/d` rescales per model.
Swapping models is just `Config(model_name=...)`; caches are keyed by model + `n`.

---

## Still open

- ~~**MGSM as a second corpus** for the Phase-3 accuracy story (only if MATH floors out) — D1.~~
  Resolved by **E5**: MGSM / M-MMLU / XWinograd are the behavioral benchmarks; MATH is the
  subspace-construction corpus. See [E5_multibench_intervention.md](E5_multibench_intervention.md).
- ~~**Implement the stratified sampler** and persist chosen indices with the cache — D4.~~ Done.
- **Secure a remote GPU** before committing to the 14B–32B / reasoning-model tier — D7.
- **Thinking vs non-thinking** for Qwen3: the paper uses Thinking mode; decide whether E3/E4 extract
  from the thinking trace or the final answer (affects which tokens' activations we read).
