# E7 — the execution flow, end to end (what actually runs, in what order, and why)

**Purpose.** [E7_diffpca_x_operator.md](E7_diffpca_x_operator.md) is the *design*;
[E7_results.md](E7_results.md) is the *ledger*. This document is the missing middle: given one
model of the 13-model ladder, **precisely what sequence of computations executes, on which data,
tuning what, reporting what** — so you can predict and audit a multi-GPU run rather than reverse-
engineer it from logs. Everything here was verified against the code on branch `shaanil`
(2026-07-17; re-verified 2026-07-18 by the pre-launch doc-vs-code audit, whose fixes are folded
in below), not restated from the design docs; file/function references are the ground truth.

---

## 0 · The mental model in one paragraph

Zhao et al. showed you can raise multilingual MGSM accuracy by *removing a "language subspace"*
from the residual stream while the model reads the prompt. That intervention has two independent
ingredients: **which subspace you remove** (the *span*: Alg1's language-mean span vs our DiffPCA
residual span, raw or angular, at some rank), and **how you remove it** (the *operator*: hard
orthogonal projection vs LEACE-style whitened-oblique erasure vs Wiener soft shrinkage). E5 swept
the span with the operator fixed; E6 swept the operator with the span fixed; **E7 runs the outer
product on every ladder model — including the two cross cells that inject the DiffPCA span into the
gentle operators — and asks whether span-quality and operator-quality compound, are redundant, or
interfere.** Everything else in the pipeline (trough measurement, λ tuning, dev/test hygiene,
fidelity guards, dose logging) exists to make that one comparison fair and publishable.

---

## 1 · What exists before anything runs

Three data objects, three non-negotiable roles ([E7 §2](E7_diffpca_x_operator.md#2-data-role-discipline)):

| object | contents | role |
|---|---|---|
| **Banked activation cache** (S3 → `data/activations/acts_<tag>_n7500_stratified-s0.pt` + `.meta.json`) | `{lang: (7500, n_layers, d)}` — final-prompt-token residual activations of the same 7500 parallel-MATH problems in all 11 languages (`bn de en es fr ja ru sw te th zh`), extracted **thinking-OFF**, one forward pass, never re-extracted | **Construction.** Every span, covariance, operator, and dose table is fit on this. It is benchmark-disjoint — that disjointness (not a MATH-internal split) is what protects the reported deltas. |
| **MGSM** (`juletxara/mgsm`, 250 test items/lang, 11 langs) | loaded per lang with the native 8-shot exemplars from its own train split; `split_dev_test(dev_frac=0.5, seed=0)` splits **on item id** → **125 dev / 125 test per language**, frozen for all time | **Dev** = the only place λ/bands/rank selection ever looks. **Test** = report-only; nothing tunes on it. |
| **Model registry** (`src/models.py`) | per-model facts: `is_reasoning`, decode policy, token cap, `angular="forced"` (the 4 massive-activation models), fit strategy | Pins the G2 decision **before** the run (no runtime guessing) and the decode protocol per tier. |

Notes that matter operationally:

- `E5_TASKS=mgsm` (the E7 run mode) is the **default in both wrappers** (2026-07-18):
  `src/benchmarks.py` narrows `TASKS` **once at import** for every phase — nb06/07/08 and
  `e6_phase2` all see MGSM only. A caller's export overrides (`E5_TASKS=mgsm,mmlu,xwinograd`
  restores the full MGSM generative + M-MMLU/XWinograd likelihood set); only a direct
  `e5_scaleout.py` launch still sees the unset-→-full-set default.
- `cfg.rank = L − 1 = 10` — the Alg1 structural cap and the rank-matched operating point.
- The 4 `angular="forced"` models (Qwen2.5-7B, Qwen3-8B, R1-7B, R1-14B) never build a raw-DiffPCA
  span; every raw arm and raw cross silently disappears for them **by design** (the collapse is the
  finding).

---

## 2 · The intervention mechanism (one substrate under every arm)

All arms — projection, gentle operators, crosses, controls — are the *same* runtime object:

1. **A per-layer edit.** Either a `(d, 10)` orthonormal basis `M_s` (projection arms) or a factored
   `AffineEdit` (everything else). The unified form is
   `h ← h − λ·δ(h)`, with `δ(h) = diag·z + (z@V)@Uᵀ + b`, `z = h − c`
   ([intervene.py:146](../../src/intervene.py)); the code's form also carries an optional full-rank
   `z@denseᵀ` term that no E7 arm builds (only the retired E6 transports use it). A plain
   projection is the special case `U = V = M_s`.
2. **A per-layer λ schedule** `{layer → λ}` — the *only* thing tuning ever changes. Sign convention:
   `λ > 0` removes (ablate band, mid layers), `λ < 0` **re-injects** (adds the component back, high
   layers — the trick that buys output-language fidelity back), `λ = 0`/absent = untouched layer.
3. **Scope `prompt_only`** (the reported scope, hardwired in every driver): forward hooks on the
   decoder blocks edit only forwards whose sequence length > 1 — i.e. **the prefill**. Every decode
   step (seq len 1) passes through untouched, so the model reads an edited prompt but *thinks and
   answers with unedited weights/states*. (On the likelihood path, a position mask edits only
   context tokens; MGSM-only runs never use it.)
4. **Decode policy from the registry.** Non-reasoning: greedy, 512-token cap. Reasoning:
   thinking-ON, sampling (Qwen3: t=0.6/p=0.95/k=20; GLM-Z1/R1: t=0.6/p=0.95), **16384-token cap**,
   seeded per batch (`torch.manual_seed(gen.seed + batch_index)`) — clean and intervened arms use
   identical length-bucketed packing, so they draw *matched noise* (paired-delta friendly).
5. **Scoring** (`evaluate._run_generative`): `strip_reasoning` drops everything up to the last
   `</think>` (a truncated, unclosed trace scores as no answer — a number inside the reasoning can
   never score); `extract_mgsm_answer` parses the numeric answer; `detlang(answer)` →
   `response_fidelity`, `detlang(trace)` → `reasoning_fidelity` (trace-bearing rows only — the gate
   is `</think>`/`<think>` presence OR the thinking-enabled flag resolved from `spec.is_reasoning`,
   so a truncated tag-less trace on a reasoning model still counts, and a stray literal think-tag
   on a non-reasoning model would too; under the default protocol that is exactly the reasoning
   models); a row that
   fills the whole cap with no EOS is flagged `truncated` (the differential-truncation instrument).

**The single quantity every hypothesis is computed from** is the per-item `correct` column of
`run_eval`'s tidy DataFrame, paired across conditions on identical item ids.

---

## 3 · The two spans, the three operators, the crosses

### Spans (fit per layer on the full 11-lang × 7500-problem cache)

- **`alg1`** — `build_language_subspace(W, 10)`: two-step SVD of the 11 language means (a `(d, 11)`
  matrix) → the rank-10 mean span. Language identity as *where each language's centroid sits*.
- **`diffpca` (angular)** — `diffpca_subspace(..., angular=True)`: within each problem, subtract the
  problem's cross-language mean (`residualize_problem`) → 82,500 residual rows that contain language
  + language×content interaction but **no content**; L2-normalize each row (`unit_rows` — the
  massive-activation guardrail); PCA → top-10 PCs. Language identity as *the directions along which
  parallel translations of the same problem disperse*.
- **`diffpca_raw`** — same PCA **without** row normalization (norm-weighted variance). Only built on
  the 9 non-forced models.

### Operators (closed-form from the same cache slice; `src/operators.py`)

- **Hard projection** (the incumbent): `δ(h) = M_s M_sᵀ h`. Binary spectrum — a direction is
  removed completely or not at all, in the raw Euclidean metric.
- **`leace`** (whitened-oblique erasure): `δ(h) = Σ^{1/2} P_{Σ^{-1/2}·span} Σ^{-1/2} (h − μ)` with Σ
  the pooled covariance (ridge-shrunk 0.1). At λ=1 all 11 post-edit language means coincide (perfect
  linear guardedness) with the **minimum mean-squared edit** among all affine maps achieving it.
  Whitening also disarms massive-activation coordinates.
- **`wiener`** (random-effects soft shrinkage): under `h = μ + content + language + noise`, remove
  the **posterior mean** of the language effect, `δ(h) = Σ_g Σ_tot^{-1} (h − μ)` — each direction
  attenuated by `snr/(1+snr)` instead of the projection's all-or-nothing.
- **`shrink`** (control): `δ(h) = ε·h`, ε energy-matched to what alg1's projection removes —
  "does removing *that much energy* help, or removing *language*?" Reported, never a headline.

### The E7 crosses (the new cells)

`leace_edit(basis=M_s^{diff})` / `wiener_edit(basis=M_s^{diff})`: the gentle operator's
internally-estimated mean span is **replaced by the exact 10-dim DiffPCA basis** the projection arm
uses (per layer, via `build_layer_edits(..., basis_by_layer=...)`). So along
`diffpca → diffpca⊕oblique → diffpca⊕wiener` the span is *held fixed* and only the operator moves;
along `leace → diffpca⊕oblique` the operator is held and the span moves. That factorization is what
makes H5 ("do they compound?") answerable. The raw crosses do the same with the raw span (non-forced
models only). Each cross is a *single* per-layer `AffineEdit` — the same λ-schedule semantics and
the same tuner as every other arm, and the same hook *semantics* as the projection arms (affine
arms run through `build_affine_hooks`, a mirrored builder whose scope/mask logic is byte-equivalent
to the projections' `build_layer_hooks` — two parallel implementations, one behavior).

---

## 4 · The λ-tuning machinery (what "tuned" means, exactly)

### Schedule anatomy

Two bands, four numbers ([tuning.py](../../src/tuning.py)): an **ablate band** `[a_start, a_end)`
carrying `λ_mid > 0` and a **re-inject band** `[i_start, i_end)` carrying `λ_high ≤ 0`. Placement is
**geometry-seeded**: the ablate band is centered on the model's measured E3 ρ trough (±~0.15·L
layers, `place_bands`), the re-inject band runs from the ablate end to the top. The trough resolves
by precedence `E5_TROUGH env → E5_TROUGH_JSON (the fresh P1 measurement) → TROUGH_LAYER dict →
0.6·depth` — a driver run seeds from the measurement whenever P1 succeeded (P1 failure is
non-fatal and falls back to the dict/0.6·depth; and a stale `E5_TROUGH` shell export outranks the
measurement for *every* model — the wrappers warn loudly when one is set).

### The three searches (all dev-only, all return a frozen spec + a search log)

| search | what moves | budget | where used in E7 |
|---|---|---|---|
| `coordinate` | bands **frozen** at trough; greedy: sweep λ_mid over its grid ablate-only, then λ_high at best λ_mid | 5+4 = 9 dev evals | nb07 (always — but escalation-free: nb07 passes no `escalate` and never surfaces the boundary flag); **the per-rank re-tuner** in nb08 §4 (`E7_RANK_SEARCH=coordinate` default) |
| `grid` | bands frozen; full λ_mid × λ_high product | 20 dev evals | opt-in |
| `optuna` | **band edges too** (`a_start<a_end≤i_start<i_end` — a gap of untouched layers is allowed) + continuous λs; 2-objective TPE (dev acc, dev response-fidelity); the trough-seeded schedule is enqueued as trial 0 (a warm start the search may leave) | `--n-trials` (default 40) dev evals | nb08 §2 arms + all 10 P4 arms (the driver exports `E5_SEARCH=E6_SEARCH=optuna`) |

The frozen spec is the **accuracy-max Pareto trial**; the full (acc, fidelity) trial cloud is the
searchlog (→ Fig E5.4). Two provenance artifacts ride along: a **boundary flag** (argmax sitting at
its λ ceiling ⇒ `WARNING ... argmax at dose ceiling` in the progress log — a dose-starved arm is
visible, not silent) and the **optuna warm-start delta** (did the search leave the geometry seed;
`band_shift`, `warm_acc → chosen_acc`).

**Boundary escalation (wired 2026-07-18; Q&A Q5).** In nb08 and P4 the flag is now *acted on*, not
just logged (nb07's replication searches are the deliberate exception — escalation-free, no
boundary warning; the §2 optuna alg1 supersedes them): when the frozen champion pins at a λ edge,
the search widens the window **on exactly that side**
and re-runs, warm-started — coordinate appends 1.5×/2× the pinned grid edge and continues the
greedy sweep; optuna widens the pinned range by one span, enqueues the pinned champion into a
fresh study, and merges the prior trials back so the searchlog + Pareto set span every pass. At
most `E7_ESCALATE`/`E6_ESCALATE` passes (default 1; 0 disables). One side is a **physical wall,
not a budget**: the projection family's λ_mid caps at 1.0 — a hard projection at λ>1 *reflects*
(injects the anti-language component), a different treatment, not more ablation — while gentle
arms may escalate λ_mid to 2.25 and every arm's λ_high may widen to −1.0. Dev-only and
deterministic; the `attrs/user_attrs["escalation"]` record (passes + final windows) is in-process
only — CSV writes drop DataFrame attrs. In the *persisted* optuna searchlogs (nb08 §2, P4) an
escalation is visible as the merged extra trials; the coordinate paths that escalate under the
default protocol (the §4 rank sweep, §4a′'s trigger read) discard their search logs entirely, so a
coordinate escalation leaves no artifact trace beyond the changed λ\* itself. A champion still
pinned *at its cap* stays flagged — honest, with nowhere legitimate left to go. On the L40S run
this machinery would have fired exactly once (nb08 §2 ru/alg1, λ_high pinned at −0.3): ~1 extra
search per model-phase, noise-level cost.

### Per-arm λ grids/ranges (P4 — dose comparability)

At equal λ the gentle operators move 10–40× less energy than the projection, and λ=1 is *their*
designed operating point (full guardedness / full posterior removal) while it is destructive for a
projection. So (`e6_phase2_behavioral.py`): projection arms (`alg1`, `diffpca`, `diffpca_raw`,
`shrink`) search λ_mid ∈ (0.05, 1.0]; gentle arms + all crosses search λ_mid ∈ (0.25, 1.5].
Since 2026-07-18 **nb08's optuna calls use the same projection window** (`OPT_LAM_RANGES` =
(0.05, 1.0] / [−0.5, 0]) instead of the narrower tuning.py defaults ((0.1, 0.5] / [−0.3, 0]) —
the ru/alg1 dose-ceiling firing on the L40S run was pinned at that old −0.3 floor, and P4 had
already given the *same arms* the wider window; the two phases no longer disagree about the
projection family's allowed dose.
In P4 every searchlog row and frozen spec is annotated with its **dose** `Σ_l λ_l²·e_l` (`e_l` =
unit-λ edit-energy fraction at layer l, measured on 256 cached rows); in nb08 the dose column rides
the §4 rank-curve and §4a′ rank-invest rows (the §2 searchlog carries none) — logged, **not gated**
(E7 change #5; `E6_LADDER_K=1` keeps the matched-dose ladder off).

### Dev grouping (**per-language default since 2026-07-18**; `--pool-dev low` opts into pooling)

Every search is keyed by **tune-group**, and under the E7 default (`--pool-dev ""`) every language
is its own singleton group: **each of the 11 languages gets its own λ\*/band schedule per arm**,
fit on its own 125-item dev — unbiased for that language's optimum, at 11 groups' worth of search
cost. `--pool-dev low` opts into the pooled alternative: bn/sw/te/th share ONE pooled dev slice
(≈ cap/4 items each) and one schedule per arm — ~270k fewer generations/model and a less noisy
fit exactly where per-lang dev is weakest (a floored language's 125-item dev is mostly noise),
bought with a group-average bias. Either way the group machinery is identical (singletons are just
groups of one), **only tuning is ever grouped, and every reported test number stays strictly
per-language** (each lang's own 125 test items under its group's spec). §4a's r\* selection pools
the low-resource *dev stashes* across groups in both modes — that is rank *selection*, not λ
fitting. Dev subsample cap = `--n-dev-gen` (default 125 = the full dev half; the L40S run used 50,
pooled). nb07 is the one exception: it hardcodes its own 60-item dev subsample and ignores the
knob (see Step 3).

---

## 5 · THE SEQUENCE — what runs for one model, in order

Either wrapper (`run_e7_singlecard.sh` / `run_e7_multigpu.sh`) pulls that model's cache from S3,
verifies `.pt` + sidecar, sizes the eval batch from the detected per-GPU VRAM (both wrappers since
2026-07-18; explicit `EVAL_BATCH`/`EVAL_MAX_TOKENS` exports still win), applies the decode-hygiene
unsets (`E5_REASON_MAX_NEW_TOKENS` deliberately survives as the reasoning-cap speed lever),
defaults `E5_TASKS=mgsm` (a caller's export overrides — §1), and
drives `e5_scaleout.py`. The rest of the E7 env block (`E5_N_SAMPLES=7500`, `E6_LADDER_K=1`,
`E7_RANK_SEARCH=coordinate`) is exported by the singlecard wrapper; the multigpu wrapper leans on
`e5_scaleout.py`/nb08 carrying the same defaults — and `e5_scaleout.py` re-derives the decode env
from the registry per model under both. The chain per model:

```
P0   smoke_model.py ── arch/template/G0 floor/EOS (GATES the model; --no-smoke skips) ── minutes
P1a  nb04    ── E3 ρ sweep at n=7500 ────────────────────────── ~5 min
P1b  extract_trough.py ── trough_<tag>.json ─────────────────── seconds
P1c  nb06    ── clean baselines on the test halves ──────────── ~20 min
P2   nb07    ── alg1 replication: tuned + paper-fixed ───────── ~2–2.5 h
P3   nb08    ── the DiffPCA head-to-head + rank machinery ───── ~5 h + rank sweep ~6–9 h (post-dedup)
     nb08 §6 ── Fig-3/Fig-4 strength+layer sweeps on TEST ───── ~5–10 h full; E7_SWEEP_LANGS trims
     nb09    ── figures from the phase CSVs ─────────────────── minutes
P4   e6_phase2_behavioral.py ── the 10-arm operator matrix ──── the other big block
```

(Wall-clocks are the measured L40S/1.5B trimmed-budget calibration — see §7. A P0/nb06/07/08/09/P4
failure stops that model's chain; the P1a/P1b trough measurement is deliberately **non-fatal** — on
failure the chain continues with `TROUGH_LAYER`-dict/0.6·depth band seeding and the model still
ends `ok`, so check the log for `trough: MEASUREMENT FAILED` before reading a model's bands as
measurement-seeded. Models are independent. For `--e4-models` — default Qwen/Qwen2.5-7B-Instruct —
a non-fatal, cache-only `e4_phase0_geometry.py` gate also runs between P1b and P1c (absent from the
table because it evaluates nothing). **Nothing is resumable** — re-running a model re-runs
every phase; re-run failed models *by name*.)

### Step 0 — P0 preflight (CHAINED as of 2026-07-17)

`e5_scaleout.py --smoke` (the default) now runs `smoke_model.py --n-shot 8` per model before P1:
architecture/hook-path assert (`model.model.layers` — the exact path the intervention hooks walk),
template/`<think>` boundary dump, an 8-shot clean hi-resource MGSM (4 langs × 20 items) against the
**G0 ≥ 0.4 floor**, and the EOS-before-cap check. **A FAIL stops that model's chain** (arch assert
or floored baseline = a template/parse bug that would invalidate every downstream delta) — the
model shows `FAILED` in the driver summary, and the traceback/floor numbers are in its scaleout
log. `--no-smoke` restores the old manual behavior; the post-hoc cross-check (clean en/de/es/fr
mean in `E5_phase1_clean_agg_<tag>.csv`) stays valid either way. 8-shot matters: the script's
zero-shot default legitimately dips below 0.4 on small models. Cost ≈ model load + 80 short
generations — and it front-loads the HF download, so gated-model/token failures surface before any
GPU-hour is spent. G2 still needs no runtime check (pinned in the registry).

### Step 1 — P1: measure the trough (nb04 + extract_trough)

nb04 splits the 7500 **problems** 50/50 (train/test — an *estimation-honesty* split internal to E3,
unrelated to the benchmark dev/test), builds all five candidate subspaces per layer on the train
problems, and computes the captured fraction ρ(v) = ‖M_sᵀv‖²/‖v‖² of **held-out** translation
vectors (all 55 language pairs), per layer, per subspace — plus the mean-vector version. Artifacts:
`E3_headline_by_layer_<tag>_n7500.csv` + 4 figs. `extract_trough.py` then takes the argmin of
alg1's per-prompt ρ over layers → `trough_<tag>.json`, and the driver exports `E5_TROUGH_JSON` so
**every downstream band placement seeds from this run's own measurement**. This is also H1's
read: DiffPCA's ρ curve should dominate Alg1's, and the trough should be legible (it is where
language↔content entanglement peaks — the natural place to ablate).

### Step 2 — nb06: clean baselines

For each MGSM lang: load 250, split, evaluate the **test half** clean (`hooks=None`). Writes
`E5_phase1_clean{,_agg}_<tag>.csv` with acc + CI + fidelities + truncation rate. Because the split
is seeded on item id, *this clean is byte-identical to the clean every later phase compares
against*. This is where the G0 floor becomes checkable, and where template/parse bugs surface
(the "silent floor": a floored clean baseline means a broken chat template or answer parser, not a
bad model — stop the model there).

### Step 3 — nb07: the Alg1 replication (P2)

Builds the rank-10 alg1 span per layer, then per lang: `coordinate_search` (always coordinate here,
its own `N_DEV_GEN=60` — nb07 predates the env knob and does **not** read `--n-dev-gen`) on the dev
subsample → freeze → evaluate on test three conditions: `clean`, `alg1_tuned`, and
**`alg1_paperfixed`** — Zhao's fixed `r1-7b_mgsm.sh` schedule (ablate layers 10–19 @+0.3, re-inject
20–27 @−0.3, fraction-scaled to this model's depth). Artifacts: `E5_phase2_alg1{,_agg,_searchlog}`.
This is the paper-faithful replication *and* the labeled baseline for "geometry-placed + tuned
beats the paper's fixed schedule".

### Step 4 — nb08: the DiffPCA head-to-head (P3) — the scientific core

**§1 Build.** alg1 (r=10), angular diffpca (r=10), and — non-forced models — raw diffpca (r=10),
per layer, from the same cache. Massive-activation report printed (the §7 sanity).

**§2 Tune + eval.** Groups = the 11 languages as singletons (the per-language default; under
`--pool-dev low`: {low (pooled), de, en, es, fr, ja, ru, zh}). Per group × arm
(`alg1`, `diffpca`, `diffpca_raw`): one **optuna** search (2-objective, band-placement free,
`--n-trials`) on the group's dev slice → frozen spec. Then per language: evaluate `clean` + each
arm's *group* spec on that language's own 125 test items. Conditions land as
`clean / alg1_tuned / diffpca_tuned / diffpca_raw_tuned`.

**§3 Reads.** `aggregate` per condition (the bars + fidelities); **H2** =
`paired_delta(diffpca_tuned, alg1_tuned)` — per-lang paired deltas with bootstrap CIs on identical
items; `low_resource_summary` — one signed delta + **problem-cluster** bootstrap CI for the pooled
bn/sw/te/th read (MGSM is parallel: the 4 translations of problem i resample together; the naive
iid CI is reported alongside as `*_iid` so the design effect is visible); the **angular-vs-raw**
paired read; the optuna **warm-start provenance** CSV.

**§4 The retuned rank sweep (H3; group-deduped 2026-07-17)** — the E7 unification, looping
**tune-groups** rather than languages: per group × each rank in `{1,2,3,5,8,10,15,20,30,50,100}`
(or `E7_RANK_GRID`, self-flagged `grid_reduced`): build the DiffPCA span at rank r (cached per
rank) → **re-tune λ from scratch on the group dev** (coordinate, 9 evals — up to ~17 when
boundary escalation fires on a pinned λ) → one group-dev
per-item read (the §4a substrate, stashed per group) → then each member language pays **only its
own 125-item test eval** under the frozen λ\*(r). Under the per-language default the groups are
the 11 singletons and the dedup is a free no-op; under `--pool-dev low` it is what removed the
old per-language `rank_sweep_retuned` re-runs of the identical pooled-group search (4×, ~2 h each
at the trimmed budget — the bn=131 min L40S lesson). Every rank
competes at its own best schedule — and so does the **Haar-random r-dim floor**, re-tuned per rank
alongside (H3's direction-specificity control: DiffPCA must clear a floor that isn't
dose-handicapped). Each rank logs its **dose** at its own λ\*. Curve rows are TEST. Also evaluated
per language: the frozen r=10 alg1 spec (the §2 optuna reference) **and** a search-matched alg1
retune (`alg1_rankref_tuned` — the same coordinate search the curve uses, tuned once per group), so
no read off this section compares a coordinate-retuned DiffPCA against a stronger-searched
incumbent. Artifacts: `rankcurve` (mean over langs + `acc_random` + `dose` + `grid_reduced`),
`rankcurve_perlang`, `rankfloor_perlang`.

**§4a r\* (the honest rank headline).** Pool the low-resource **dev** per-item correctness across
ranks (stashed per tune-group by §4), cluster-bootstrap the SE at the dev argmax, and take **the
smallest rank within 1 SE of the dev max** (`select_rank_1se`, Breiman's rule). r\* keeps its §4
per-(rank, tune-group) λ\* spec (reused from the sweep's stash since 2026-07-18 — §4a re-searches
nothing) and is read on **test** against *both* alg1 incumbents — the §2
optuna spec and the search-matched retune — and vs r=10. When the 1-SE rule picks a smaller rank
than the dev argmax, the **dev-argmax rank is also frozen and test-read** (`diffpca_rargmax_tuned`)
— the maximum *claimable* selection, chosen on dev, never off the test curve; supplementary only,
the §4b confirmatory family is unchanged. Selection touches dev only; every read is test-only.
Artifact: `rstar`.

**§4a′ Rank-invest (wired 2026-07-18; Q&A Q4).** Optuna trials are invested **only where the dev
curve says there is something to gain**: per tune-group, every rank whose §4 coordinate-retuned
*dev* accuracy beats r=10's is a candidate; the top `E7_RANK_INVEST_TOPK` (default 3) get the full
§2 treatment — optuna at `N_TRIALS` with the aligned λ windows + boundary escalation, i.e.
**search-matched against the §2 incumbents** — then each member language pays only its own
125-item test eval under the frozen champion. The trigger reads **dev only** (a test-triggered
spend would re-import Zhao's λ-on-test flaw); zero qualifying ranks ⇒ zero cost (r=10 already has
its §2 optuna spec). Paired supplements land against *both* §2 optuna incumbents
(`diffpca_r{r}_opt − alg1_tuned`, `− diffpca_tuned`); `is_rstar`/`is_rargmax` mark the only rows
quotable as *selected-rank* claims. §4a's selection rule and the §4b family are untouched.
Artifacts: `rankinvest`, `rankinvest_paired`. `E7_RANK_INVEST=0` disables.

**§4b Holm.** One-sided problem-cluster bootstrap p per low-resource lang for the family
{diffpca−alg1, r\*−alg1, angular−raw} → Holm step-down → `holm` CSV. This is the multiplicity-
controlled version of §3's per-lang CIs.

**§5 Fig E5.4.** The (dev acc × dev fidelity) trial cloud + Pareto front per arm, straight from the
searchlog — what fidelity the accuracy-max choice costs.

**§6 The Fig-3/Fig-4 clones (wired 2026-07-17).** The two Zhao sensitivity curves, both evaluated
on the **test split** with everything else frozen — reported curves, so any argmax along them is
descriptive only. **Strength sweep** (Fig 3): one signed λ on the trough-centered band, swept
−0.4 → +0.4 (negative *re-injects* language, 0 = clean, positive removes) — how hard you ablate.
**Layer sweep** (Fig 4): the ablate band's start position stepped across depth (~10%-of-depth
steps) at each arm's **frozen dev-tuned λ\*** and its own tuned band width — *where* you ablate;
the re-inject band refills from the band end to the top. Both geometries (`alg1`, `diffpca`) ride
each sweep, `reasoning_fidelity` joins on reasoning models only (Zhao's green line). Cost knob:
`E7_SWEEP_LANGS` (comma list trims the languages; `none` skips both sweeps). The CSVs are rewritten
after **every language**, so — unlike the rank sweep that died in kernel memory on the L40S — a
killed run keeps its completed languages. Artifacts: `E5_strength_sweep_<tag>.csv`,
`E5_layer_sweep_<tag>.csv` (both carry `split="test"`; the layer CSV also carries the frozen
λ\*/width provenance columns — the strength CSV's provenance is the swept band itself,
`band_start`/`band_end`, since λ is its swept axis), figs
`E5.5_strength_sweep_<tag>.png` / `E5.6_layer_sweep_<tag>.png`.

### Step 5 — nb09: figures

Pure consumer of the phase CSVs (Figure-1 clone, low-resource contribution, rank curve, frontier).
No new evals, no new numbers.

### Step 6 — e6_phase2_behavioral.py: the operator × span matrix (P4) — the E7 payload

Rebuilds spans + operators (all closed-form, minutes), then the **dose table** (unit-λ edit energy
per arm × layer). The arm set (non-forced models; forced models drop the 3 raw arms):

```
clean                        (no edit)
alg1        diffpca         diffpca_raw          — hard projections
leace       wiener                                — gentle operators, mean span
diffpca_oblique   diffpca_wiener                  — THE CROSSES (angular span injected)
diffpca_raw_oblique  diffpca_raw_wiener           — raw crosses
shrink                                            — energy-matched control
```

Same group structure as nb08: per group × arm, one optuna search (per-arm λ ranges, §4 above) →
freeze; per lang: evaluate clean + all 10 (or 7) frozen specs on the 125 test items, each stamped
with its dose. Then the reads, all from `paired_delta` on identical items:

- every arm − `alg1_tuned` (H4: does a gentle operator beat the hard projection at each's own best λ);
- every arm − `clean` (absolute gain);
- **each cross − BOTH parents** (`diffpca_oblique` vs {`diffpca`, `leace`}, etc.);
- `diffpca − diffpca_raw` (the P4-side angular-vs-raw);
- `classify_crosses` → the **G4 verdict** per (task, lang, cross): CI-based intersection-union —
  *compounds* iff both cross−parent CIs are strictly > 0; *interferes* iff either CI < 0;
  *redundant* iff both CIs inside ±MDE (`E6_MDE`, default 0 ⇒ strict — only the degenerate case of
  two exactly-zero CIs can read "redundant", since the bounds are inclusive);
  else *indeterminate*. Stamped `rung=-1` (the best-λ read; the matched-dose ladder is off);
- the cross **Holm family**: per cross cell, p_IUT = the worse of the two one-sided cluster-
  bootstrap parent p's, Holm across all cells → `reject_holm`;
- the low-resource pooled summary per headline contrast.

Artifacts: `E6_phase2_{items,agg,paired,searchlog,crossverdict,lowres,doseladder,ladderpaired,
optuna_provenance}_<tag>.csv` (the two ladder files are skeletons when `E6_LADDER_K=1`;
`optuna_provenance` is written only under the optuna search mode — the chained default, so absent
only if an operator overrides `--search`).

**This step answers H4, H5, and G4 — the E7 headline.** Everything before it exists to make its
comparisons fair: the trough seeds its bands, nb06's clean is its baseline convention, nb08
establishes the projection parents' behavior, and the shared search/eval stack guarantees each
arm differs from the incumbent in *only* the intended ingredient.

---

## 6 · Decision map — hypothesis → artifact → rule

| claim | decided from | rule (all CI-based, never point dominance) |
|---|---|---|
| **G0** sanity | chained `smoke_model.py` (8-shot; `--no-smoke` opts out) + post-hoc `E5_phase1_clean_agg` | clean en/de/es/fr mean ≥ 0.4; a FAIL stops the model in-chain |
| **G2** angular | registry, pre-pinned | forced ⇒ no raw arms anywhere |
| **H1** trough/capture | `E3_headline_by_layer_*_n7500` + `trough_*.json` | DiffPCA ρ ≥ Alg1 at band layers; legible trough seeds bands (fallback 0.6·depth degrades seeding only) |
| **H2** diffpca ≥ alg1 @ r=10 | `E5_phase3_diffpca_paired` + `lowres` + `holm` | paired Δ ≥ 0 overall AND low-resource pooled cluster-CI > 0; Holm for the confirmatory family |
| **H3** rank curve | `rankcurve{,_perlang}` + `rankfloor` + `rstar` | monotone climb OR clean plateau both informative; must clear the retuned random floor; r\* (dev 1-SE) is the honest selected-rank headline; test-curve argmax is descriptive only |
| **H4** operator > projection | `E6_phase2_paired` (`leace/wiener − alg1`) | best-λ paired CI excludes 0, under the G3 fidelity guard; dose logged not gated |
| **H5/G4** crosses compound | `E6_phase2_crossverdict` (+ Holm cols) | IUT at rung −1: compounds / redundant / interferes / indeterminate — **a null is a result, record it** |
| **G3** no fidelity buyout | every `agg` + searchlogs | an arm whose accuracy comes with collapsing `response_fidelity` is not a win — re-anchor λ_high or reject (fidelity is optuna's second objective and a logged column everywhere) |

---

## 7 · The cost model (why runs take what they take)

Every dollar goes into **MGSM generations**. Per model, MGSM-only, **per-language tuning (11
singleton tune-groups — the 2026-07-18 default)**, default budget (`n_dev_gen=125`, `n_trials=40`,
full 11-rank grid); `--pool-dev low` (8 groups) shrinks the group-scaled rows to the
parenthesized values:

| block | generations ≈ | formula |
|---|---|---|
| nb06 clean | 1,375 | 11 langs × 125 test |
| nb07 alg1 | ~10k | 11 × (9 coord evals × 60 dev) + 11 × 3 conds × 125 test |
| nb08 §2 tuning | **165k** *(pooled: 120k)* | 11 groups × 3 arms × 40 trials × 125 dev |
| nb08 §2 test | 5.5k | 11 × 4 conds × 125 |
| nb08 §4 rank sweep | **~320k** *(pooled: ~240k)* | 11 tune-groups × 11 ranks × 2 arms × (9 coord evals × 125 dev) + 11×11 dev-keep reads + 11 langs × 11 ranks × 2 arms × 125 test — per-language mode pays what the pre-dedup sweep paid; the 2026-07-17 dedup only bites when groups pool |
| nb08 §4a r\* | ~1.5–3k | 11 langs × 125 test (+ the rargmax read when ≠ r\*) — the λ\*(r\*) spec is reused from §4's stash (2026-07-18), so §4a re-searches nothing |
| nb08 §4a′ rank-invest | **0–~165k** (conditional; *pooled: ≤~120k*) | ≤ 11 groups × TOPK(3) × 40 trials × 125 dev + member-lang test evals — spent **only** on ranks beating r=10 on dev; a flat/declining dev curve costs nothing |
| nb08 §6 fig sweeps | **~44k** | 11 langs × 2 geoms × (9 strengths + ~8 band starts) × 125 test |
| P4 tuning | **550k** *(pooled: 400k)* | 11 groups × 10 arms × 40 trials × 125 dev |
| P4 test | 15k | 11 × 11 conds × 125 |

Five levers cut this at known cost: `E7_RANK_GRID` (11→4 ranks ≈ −64% of the sweep, curve
self-flags `grid_reduced`), `--n-dev-gen` (linear in every tuning block except nb07's hardcoded
60; noisier λ\*), `--n-trials`
(linear in nb08 §2 + P4; noisier λ\*), `E7_SWEEP_LANGS` (linear in the §6 fig sweeps —
e.g. `bn,en,zh` cuts them to ~27%, `none` drops them; no tuning noise cost, only figure coverage),
and `--pool-dev low` (−~270k generations/model across the three group-scaled rows, at the
group-average-bias cost — §4's dev-grouping trade-off). The §4a′ invest block bounds itself
(`E7_RANK_INVEST_TOPK`, `E7_RANK_INVEST=0` off), and boundary escalation costs one extra search
per firing (~1/model-phase on the L40S evidence).
Note the fig sweeps are pure test evals at frozen λ — trimming dev budget does **not** shrink them. The L40S calibration (1.5B, 50/20/4-rank trim, **pooled-dev run** — scale tuning blocks ×11/8 for the per-language default): nb06 19 min,
nb07 2h18m, nb08 §2–3 ~5 h, rank sweep ≈ 11–12 h **pre-dedup** (bn alone 131 min — floored langs generate to the
full 512-token cap on nearly every item; the 2026-07-17 group dedup removes the 3 redundant ~2 h
low-group re-tunes, ≈ 3–5 h back per model), projected model total 27–30 h trimmed / 60–75 h untrimmed.
Bigger models cost more per token but are *less* floored (fewer cap-length generations), so
per-model time does not scale purely with parameter count. The reasoning tier's 16384-token cap ×
sampling is its own regime — expect the 6 reasoning models to dominate total tier-2 wall-clock.

---

## 8 · Multi-GPU execution shape (what changes, what doesn't)

`run_e7_multigpu.sh` is **pure orchestration**: one model per GPU, each in its own
`e5_scaleout.py` process pinned via `CUDA_VISIBLE_DEVICES`, same per-model chain as above.
Because the fp32 cache is held CPU-resident for the whole P3/P4 run (~14–43 GB per model), the
binding constraint is **system RAM, not VRAM**: models dispatch to free GPUs only while
Σ(caches + overhead) fits the budget (4-wide on small models, self-capping to ≤3 with the 43 GB
Llama/Mistral lanes in flight). Two hazards are already engineered away — notebooks execute on
per-model copies (`results/executed_nb/<tag>/`), and nb08's dose table `.clone()`s its subsample so
it can't pin a second full cache copy per lane. Nothing about the science changes: models never
interact, artifacts are model-stamped, and the tier lands as 7 (or 13) independent per-model
pipelines whose CSVs fill the E7_results ledger row by row.

Ops expectations, learned the expensive way (RUN_NOTES of the 2026-07-16 partial):
`source .venv/bin/activate` before launch (conda's huggingface_hub crashes the kernel);
warm the MGSM datasets before burning GPU; `HF_TOKEN` up front for gemma/Llama (gated);
watch the progress sidecars (`results/E5/<tag>/E5_phase*_progress_<tag>.log`, `E6_phase2_progress_<tag>.log`)
— per-lang accuracies and dose-ceiling warnings stream there live; and remember the chain is
**not resumable** — a kill mid-notebook loses everything in that kernel's memory (the L40S rank
sweep died with 5/11 languages computed and zero rows written).

---

## 9 · Calibrated expectations — what this run will NOT produce

So nobody reads absence as failure:

- **No G1/P2 screen artifacts** (`E6_phase0/phase1` files): the cache screen is off by design —
  it gated nothing, nothing reads it, and it needs unbanked n=512 caches.
- ~~No Fig-3/Fig-4 sensitivity curves~~ **Wired 2026-07-17** (nb08 §6, §5 above): test-side at the
  frozen λ\*, both geometries, `E7_SWEEP_LANGS`-trimmable. They now appear per model **unless** a
  budget run sets `E7_SWEEP_LANGS=none` — check the CSVs' `lang` column before reading a curve as
  "mean over all 11".
- **`rankinvest{,_paired}` CSVs are conditional by design** (nb08 §4a′): they exist only when some
  rank beat r=10 on that model's dev curve. Absence = "the dev curve never cleared the r=10
  operating point" (expected at 1.5B, where the curve is flat-to-declining) — not a failed phase.
- **No transports** (failed the 1.5B guardrail; `--with-transports` re-enables).
- **No matched-dose ladder rows** (`E6_LADDER_K=1`): `doseladder`/`ladderpaired` are skeletons;
  dose lives as a column on agg/searchlog for post-hoc slicing. Export `E6_LADDER_K=4` for the
  equal-dose supplement.
- ~~No automated G0 verdict~~ **Chained 2026-07-17**: `smoke_model.py` gates each model in-chain (`--no-smoke` opts out, and then the manual check is back on you).
- **Raw arms absent on Qwen2.5-7B / Qwen3-8B / R1-7B / R1-14B** — the guardrail, not a gap.
- At 1.5B, expect **H2's predicted fail-branch** (confirmed by the 2026-07-16 partial: Δ=−0.020
  overall, low-pool 0.000) — the hypothesis's own scale prediction puts the action at 7B+; and the
  H100 7B history says the interesting surviving results are **specificity (shrink ≠ alg1)** and
  **bn as the operator case study**, with fidelity (alg1 0.684 vs diffpca 0.991 at 1.5B) the
  sleeper finding to watch across the ladder.

## 10 · Q&A (running log of execution-flow questions)

**Q1 — When the gentle operators consume DiffPCA, do we cross them with both raw *and* angular
DiffPCA? And at one rank or many?**
Both spans, where raw exists: P4 builds four cross arms on the 9 non-forced models —
`diffpca⊕oblique` / `diffpca⊕wiener` (the **angular** span injected into LEACE/Wiener) plus
`diffpca_raw⊕oblique` / `diffpca_raw⊕wiener` (the **raw** span injected). On the 4
massive-activation models (Qwen2.5-7B, Qwen3-8B, R1-7B/14B) there is no raw span at all, so only
the two angular crosses run. Rank: **r=10 only, everywhere in P4** — the injected basis is the
identical `(d, 10)` matrix the `diffpca` projection arm uses, and the native LEACE/Wiener mean-span
is rank L−1=10 by construction, so every cell of the operator matrix is rank-matched and H5 turns
*only* the operator knob ([E7 §8](E7_diffpca_x_operator.md) rank fairness). Multiple ranks exist in
exactly one place — nb08 §4's sweep — and that sweep is hard-projection DiffPCA (+ the random
floor) only; nobody sweeps rank for operators or crosses.

**Q2 — Is λ tuning per-language while rank tuning is per-language?**
Both follow the same tune-group structure — and **since 2026-07-18 the default is fully
per-language**: all 11 languages are singleton groups, so every arm gets its own λ\*/bands per
language in §2, the §4 per-rank retunes, §4a′, and P4 alike (the 2026-07-17 dedup still applies:
each group is searched **once**; with singletons it is simply a no-op). Every *reported* number is
per-language regardless (each lang's own 125 test items under its group's spec). `--pool-dev low`
opts back into pooling the 4 low-resource langs into one group — ~270k fewer generations/model,
one shared schedule for bn/sw/te/th, less dev noise, group-average bias.

**Q3 — Is Holm worth it? Zhao didn't use it.**
Holm is post-processing arithmetic on p-values the run already computed — **~2 seconds of CPU,
zero GPU, zero generations**. It exists because the ledger makes many simultaneous low-resource
claims (the nb08 family + up to 26 cross cells in P4); at α=0.05, roughly one uncorrected cell is
*expected* to be a false positive, and reviewer 2 checks. Zhao didn't need multiplicity control
because they made one claim per model — and their λ was tuned **on the test benchmark itself**
(their App F / `grid_search_analyzer.py`), which is precisely the bar this pipeline is built to
clear. Keeping Holm costs nothing; dropping it costs the confirmatory framing.

**Q4 — Shouldn't λ tuning always be optuna, so all the degrees of freedom move?**
It already is everywhere a headline number is produced — nb08 §2 and every P4 arm search **six**
free numbers (all four band edges, `i_end` included, plus both λs). Coordinate survives in exactly
two places, both deliberate: nb07 (the *replication* baseline; superseded by §2's optuna alg1) and
the §4 rank sweep, where flipping to optuna@40 costs ~176 searches × 31 extra dev evals ≈ **+680k
generations/model** (more than all of P4's tuning) — and a cost-matched ~9-trial optuna is *worse*
than coordinate, because TPE doesn't start modeling before ~10 startup trials. The L40S provenance
does show band freedom is live (optuna left the trough seed in 23/24 §2 searches, shifts up to
±14.5 layers), so the compromise is **§4a′ rank-invest**: full optuna is spent only at ranks whose
*dev* curve beats r=10 — search-matched where it can matter, coordinate-cheap where it can't. The
residual diagnostic is free: the same arm at r=10 exists under both searches (§4 coordinate vs §2
optuna), and that test-side gap *is* the price of frozen bands, per model. Flip the whole sweep
with `E7_RANK_SEARCH=optuna` if a model's gap says it's worth it.

**Q5 — The argmax keeps hitting the λ grid edge; can a second pass widen the grid?**
Yes — wired 2026-07-18 as **boundary-triggered escalation** (§4 above; nb08 + P4, not nb07's
replication searches): the search widens the
window on exactly the pinned side and re-runs warm-started, ≤ `E7_ESCALATE`/`E6_ESCALATE` passes
(default 1). Dev-only and deterministic — pre-registration safety rests on that rule, not on an
artifact trail: the `escalation` attrs record is in-process only (§4 above says what a persisted
searchlog does and does not show).
Two structural notes: the projection family's λ_mid stops at **1.0 by physics, not budget** (a
hard projection at λ>1 reflects — it *injects anti-language* — so "wants more than 1.0" means
"wants full removal", already granted); and nb08's optuna windows are now range-aligned with P4's
(the one observed firing, ru/alg1 λ_high at −0.3, was partly an artifact of nb08's old narrower
floor). Cost: one extra search per firing — ~1 per model-phase on current evidence.

**Q6 — Shouldn't we tune (layer, λ) per language instead of pooling?**
The 7 high-resource langs always tuned per-language (singleton groups); the question only bites
for bn/sw/te/th, and there it's a bias-variance trade: per-lang tuning is unbiased for each
language's own optimum but fits 40-trial optuna on a 125-item dev — *at exactly the languages
sitting nearest the accuracy floor, where dev signal is weakest* (bn at 1.5B is floored; tuning on
a floored dev selects noise). Pooling accepts a group-average bias to kill that variance, and the
pooled fit matches the estimand of the headline low-resource claim (itself a pooled read).
**Decision (2026-07-18): per-language is the E7 default** — unbiasedness wins, the ~+270k
generations/model is accepted, and the noise risk is mitigated at the *selection* level (§4a's r\*
still pools the four low-resource dev stashes for the 1-SE rank choice; the low-resource headline
read stays a pooled cluster-bootstrap CI). `--pool-dev low` remains the documented budget lever
if a tier run needs the ~270k back. Watch-item for the ledger: if a floored language's per-lang
λ\* looks pathological (e.g. dev-noise band placements like the L40S de/diffpca layers-1–2
artifact), that is the predicted per-lang failure mode — compare against the pooled spec before
reading it as geometry.

---

## Related

[E7_diffpca_x_operator.md](E7_diffpca_x_operator.md) (design) · [E7_results.md](E7_results.md)
(ledger + partial-run log) · [hyperparameter_search.md](hyperparameter_search.md) (the three levers)
· [shared_methods.md](shared_methods.md) (population×centering factorial, stats protocol) ·
[E6_planb_operators.md](E6_planb_operators.md) (operator theory) ·
`results/partial_l40s-2026-07-16-e7-tier1/RUN_NOTES.md` (the one executed run's account).
