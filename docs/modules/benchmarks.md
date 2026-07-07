# `benchmarks` (design spec — E5)

> **Status: design, not yet implemented.** This page specifies the modules E5 adds —
> `src/benchmarks.py` (loaders), extensions to [`scoring.py`](../../src/scoring.py) (MC + cloze
> scoring), the **modular intervention machinery** on top of
> [`intervene.py`](../../src/intervene.py), and `src/evaluate.py` (the reusable eval harness). It
> is the implementation companion to the [E5 spec](../experiments/E5_multibench_intervention.md).
> Written to be built against directly.

E5 needs three things the repo lacks: (1) loaders for the paper's three benchmarks, (2) scorers
for multiple-choice and cloze tasks (today [`scoring`](scoring.md) is MATH/numeric only), and (3)
a per-layer, scope-aware intervention driver plus a batched generate/score loop over
`model × benchmark × language × condition`. The subspace itself is unchanged — it is still built
from parallel MATH via [`candidates`](candidates.md) (see
[E5 §2](../experiments/E5_multibench_intervention.md#2-subspace-construction-corpus-and-the-three-data-roles)).

## 1. The three benchmarks

| Benchmark | HF dataset (config) | Task | Answer / scoring | Languages | ∩ our 11 |
|---|---|---|---|---|---|
| **MGSM** | `juletxara/mgsm` (per-lang subset; `test` = 250, `train` = 8 exemplars) | grade-school math | **numeric**, generative CoT → `extract_pred` | `bn de en es fr ja ru sw te th zh` (parallel) | **11** |
| **M-MMLU** | `CohereLabs/Global-MMLU` (per-lang; `test`) | knowledge QA | **4-way MC** (A/B/C/D) → log-likelihood over options | 42 langs incl. `bn de en es fr ja ru sw te zh` | **10** (no `th`) |
| **XWinograd** | `Muennighoff/xwinograd` (per-lang; `test`) | commonsense coreference | **2-way cloze** → log-likelihood over the two continuations | `en fr jp pt ru zh` (`jp`=Japanese) | **5** (`en fr ru zh ja`) |

**Language notes (accuracy-critical):**
- **MGSM** is fully parallel over our 11 and is the primary low-resource benchmark
  ([E5 §3](../experiments/E5_multibench_intervention.md#3-benchmarks-and-language-coverage-call-the-gaps-out)).
- **Global-MMLU** is the M-MMLU source of choice (covers 3/4 low-resource: `sw te bn`); **Thai is
  absent** — report on the 10-lang intersection. `openai/MMMLU` (professional translations, 14
  langs `AR BN DE ES FR HI ID IT JA KO PT SW YO ZH`) covers only 7 of ours (missing `en ru te
  th`) → keep it as a labeled robustness alternative, not primary.
- **XWinograd** uses subset name **`jp`** (not `ja`) for Japanese; `pt` is outside our 11 (no
  construction mean) so it is excluded by the eval-language policy. No low-resource coverage.

**Eval-language policy:** for each benchmark evaluate the **intersection of benchmark languages ∩
our 11 construction languages** (MGSM 11, M-MMLU 10, XWinograd 5). Report the set explicitly.

## 2. `src/benchmarks.py` — loaders and a unified schema

One record schema so the eval harness and scorers are benchmark-agnostic.

```python
from dataclasses import dataclass, field

@dataclass(frozen=True)
class BenchItem:
    task: str                 # "mgsm" | "mmlu" | "xwinograd"
    lang: str                 # our canonical code (jp -> ja normalized)
    prompt: str               # fully built prompt (see prompt builders, §4)
    gold: str                 # numeric string | "A".."D" | "1"/"2"
    choices: tuple[str, ...] = ()   # MC/cloze continuations; () for generative
    meta: dict = field(default_factory=dict)  # id, subject, raw fields, few-shot used
```

Public surface:

| Function | Signature | Purpose |
|---|---|---|
| `benchmark_languages` | `(task: str) -> tuple[str, ...]` | languages the HF dataset provides |
| `eval_languages` | `(task: str, cfg: Config) -> tuple[str, ...]` | `benchmark_languages(task) ∩ cfg.langs` (the §1 policy) |
| `load_benchmark` | `(task, lang, split="test", *, cfg, n=None, seed=0, n_shot=0) -> list[BenchItem]` | load + build prompts; optional seeded subsample of size `n` (D6); `n_shot` uses MGSM `train` exemplars |
| `split_dev_test` | `(items, dev_frac=0.5, seed=0) -> (dev, test)` | per-benchmark **dev/test** split for lever tuning vs reporting (E5 §2 data roles); split on item id, seeded |

Loading maps each dataset's native fields into `BenchItem`:

- **MGSM** (`question`, `answer`/`answer_number`) → `gold` = numeric string; `choices=()`.
- **Global-MMLU** (`question`, `option_a..option_d`, `answer`) → `choices=(A,B,C,D)`, `gold` =
  the correct letter.
- **XWinograd** (`sentence`, `option1`, `option2`, `answer`∈{"1","2"}) → build the two full
  continuations by substituting each option into the `_`-blank of `sentence`; `gold` = "1"/"2".

Normalize XWinograd's `jp` → `ja` on load so downstream language handling is uniform. Datasets are
pulled via HF `datasets.load_dataset(...)`; add **`datasets`** to
[`pyproject.toml`](../../pyproject.toml) core deps. Cache locally under `data/benchmarks/`
(git-ignored like the other data), mirroring [`corpus`](corpus.md) conventions.

## 3. `scoring.py` extensions

Keep the existing numeric path ([`extract_pred`](scoring.md), [`is_correct`](scoring.md),
[`norm`](scoring.md)) for MGSM. Add:

### Multiple-choice (M-MMLU)
```python
def extract_choice(text: str, n_choices: int = 4) -> str
    # last standalone A/B/C/D (or localized "答案: B" cue); "" if none
def is_correct_mc(pred_letter: str, gold_letter: str) -> bool
```
MC accuracy has **two scoring modes**, both supported (report the primary, keep the other as a
robustness check):
- **Log-likelihood (primary, matches the paper / lighteval):** no generation — score each option
  under the model and pick argmax; robust to formatting and to small models that don't emit a
  clean letter. Uses the harness's `score_continuations` (§5).
- **Generative (secondary):** greedy-decode a short answer, `extract_choice`. Cheaper to eyeball,
  noisier on small/low-resource models.

### Cloze (XWinograd)
```python
def score_cloze(option_logprobs: tuple[float, float]) -> str   # "1"/"2" argmax
```
XWinograd is inherently log-likelihood: build the two full sentences, score each continuation's
tokens, pick the higher (optionally length-normalized — expose `LogProbCharNorm` /
`LogProbTokenNorm` toggles like lighteval, since normalization changes numbers).

### Per-language prompt/instruction text
Today [`BOXED_INSTRUCTION`](scoring.md) covers only `en/ja/zh`, and `make_math_prompt` raises
`KeyError` otherwise. E5 needs instruction text for all eval languages. Add a small per-task,
per-language instruction table (or a `src/prompts.py`) with:
- **MGSM**: the localized "give the final answer in `\boxed{}`" line for all 11 (extend
  `BOXED_INSTRUCTION`); fall back to English only as a labeled degradation, never silently.
- **M-MMLU**: a localized "answer with the letter of the correct option" template + the A–D block.
- **XWinograd**: no instruction — it is pure continuation scoring.
Keep the prompt builder pure and testable; record which instruction language was used in
`BenchItem.meta` so a fidelity analysis can condition on it.

## 4. Prompt builders

```python
def build_mgsm_prompt(item, *, n_shot=0, instr_lang=None) -> str      # CoT + boxed instruction
def build_mmlu_prompt(item, *, instr_lang=None) -> str                # question + A-D + answer cue
def build_xwinograd_continuations(item) -> tuple[str, str]            # (full_sentence_opt1, opt2)
```
Instruction language defaults to the **item's own language** (never prime English), matching the
existing `make_math_prompt` rationale. Chat-templating reuses the same
`tokenizer.apply_chat_template(..., add_generation_prompt=True)` path as
[`extract`](extract.md)/[`corpus`](corpus.md).

## 5. Modular intervention machinery

The reported scope is **prompt-only, mid-ablate / high-reinject** (E5 §4); the machinery makes
every axis a swappable parameter so all-steps and single-layer are one-line changes, not forks.
The primitive [`intervene.ablate(h, M_s, lam)`](intervene.md) is **unchanged**; the new code wraps
it.

```python
@dataclass(frozen=True)
class InterventionSpec:
    subspaces: dict[int, Tensor]     # layer_idx -> M_s (d, r)  (per-layer; from parallel MATH)
    lam: dict[int, float]            # layer_idx -> strength  (>0 ablate mid, <0 reinject high)
    scope: str = "prompt_only"       # "prompt_only" | "all_steps"
    # generative: prompt_only edits only the prefill pass.
    # likelihood: prompt_only edits only context positions (see edit_mask below).
```

- **`build_layer_hooks(spec) -> dict[int, callable]`** — produces `{layer: fn(h)->h}` for
  [`intervene.interventions`](intervene.md), each `fn` applying `ablate(h, spec.subspaces[layer],
  spec.lam[layer])`. The per-layer `lam` sign gives the mid-ablate / high-reinject bands (the edit
  is \(h - \lambda P h\), so \(\lambda<0\) amplifies language — re-injection).
- **Prompt-only under `generate`.** The hook must distinguish **prefill** (`output[0].shape[1] >
  1`) from **decode** (`shape[1] == 1`) and, for `scope="prompt_only"`, apply only during prefill.
  A stateful "prefill-done" flag per generation is the robust form (guards against chunked
  prefill). `scope="all_steps"` applies on every call (today's default behavior in
  [`interventions`](intervene.md), which the docstring already notes fires every step).
- **Likelihood tasks.** There is no decode loop; scope maps to a **position mask** over the single
  `[context + candidate]` forward pass: `prompt_only` edits only the context token positions,
  `all_steps` also edits the candidate positions. Implement as an optional `edit_mask` passed to
  the hook (boolean over `seq`), built from the known context length.

Band **placement** (which layers are "mid" vs "high") and the **strengths** are chosen by the
search in [hyperparameter_search.md](../experiments/hyperparameter_search.md), seeded from each
model's E3 mid-network \(\rho\) trough.

## 6. `src/evaluate.py` — the reusable harness

One entry point that both the search (dev split) and the final report (test split) call.

```python
def run_eval(
    model, tok, items: list[BenchItem], *,
    spec: InterventionSpec | None = None,   # None = clean baseline
    batch_size: int = 16, max_new_tokens: int = 512, device=None,
) -> "pd.DataFrame":
    """One row per item: task, lang, correct(bool), pred, gold, output_script, output_lang, cond."""
```

- **Generative path (MGSM):** batch prompts, generate greedily under
  `intervene.interventions(model, build_layer_hooks(spec))` (or no context for clean), then
  `is_correct(extract_pred(out), gold)`; also record `scoring.script_dom` / `detlang` for the
  **fidelity** axis (E5 §7).
- **Likelihood path (M-MMLU, XWinograd):** for each item score its `choices` via
  `score_continuations` (a teacher-forced forward per option under the same hooks + `edit_mask`),
  argmax → correctness. No sampling.
- **Aggregation:** helpers to reduce the per-item frame to per-(model, benchmark, language) mean
  accuracy with `geometry.bootstrap_ci`, and **paired** Alg1-vs-DiffPCA deltas over shared item
  ids. Emit **model-stamped** tidy CSVs (`results/E5_<phase>_<model>.csv`) and figures
  (`figs/E5.*_<model>.png`), matching the E3/E4 convention.

## 7. Testing

Mirror the existing `tests/` discipline (`test_candidates.py`, `test_intervene.py`):
- **`scoring`**: unit tests for `extract_choice`, `is_correct_mc`, `score_cloze`, and the numeric
  path on non-Latin scripts (`bn te th` numerals) — the current `scoring` has *no* tests despite
  being called "tested", so add them.
- **`benchmarks`**: schema/coverage tests with a tiny fixture (offline); assert
  `eval_languages` = the §1 intersections; assert XWinograd `jp→ja` normalization.
- **intervention machinery**: `build_layer_hooks` produces the right per-layer `lam` signs;
  prompt-only applies on prefill only (assert a decode-step tensor is untouched); `edit_mask`
  restricts edits to context positions.
- Keep dataset-dependent tests behind a `skipif` (like `test_corpus.py`) so CI stays offline.

## Related
- [E5 spec](../experiments/E5_multibench_intervention.md) — the experiment this serves.
- [hyperparameter_search.md](../experiments/hyperparameter_search.md) — how `InterventionSpec`'s
  `lam` / rank / angular are chosen without overfitting the reported split.
- [candidates](candidates.md) — builds the per-layer `M_s` (Alg1 / DiffPCA) from parallel MATH.
- [intervene](intervene.md) — the `ablate` primitive and `interventions` hook the machinery wraps.
- [scoring](scoring.md) — the numeric path reused for MGSM; extended here for MC/cloze.
