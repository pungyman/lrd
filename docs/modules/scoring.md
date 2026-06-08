# `scoring`

Source: [src/mlrs_clean/scoring.py](../../src/mlrs_clean/scoring.py)

Answer extraction / matching and output-language detection for **behavioral** experiments
(E10 and the cross-language validation E12). Promoted from `scripts/e10_behavioral.py` so all
experiments share one tested implementation.

> Matching is intentionally **lenient but applied identically** across all conditions, so the
> unbiased scorer noise cancels in paired comparisons (e.g. swap vs control).

`langdetect` is an **optional** dependency. If it is not installed, `detlang` degrades to
`"?"` and the script-based detectors still work.

## Answer extraction and matching

### `make_math_prompt(problem, instr_lang="ja") -> str`

Append a localized final-answer instruction to a problem. `\boxed{}` is language-neutral
notation; the surrounding prose is localized (`BOXED_INSTRUCTION` has `en` / `ja` / `zh`
entries) so, e.g., a Japanese prompt stays fully Japanese and does not prime English output.

### `extract_pred(text) -> str`

Pull the model's final answer, in priority order:

1. Last `\boxed{...}` match.
2. Cue phrases — `answer is` / `answer:` / `equals` / `结果是` / `答案是` / `答えは` / `=` —
   followed by a number.
3. Fallback: the last number in the text.

Returns `""` if nothing matches.

### `norm(s) -> str`

Normalize an answer for comparison: strip LaTeX wrappers (`\boxed`, `\text`, `\frac`, ...),
braces, spaces, commas, a trailing period; lowercase.

### `is_correct(pred, gold) -> bool`

`True` if `pred` matches `gold` exactly (after `norm`) **or** numerically within `1e-6`
(parsed via `fractions.Fraction`, so fractions compare correctly). Empty gold is always
`False`.

```python
from mlrs_clean.scoring import make_math_prompt, extract_pred, is_correct
prompt = make_math_prompt(problem, instr_lang="ja")
pred = extract_pred(model_output)
ok = is_correct(pred, gold)
```

## Output-language detection

### `script_dom(s) -> str`

Dominant **writing system** among alphabetic characters, by Unicode range: one of `Han`,
`Kana`, `Latin`, `Cyrillic`, `Bengali`, `Telugu`, `Thai`, `other`, or `none` (when there are
no alphabetic chars). Robust to digits/math/whitespace, which are ignored.

### `detlang(s) -> str`

`langdetect` ISO code with `zh-cn` / `zh-tw` folded to `zh`. Returns `"?"` if `langdetect` is
unavailable or unsure.

### `is_english(text) -> bool`

Coarse "did the output come out in English/Latin script?" signal: `script_dom(text) == "Latin"`.
Script-based, so robust to math notation — but it does not distinguish real English from
Latin-script gibberish.

### `english_word_hits(text) -> int`

Count of distinct **common English words** present (from a built-in `_COMMON_EN` set of
function/math words). A cheap fluency proxy: ~0 for gibberish, high for fluent prose.

### `coherent_english(text, min_hits=4) -> bool`

`True` only if the output is Latin script **and** reads as actual English
(`english_word_hits >= min_hits`). Stricter than `is_english`: rejects Latin-script gibberish
(e.g. a random-direction steer emitting `"Yuzo-123-000..."`), so it isolates *coherent*
English from a mere script flip.

- **Use as the primary "did injection produce English?" signal** in behavioral experiments.

```python
from mlrs_clean.scoring import script_dom, coherent_english, detlang
script_dom(output)        # e.g. "Han"
coherent_english(output)  # True only for genuine English prose
detlang(output)           # ISO code or "?"
```

## Related

- [intervene](intervene.md) — generate under a swap, then score the output here.
- [theory.md](../theory.md) — why the swap is expected to change the output language.
