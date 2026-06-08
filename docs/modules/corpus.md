# `corpus`

Source: [src/mlrs_clean/corpus.py](../../src/mlrs_clean/corpus.py)

Loads the parallel multilingual prompts and formats them for the model. This is the first
step of the pipeline — it produces the index-aligned prompts that [extract](extract.md) turns
into activations.

## Why "parallel"

Each language file in `DATA_DIR` ([config](config.md)) is a JSON list of the *same* problems,
translated. Reading the first `n` entries from each language by index guarantees that row `i`
is the same problem across all languages, so any activation difference at row `i` is due to
language, not content. See [theory.md](../theory.md).

## Functions

### `load_parallel(langs, n, prompt_key="translated_prompt") -> dict[str, list[str]]`

Load the first `n` index-aligned prompts per language.

- **`langs`** — iterable of language codes (e.g. `cfg.langs`). Each must have a
  `DATA_DIR/{lang}.json` file.
- **`n`** — number of prompts to take per language.
- **`prompt_key`** — JSON field to extract from each record (default `"translated_prompt"`).
- **Returns** — `{lang: [prompt_str, ...]}`, each list of length `n`, index-aligned across
  languages.
- **Raises** — `AssertionError` if the language files have differing lengths (a non-parallel
  corpus), guarding against misaligned data.

```python
from mlrs_clean.config import Config
from mlrs_clean.corpus import load_parallel

cfg = Config()
prompts = load_parallel(cfg.langs, n=cfg.n_samples)
prompts["en"][0]   # first English problem
prompts["ja"][0]   # the same problem, in Japanese
```

### `build_chat_inputs(tokenizer, prompts) -> list[str]`

Apply the tokenizer's default chat template to each prompt, as a `user` turn with
`add_generation_prompt=True` and no system override. Returns the rendered template **strings**
(`tokenize=False`), not token ids.

- **`tokenizer`** — a HuggingFace tokenizer with `apply_chat_template`.
- **`prompts`** — list of raw prompt strings.
- **Returns** — list of chat-formatted strings, ready to tokenize.

> [extract.extract_last_token_per_layer](extract.md) applies the same chat template
> internally, so you only need `build_chat_inputs` when you tokenize/generate manually.

## Related

- [config](config.md) — supplies `DATA_DIR`, `langs`, `n_samples`, `prompt_key`.
- [extract](extract.md) — consumes these prompts to produce activations.
