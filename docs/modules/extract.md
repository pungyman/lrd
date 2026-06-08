# `extract`

Source: [src/mlrs_clean/extract.py](../../src/mlrs_clean/extract.py)

Loads the model/tokenizer and extracts the **final-token residual stream at every layer**.
These activations are the raw material for building the language subspace
([subspace](subspace.md)) and for the probe ([probe](probe.md)).

## Functions

### `load_model_and_tokenizer(cfg, device)`

Load a causal LM and its tokenizer per the [config](config.md).

- **`cfg`** — a `Config` (uses `cfg.model_name`, `cfg.dtype`).
- **`device`** — target device (`device_map=device`), typically `get_device()`.
- **Returns** — `(model, tokenizer)`, with `model` in `.eval()` mode.

Key tokenizer setup:

- **`padding_side = "left"`** — so the **last token is always real**, never a pad token. The
  whole extraction reads the final position, so left-padding is essential for correctness.
- **`pad_token = eos_token`** if the tokenizer has no pad token, so batched padding works.

```python
from mlrs_clean.config import Config, get_device
from mlrs_clean.extract import load_model_and_tokenizer

cfg = Config()
model, tok = load_model_and_tokenizer(cfg, get_device())
```

### `extract_last_token_per_layer(model, tok, prompts, device, batch_size=16) -> Tensor`

Decorated with `@torch.no_grad()`. For each prompt, run a forward pass with
`output_hidden_states=True` and collect the **last-token** hidden state at **every block
output**.

- **`prompts`** — list of raw prompt strings (the chat template is applied internally, so pass
  raw prompts, not pre-templated ones).
- **`batch_size`** — prompts per forward pass (default 16).
- **Returns** — a tensor of shape **`(n_prompts, n_layers, d_model)`**, in **fp32 on CPU**.

How it works, line by line:

- Prompts are chat-templated (`apply_chat_template(..., add_generation_prompt=True)`),
  tokenized with left-padding, and run with `use_cache=False`.
- `hidden_states` from the model is a tuple of length `n_layers + 1`. The code uses
  **`hidden_states[1:]`** — dropping index 0, which is the **embedding layer output** — so
  index `k` of the result is the **output of decoder block `k`**
  (`hidden_states[k+1] = output of block k`).
- It stacks the layers, selects the **last position** (`[:, :, -1, :]` — real thanks to
  left-padding), transposes to `(batch, layers, d)`, and moves to `float().cpu()`.

> Output is fp32/CPU regardless of the model's compute dtype, so downstream linear algebra
> ([subspace](subspace.md)) is numerically stable on `LINALG_DEVICE`.

## Putting it together

```python
acts = {                                              # lang -> (n_samples, n_layers, d)
    lang: extract_last_token_per_layer(model, tok, prompts[lang], device)
    for lang in cfg.langs
}
# Select one layer to analyze:
layer = 12
acts_by_lang = {lang: a[:, layer, :] for lang, a in acts.items()}   # lang -> (n_samples, d)
```

## Related

- [corpus](corpus.md) — produces the `prompts` lists.
- [subspace](subspace.md) — consumes `acts_by_lang` (a single layer) to build `W` and `M_s`.
- [config](config.md) — `dtype`, `model_name`, device selection.
