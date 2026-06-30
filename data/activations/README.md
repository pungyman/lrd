# Activation Cache

Cached final-token residual-stream activations used by the experiment notebooks. These files
are generated artifacts and are **not committed** to git; this directory tracks only this README
and `.gitignore`.

## Filename scheme

The shared extraction path writes one tensor file plus one metadata sidecar:

```text
acts_<model>_n<n>_<sample>-s<seed>.pt
acts_<model>_n<n>_<sample>-s<seed>.meta.json
```

Example:

```text
acts_Qwen2.5-1.5B-Instruct_n512_stratified-s0.pt
acts_Qwen2.5-1.5B-Instruct_n512_stratified-s0.meta.json
```

The `.pt` file is a `dict[str, Tensor]` mapping each language to a tensor shaped
`(n_samples, n_layers, d_model)`. The `.meta.json` records the model, sample mode, seed,
selected problem indices, and labels so downstream experiments can reproduce the same split.

## Hugging Face sync

Activations are synced through the private Hugging Face dataset repo:

```text
MO-AI-Research/LRD-Activations
```

Authenticate before pushing or pulling:

```bash
huggingface-cli login
# or
export HF_TOKEN=...
```

Notebooks call `extract.load_or_extract_acts`, which resolves activations in this order:

1. load the local file from `data/activations/`;
2. download the matching `.pt` + `.meta.json` from `MO-AI-Research/LRD-Activations`;
3. extract activations from the model and save them locally.

So on a fresh machine with repo access, running the notebook is enough to fetch a shared cache
without re-extracting.

## Manual push / pull

Use the helper script when prefetching or sharing caches explicitly:

```bash
# Pull a cache before running notebooks.
python scripts/sync_acts.py pull --model Qwen/Qwen2.5-7B-Instruct --n 512

# After extracting on a larger machine, upload the cache for collaborators.
python scripts/sync_acts.py push --model Qwen/Qwen2.5-7B-Instruct --n 512
```

The uploader needs write access to `MO-AI-Research/LRD-Activations`; readers only need read
access.
