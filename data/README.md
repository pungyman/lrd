# Data

Datasets used by the experiment notebooks. **Data files are not committed** to git
(see `.gitignore`) — fetch them locally before running the notebooks.

Activation tensors are also not committed; see
[`activations/README.md`](activations/README.md) for the Hugging Face cache-sync workflow.

## parallel_multilingual_math

Translated **MATH** problems in 11 languages, used to extract index-aligned activations
across languages (see `corpus`, which reads the `translated_prompt` field).

- **Source:** the official repo for paper `2505.15257` —
  [MuyuenLP/Language-Reasoning-Disentangle](https://github.com/MuyuenLP/Language-Reasoning-Disentangle)
  (*"When Less Language is More: Language-Reasoning Disentanglement Makes LLMs Better
  Multilingual Reasoners"*, NeurIPS 2025 Spotlight). These files are **not committed** to
  this repo (see `.gitignore`); fetch them into `data/parallel_multilingual_math/` before
  running the notebooks (see *How to fetch* below).
- **Contents:** 11 files, one per language — `bn, de, en, es, fr, ja, ru, sw, te, th, zh`
  (≈ 106 MB total). Each is a JSON list of objects:

  ```json
  {
    "translated_prompt": "<the math problem, translated into the language>",
    "level": "Level 1", "type": "Counting & Probability",
    "solution": "<worked solution>", "outcome": "<final answer>",
    "abort": "<source-language prompt>"
  }
  ```

### How to fetch from Hugging Face

The notebooks load local JSONs from `data/parallel_multilingual_math/` when present.
On a fresh machine, `corpus.load_parallel` falls back to the private Hugging Face
dataset repo and caches downloads locally under the Hugging Face cache.

Authenticate before running notebooks:

```bash
huggingface-cli login
# or
export HF_TOKEN=...
```

With access to `MO-AI-Research/LRD-Dataset`, either run the notebook and let
`load_parallel` download the missing `{lang}.json` files on first use, or prefetch
the dataset cache manually:

```python
from huggingface_hub import snapshot_download

snapshot_download(repo_id="MO-AI-Research/LRD-Dataset", repo_type="dataset")
```

### How to fetch from the original repo

```bash
# From the experiments/ repo root:
git clone https://github.com/MuyuenLP/Language-Reasoning-Disentangle.git /tmp/lrd

# Option A — symlink (matches the original `data_parallel_math` layout, no copy):
ln -s /tmp/lrd/data/parallel_multilingual_math data/parallel_multilingual_math

# Option B — copy the JSONs in (~106 MB; still git-ignored):
cp -r /tmp/lrd/data/parallel_multilingual_math data/
```
