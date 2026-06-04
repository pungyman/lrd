# Data

Datasets used by the experiment notebooks. **Data files are not committed** to git
(see `.gitignore`) — fetch them locally before running the notebooks.

## parallel_multilingual_math

Translated **MATH** problems in 11 languages, used to extract index-aligned activations
across languages (see `mlrs_clean.corpus`, which reads the `translated_prompt` field).

- **Source:** the official repo for paper `2505.15257` —
  [MuyuenLP/Language-Reasoning-Disentangle](https://github.com/MuyuenLP/Language-Reasoning-Disentangle)
  (*"When Less Language is More: Language-Reasoning Disentanglement Makes LLMs Better
  Multilingual Reasoners"*, NeurIPS 2025 Spotlight). The data is committed in-tree at
  `data/parallel_multilingual_math/` — no separate download needed.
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

### How to fetch

```bash
# From the experiments/ repo root:
git clone https://github.com/MuyuenLP/Language-Reasoning-Disentangle.git /tmp/lrd

# Option A — symlink (matches the original `data_parallel_math` layout, no copy):
ln -s /tmp/lrd/data/parallel_multilingual_math data/parallel_multilingual_math

# Option B — copy the JSONs in (~106 MB; still git-ignored):
cp -r /tmp/lrd/data/parallel_multilingual_math data/
```
