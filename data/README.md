# Data

Datasets used by the experiment notebooks. **Data files are not committed** to git
(see `.gitignore`) — fetch them locally before running the notebooks.

## parallel_multilingual_math

- **Source:** paper `2505.15257` — *Language–Reasoning Disentangle*, directory
  `data/parallel_multilingual_math` (~100 MB).
- **Original layout:** on the authoring machine this was a symlink
  `experiments/data_parallel_math` →
  `papers/2505.15257/Language-Reasoning-Disentangle/data/parallel_multilingual_math`.

### How to fetch

```bash
# TODO (you know the real provenance — fill in the exact command):
#   - clone the Language-Reasoning-Disentangle repo, OR
#   - download the dataset, OR
#   - run the regeneration script
#
# Then expose it under data/, e.g.:
#   ln -s /path/to/Language-Reasoning-Disentangle/data/parallel_multilingual_math \
#         data/parallel_multilingual_math
```
