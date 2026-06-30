# lrd

A clean reimplementation of the **Zhao et al. 2025** language-subspace machinery
(paper [`2505.15257`](https://arxiv.org/abs/2505.15257), *Language–Reasoning Disentangle*).
The package isolates a low-rank "language subspace" in a model's residual stream,
then probes and intervenes on it to study how language identity and reasoning interact.

## Layout

```
src/                 core library (flat modules on the path via pyproject pythonpath)
notebooks/           experiment notebooks (01–03 committed; 04+ are local/WIP)
data/                datasets + activation caches — not versioned; see data/README.md
                     and data/activations/README.md to fetch/sync
```

### `src/` modules

| Module       | Purpose |
|--------------|---------|
| `config`     | Shared configuration. |
| `corpus`     | First-*n* index-aligned prompts per language from `translated_prompt`. |
| `extract`    | Final-token residual stream at every block output (`hidden_states[1:]`), fp32/CPU. |
| `subspace`   | Stack per-language mean activations into `W = [m_1 \| … \| m_L]` (d × L) — *Algorithm 1*. |
| `probe`      | 11-way multinomial logistic probe for language ID. |
| `intervene`  | Remove the language-subspace component: `h - (h @ M_s) @ M_s.T`. |
| `controls`   | Haar-random orthonormal `(d, rank)` subspace via QR of a Gaussian (generic rank-*r* baseline). |
| `scoring`    | Answer extraction/matching + output-language detection for behavioral experiments. |

### Documentation

Detailed documentation for `src/` lives in [`docs/`](docs/README.md): a
[theory](docs/theory.md) page (Algorithm 1 / the two-step SVD), an end-to-end
[workflow](docs/workflow.md) walkthrough, and a per-module API reference under
[`docs/modules/`](docs/modules).

### Notebooks (committed)

| Notebook | Experiment |
|----------|-----------|
| `01_algorithm1_subspace.ipynb` | Algorithm 1 — build the language subspace. |
| `02_E1_multianchor.ipynb`      | E1 — multi-anchor subspace analysis. |
| `03_E2_swap.ipynb`             | E2 — language swap intervention. |

## Setup

```bash
uv venv && source .venv/bin/activate
uv pip install -e .          # exposes the src/ modules on the path
```

## Tests

```bash
pytest                       # fast suite
pytest -m "not slow"         # skip tests that load the model / real activations
```

> `slow`-marked tests load model weights (the 14 GB Qwen2.5-7B lives under `models/`,
> which is git-ignored). Provide the model locally before running them.
