# Documentation

Detailed documentation for the [`src/`](../src) modules — a clean
reimplementation of the **Zhao et al. 2025** language-subspace machinery (paper
[`2505.15257`](https://arxiv.org/abs/2505.15257), *"When Less Language is More:
Language–Reasoning Disentanglement Makes LLMs Better Multilingual Reasoners"*, NeurIPS 2025
Spotlight).

The package isolates a low-rank **language subspace** in a model's residual stream, then
**probes** and **intervenes** on it to study how language identity and reasoning interact.

## What this package does

```mermaid
flowchart LR
  corpus["corpus<br/>load parallel prompts"]
  extract["extract<br/>residual-stream activations"]
  subspace["subspace<br/>build M_s (Algorithm 1)"]
  probe["probe<br/>language decodability"]
  intervene["intervene<br/>ablate / swap"]
  controls["controls<br/>null subspaces"]
  scoring["scoring<br/>behavioral metrics"]
  candidates["candidates<br/>five comparable subspaces"]
  geometry["geometry<br/>ρ, principal angles, distance"]

  corpus --> extract --> subspace
  subspace --> probe
  subspace --> intervene
  subspace --> controls
  intervene --> scoring
  subspace --> candidates
  controls --> candidates
  candidates --> geometry
```

## Reading order

1. [theory.md](theory.md) — the math: what the language subspace is, how Algorithm 1 (the
   two-step SVD) builds it, and what ablation / swap / control experiments mean.
2. [workflow.md](workflow.md) — the end-to-end pipeline as runnable code, mapped to the
   committed notebooks.
3. [experiments/](experiments/README.md) — proposed experiments (E3 steering-vector residuals,
   E4 DiffPCA subspace, E5 multi-benchmark intervention) that build on the core machinery.
4. [workshop/](workshop/README.md) — the Multi-LLL 2026 submission: the claim, the trade-off
   grid run spec, its design rationale and implementation notes.
5. The per-module pages below for full API reference.

## Module map

| Module | Page | Purpose |
|--------|------|---------|
| `config`    | [modules/config.md](modules/config.md)       | Shared configuration, paths, language list, seeding, device selection. |
| `corpus`    | [modules/corpus.md](modules/corpus.md)       | Load first-*n* index-aligned prompts per language; build chat inputs. |
| `extract`   | [modules/extract.md](modules/extract.md)     | Load model/tokenizer; extract final-token residual stream per layer. |
| `subspace`  | [modules/subspace.md](modules/subspace.md)   | Build the language subspace `M_s` via the two-step SVD (Algorithm 1) and E1 variants. |
| `probe`     | [modules/probe.md](modules/probe.md)         | Logistic language-ID probe and leakage-free evaluation. |
| `intervene` | [modules/intervene.md](modules/intervene.md) | Ablate / swap the language subspace via forward hooks. |
| `controls`  | [modules/controls.md](modules/controls.md)   | Null / baseline subspaces (random, pooled-PCA, permuted-label). |
| `scoring`   | [modules/scoring.md](modules/scoring.md)     | Answer extraction/matching and output-language detection. |
| `candidates`| [modules/candidates.md](modules/candidates.md) | The five comparable subspaces at one layer (Alg1 / none / DiffPCA / pooled / random) for E3 / E4. |
| `geometry`  | [modules/geometry.md](modules/geometry.md)   | Vector↔subspace (`ρ`) and subspace↔subspace (principal angles, projector distance) geometry + bootstrap CIs. |
| `benchmarks` | [modules/benchmarks.md](modules/benchmarks.md) | **E5 design spec (not yet implemented):** MGSM / M-MMLU / XWinograd loaders, MC/cloze scoring, the modular intervention machinery, and the eval harness. |
| `prompts`   | [modules/prompts.md](modules/prompts.md)     | How an MGSM prompt is assembled — the 8 `train` exemplars, the localized answer keyword, and exactly what E8 `c3` swaps. |

## Conventions used across these docs

- **Shapes** are written as tuples, e.g. `(n_prompts, n_layers, d_model)`.
- **`d`** = `d_model` (residual-stream width), **`L`** = number of languages, **`rank`** =
  `L - 1` by default (see [config](modules/config.md)).
- Linear algebra runs on CPU in fp32 (`LINALG_DEVICE`) because SVD on MPS is unreliable;
  the model forward pass runs on the accelerator (`get_device()`).
- Source files are linked inline, e.g. [src/subspace.py](../src/subspace.py).
