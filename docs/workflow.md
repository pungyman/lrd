# End-to-end workflow

This page wires the modules into the experiment pipeline. For the math behind each step see
[theory.md](theory.md); for full APIs see the per-module pages under [modules/](modules).

## Pipeline overview

```mermaid
flowchart TD
  A["corpus.load_parallel<br/>(prompts per language)"] --> B["extract.extract_last_token_per_layer<br/>(n_prompts, n_layers, d)"]
  B --> C["pick a layer -> acts_by_lang"]
  C --> D["subspace.language_means<br/>W (d x L)"]
  D --> E["subspace.build_language_subspace<br/>M_s (d x rank)"]
  E --> F["probe.* (decodability)"]
  E --> G["intervene.ablate / swap (behavior)"]
  E --> H["controls.* (null baselines)"]
  G --> I["scoring.* (correctness, output language)"]
```

## Minimal runnable example

```python
import torch
from config import Config, get_device, set_seeds
from corpus import load_parallel
from extract import load_model_and_tokenizer, extract_last_token_per_layer
from subspace import language_means, build_language_subspace, projector
from intervene import ablate, swap, interventions

cfg = Config()
set_seeds(cfg.seed)
device = get_device()

# 1. Load index-aligned prompts per language.
prompts = load_parallel(cfg.langs, n=cfg.n_samples, prompt_key=cfg.prompt_key)

# 2. Extract final-token residual stream at every layer.
model, tok = load_model_and_tokenizer(cfg, device)
acts = {                                              # lang -> (n_samples, n_layers, d)
    lang: extract_last_token_per_layer(model, tok, prompts[lang], device)
    for lang in cfg.langs
}

# 3. Pick a layer (default: middle of the network).
n_layers = next(iter(acts.values())).shape[1]
layer = cfg.intervene_layer if cfg.intervene_layer is not None else n_layers // 2
acts_by_lang = {lang: a[:, layer, :] for lang, a in acts.items()}   # lang -> (n_samples, d)

# 4. Build the language subspace M_s (Algorithm 1).
W = language_means(acts_by_lang)                      # (d, L)
wc, M_s = build_language_subspace(W, rank=cfg.rank)   # M_s: (d, rank)
P = projector(M_s)                                    # (d, d)

# 5a. Probe decodability of language before/after ablation (see modules/probe.md).
# 5b. Intervene during generation:
mu = {lang: a.mean(0) for lang, a in acts_by_lang.items()}   # per-language means
hooks = {layer: lambda h: swap(h, M_s, mu["ja"], mu["en"], alpha=1.0)}
with interventions(model, hooks):
    out = model.generate(**tok("...", return_tensors="pt").to(device), max_new_tokens=128)
```

## Steps mapped to the committed notebooks

| Step | Modules | Notebook |
|------|---------|----------|
| Build the language subspace (Algorithm 1) end to end | `corpus`, `extract`, `subspace` | [`notebooks/01_algorithm1_subspace.ipynb`](../notebooks/01_algorithm1_subspace.ipynb) |
| E1 — multi-anchor subspace variants (`uniform` / `weighted` / `rank3` / `none`) | `subspace.build_subspace_variant`, `controls` | [`notebooks/02_E1_multianchor.ipynb`](../notebooks/02_E1_multianchor.ipynb) |
| E2 — language swap intervention and behavioral scoring | `intervene.swap`, `scoring` | [`notebooks/03_E2_swap.ipynb`](../notebooks/03_E2_swap.ipynb) |
| E3 — steering-vector residuals (`ρ` over languages × layers, five subspaces) | `extract.load_or_extract_acts`, `candidates`, `geometry` | [`notebooks/04_E3_residuals.ipynb`](../notebooks/04_E3_residuals.ipynb) |
| E4 Phase 0 — DiffPCA geometry pre-flight (principal angles / projector distance / scree) | `candidates`, `geometry` | [`notebooks/05_E4_diffpca.ipynb`](../notebooks/05_E4_diffpca.ipynb) |
| E5 — multi-benchmark intervention (MGSM / M-MMLU / XWinograd, clean vs intervention; the north-star figure) — **design stage** | `benchmarks`, `evaluate`, `intervene`, `scoring`, `candidates` | `notebooks/06_E5_multibench.ipynb` (planned) |

> E3 and E4 Phase 0 are **no-generation**: the only model pass is activation extraction (cached by
> `extract.load_or_extract_acts`). Later E4 phases (generation, probe frontier, the rank-`>10`
> sweep) are WIP — see [experiments/E4_diffpca_subspace.md](experiments/E4_diffpca_subspace.md).
>
> **E5** extends the study from geometry/probes to the paper's behavioral benchmarks: it reuses the
> parallel-MATH `M_s` (E3/E4) but applies it during MGSM / M-MMLU / XWinograd evaluation to
> reproduce and beat Zhao et al.'s before/after result. Its modules are specified in
> [experiments/E5_multibench_intervention.md](experiments/E5_multibench_intervention.md),
> [modules/benchmarks.md](modules/benchmarks.md), and
> [experiments/hyperparameter_search.md](experiments/hyperparameter_search.md) — not yet
> implemented.

## Notes

- Activations are returned in fp32 on CPU; move only what you need to the accelerator.
- The default `intervene_layer = None` resolves to `n_layers // 2` at runtime — there is no
  fixed layer baked into `Config`. See [config](modules/config.md).
- For behavioral experiments, generate under the `interventions` context manager so the edit
  applies on every forward step, then score with [scoring](modules/scoring.md).
