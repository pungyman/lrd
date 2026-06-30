# E3 — Steering-vector residuals against the language subspace

**One line.** Cross-language translations of a fixed problem are steering vectors; measure how
much of each one the language subspace `M_s` captures, and how that varies by **language pair**
and **layer**.

Prereqs: [shared_methods.md](shared_methods.md) (notation, metrics, equivalences, protocol).
**Executed run + interpretation:** [E3_results.md](E3_results.md).

## 1. Question and hypotheses

If `M_s` truly is "the subspace of language identity", then moving an activation from language
\(s\) to language \(t\) (i.e. the translation vector) should lie *mostly inside* `M_s`. We
quantify "mostly" with the captured fraction \(\rho(v) = \lVert Pv\rVert^2/\lVert v\rVert^2\).

- **H1 (capture).** Per-prompt translation vectors have \(\rho\) far above the random and
  pooled-PCA floors (§Baselines in [shared_methods](shared_methods.md#6-baseline-ladder)).
- **H2 (layer profile).** \(\rho\) is highest in the middle layers (where interventions act)
  and lower in early (surface/script) and late (output-language re-emergence) layers.
- **H3 (language structure).** Residuals are not uniform: English-involving pairs and
  typologically distant languages (`sw, te, th, bn`) differ systematically from the European
  cluster (`de, es, fr, ru`).
- **H4 (mean vs instance gap).** Mean-difference residuals are ~0 (consistency check,
  §[4.1](shared_methods.md#41-mean-difference-residuals-are-near-tautological-circularity));
  per-prompt residuals are meaningfully larger. That gap is **within-language noise +
  content×language interaction** (not interaction alone): even under a pure additive model
  \(h_i^\ell\approx c_i+g_\ell+\varepsilon\) the per-prompt deviation \(\varepsilon\) is
  orthogonal-ish to `M_s` and inflates the residual. Separating the two requires the
  random/pooled floors and the additive-model lens of [E4](E4_diffpca_subspace.md) — the
  interaction is the part of the gap that *exceeds* what noise + conditioning explain.

## 2. Constructions

Two flavors, per the agreed scope:

1. **Mean steering vectors** \(\bar v^{s\to t} = m_t - m_s\) — **sanity check**. Expectation:
   \(\rho \approx 1\). The PCA unification
   ([theory.md](../theory.md#algorithm-1-is-pca-twice-over)) makes this exact rather than
   hopeful: \(\bar v^{s\to t}\) is a difference of columns of \(W\), so it lies in the
   centered-means column space — hence \(\rho\equiv 1\) for `none`, and any shortfall for Alg1
   measures *only* the anchor refinement (the centering knob). A large residual would signal a
   bug or a geometrically significant anchor; either way it's diagnostic, not a finding.
2. **Per-prompt steering vectors** \(v_i^{s\to t} = h_i^t - h_i^s\) — **the real measurement**.

Both projected onto each subspace in the ladder (Alg1, none, DiffPCA, pooled-PCA, random).
Including DiffPCA here previews E4: DiffPCA is *by construction* the per-prompt-\(\rho\)
maximizer, so it is the empirical ceiling for H1.

## 3. Sweeps and outputs

For each **layer** \(k = 0\dots 27\) and each subspace:

- Rebuild `M_s` (and controls) at layer \(k\) from **train** problems; evaluate \(\rho\) on
  **held-out** problems (§[7](shared_methods.md#7-statistical-protocol)).
- **Per-pair**: mean \(\rho\) over held-out instances for each of the 55 unordered pairs →
  an \(L\times L\) symmetric heatmap (one per layer, or for selected layers).
- **Per-language**: average over pairs involving \(\ell\) → a length-\(L\) vector per layer.
- **Per-layer**: average over all pairs/instances → the headline \(\rho\)-vs-layer curve, one
  line per subspace.

### Deliverables
- **Fig E3.1** — \(\rho\)-vs-layer, one curve per subspace, with random/pooled-PCA floors
  shaded. (Tests H1, H2.)
- **Fig E3.2** — \(L\times L\) per-pair \(\rho\) heatmap at the middle layer (and a 3-layer
  early/mid/late strip). (Tests H3.)
- **Fig E3.3** — per-language \(\rho\) vs layer (small multiples or a heatmap language×layer).
  (Tests H3.)
- **Fig E3.4** — mean vs per-prompt \(\rho\) overlay, to visualize the H4 gap.
- **Table E3.A** — at the middle layer: mean \(\rho\) ± bootstrap CI for each subspace, plus
  the gap to the DiffPCA ceiling.

## 4. Reference implementation sketch

```python
import torch
from sklearn.decomposition import PCA
from config import Config, get_device, set_seeds
from corpus import load_parallel
from extract import load_model_and_tokenizer, extract_last_token_per_layer
from subspace import language_means, build_language_subspace, projector, build_subspace_variant
from controls import random_orthonormal_subspace, pooled_pca_subspace
from probe import residualize_problem

cfg = Config(n_samples=150); set_seeds(cfg.seed); device = get_device()
prompts = load_parallel(cfg.langs, n=cfg.n_samples, prompt_key=cfg.prompt_key)
model, tok = load_model_and_tokenizer(cfg, device)
acts = {l: extract_last_token_per_layer(model, tok, prompts[l], device) for l in cfg.langs}  # (n, n_layers, d)

n_layers = next(iter(acts.values())).shape[1]
train_idx, test_idx = split_problems(cfg.n_samples, frac=0.5, seed=cfg.seed)  # disjoint problem ids

def captured_fraction(V, M_s):                 # V: (m, d) vectors, M_s: (d, r)
    P = projector(M_s)
    num = (V @ P * V).sum(1)                    # ||P v||^2  (P symmetric idempotent)
    den = (V * V).sum(1).clamp_min(1e-12)
    return (num / den)                          # (m,)

for k in range(n_layers):
    A = {l: acts[l][:, k, :] for l in cfg.langs}            # (n, d)
    Atr = {l: A[l][train_idx] for l in cfg.langs}
    # --- build subspaces on TRAIN ---
    W = language_means(Atr)
    subs = {
        "alg1":   build_language_subspace(W, cfg.rank)[1],
        "none":   build_subspace_variant(W, cfg.rank, mode="none")[0],
        "pooled": pooled_pca_subspace(Atr, cfg.rank),
        "random": random_orthonormal_subspace(A["en"].shape[1], cfg.rank, cfg.seed),
    }
    Xtr = torch.cat([Atr[l] for l in cfg.langs], 0)
    pidx = torch.arange(len(train_idx)).repeat(len(cfg.langs))
    subs["diffpca"] = torch.tensor(
        PCA(n_components=cfg.rank).fit(residualize_problem(Xtr, pidx)).components_.T,
        dtype=torch.float32)
    # --- evaluate rho on HELD-OUT per-prompt translation vectors ---
    for (s, t) in ordered_or_unordered_pairs(cfg.langs):
        V = A[t][test_idx] - A[s][test_idx]                # (|test|, d)
        for name, M in subs.items():
            rho[k, name, (s, t)] = captured_fraction(V, M).mean().item()
        # mean-vector sanity check:
        vbar = (Atr[t].mean(0) - Atr[s].mean(0))[None, :]
        rho_mean[k, name, (s, t)] = captured_fraction(vbar, subs["alg1"]).item()
```

`split_problems`, `ordered_or_unordered_pairs`, and the accumulation dicts are small helpers to
write in the notebook. Note `‖Pv‖² = vᵀPv` because \(P\) is a symmetric idempotent projector,
so no explicit `V @ M_s` materialization is required.

## 5. Predictions (pre-register before looking)

- **random** \(\rho \approx 0.65\%\) everywhere (sanity that the metric is calibrated).
- **pooled-PCA** modest and roughly flat — it tracks variance, not language.
- **Alg1 / none / DiffPCA** well above both floors, peaking mid-network; DiffPCA ≥ Alg1 ≈ none
  on per-prompt \(\rho\) (DiffPCA is the maximizer by construction).
- **mean-vector** \(\rho \approx 1\) for Alg1/none (consistency); any large shortfall flags the
  anchor refinement as geometrically significant.

## 6. Pitfalls & how we avoid them

- **Circularity** — do not report the mean-difference result as a discovery; it is the H4
  control (§[4.1](shared_methods.md#41-mean-difference-residuals-are-near-tautological-circularity)).
- **Train/test leakage** — subspaces fit on train problems, \(\rho\) on held-out problems.
- **Scale calibration** — always show the random/pooled floors on the same axes; "small
  residual" is only meaningful against them.
- **Sign/order confusion** — for \(\rho\), 110 ordered ≡ 55 unordered; only the *directed*
  add-on (E3.bonus below) needs sign.
- **Single layer tunnel vision** — sweep all layers; the layer profile is a primary result.

## 7. Bonus (directed, optional)

Using the 110 ordered means, test whether \(\bar v^{s\to t}\) aligns with the actual swap
direction used in [E4](E4_diffpca_subspace.md)/`intervene.swap` (\(\mu_s\to\mu_t\)), and whether
some translation directions are systematically higher-residual (harder to capture) than their
reverse — a genuine asymmetry that the symmetric \(\rho\) metric hides.

## 8. Done when

H1–H4 each have a figure/number with CIs and baseline comparison, the layer profile is
characterized, and the per-prompt-vs-mean gap is quantified — feeding the DiffPCA ceiling
straight into [E4](E4_diffpca_subspace.md).
