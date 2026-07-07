---
name: E4 intervention phases
overview: "Extend the E4 DiffPCA notebook from geometry-only (Phase 0) to a full intervention study on Qwen2.5-1.5B: add a lambda (ablation-extent) knob, then implement the probe-frontier (Phase 2), behavioral MATH accuracy (Phase 3), and the DiffPCA rank sweep north of 10 (Phase 4), each comparing DiffPCA vs Algorithm 1."
todos:
  - id: lambda-knob
    content: Add lam parameter to intervene.ablate (default 1.0) and a unit test
    status: completed
  - id: phase0-run
    content: Execute existing Phase-0 geometry gate on 1.5B; record collinearity decision and artifacts
    status: completed
  - id: phase2-frontier
    content: "Implement Phase 2 probe frontier: language-removal + content-retention vs lambda, per subspace (Fig E4.1, Table E4.A)"
    status: completed
  - id: phase3-behavioral
    content: Implement Phase 3 behavioral MATH accuracy under ablation (generation harness, lambda sweep, per language) (Fig E4.2/E4.3, Table E4.B)
    status: completed
  - id: phase4-ranksweep
    content: "Implement Phase 4 DiffPCA rank sweep: capture (rho) + probe frontier vs rank, scree overlay, rank-10 baselines (Fig E4.4, Table E4.C)"
    status: pending
  - id: writeup
    content: Write docs/experiments/E4_results.md summarizing the 1.5B run and scale-out handoff
    status: pending
isProject: false
---

## Framing

Your two questions are **E4 Phases 2-4**, not an E5. The specs already exist in [docs/experiments/E4_diffpca_subspace.md](docs/experiments/E4_diffpca_subspace.md); only Phase 0 (geometry) is implemented in [notebooks/05_E4_diffpca.ipynb](notebooks/05_E4_diffpca.ipynb). Prototype everything on `Qwen2.5-1.5B-Instruct`, keep artifacts model-stamped (`..._<model>.csv/.png`) so scaling out later is a `Config(model_name=...)` change.

Expectation to keep in mind (from [E3_results.md](docs/experiments/E3_results.md)): on the clean 1.5B model Alg1 approximately equals DiffPCA in capture (+0.027 at rank 10) and is likely near-collinear, so the rank-10 head-to-head may be a **null** (a valid result) while the **rank sweep is the live test** — exactly your higher-rank motivation.

## 1. Add the lambda (ablation-extent) knob

The current ablation is binary/full removal, with no lambda:

```6:9:src/intervene.py
def ablate(h: Tensor, M_s: Tensor) -> Tensor:
    """Remove language-subspace component: h - (h @ M_s) @ M_s.T."""
    M_s = M_s.to(device=h.device, dtype=h.dtype)
    return h - (h @ M_s) @ M_s.T
```

Change signature to `ablate(h, M_s, lam: float = 1.0)` returning `h - lam * (h @ M_s) @ M_s.T` (lam=0 identity, 1 full removal, >1 over-ablation). Default 1.0 keeps `swap` and E2 unchanged. Add/extend a unit test in `tests/` (lam=0 is identity, lam=1 matches old behavior).

## 2. Phase 0 — execute the gate on 1.5B (already coded)

Run the existing Phase-0 cells to produce `results/E4_phase0_decision_gate.csv` and `figs/E4.0_geometry_preflight.png`. Record whether Alg1/DiffPCA are collinear at the intervention layer — this sets expectations for Phase 2/3 and is the entry point for the scree->rank-sweep.

## 3. Phase 2 — probe frontier under ablation (cheap, no generation)

New notebook section. Reuse held-out activations (`test_idx` from `split_problems`) at the intervention layer, pooled across languages via `candidates.pooled_long_form`. For each subspace in {alg1, diffpca, none, pooled, random} and each `lam` in a sweep (e.g. `{0, 0.25, 0.5, 0.75, 1.0, 1.25}`):

- ablate rows with `intervene.ablate(H, M_s, lam)`;
- **language removal:** `probe.leave_problems_out_probe(H_ablated, lang_idx, problem_idx)` vs `probe.shuffled_label_floor`;
- **content retention:** same probe predicting problem `type` (subject) from the activation-cache label sidecar (`extract.load_acts_meta`), grouped by problem.

Plot Fig E4.1 (frontier: language-acc-after down vs content-acc-after up, points per subspace, lambda as a path) and Table E4.A. This is the primary DiffPCA-vs-Alg1 intervention read on 1.5B and runs in minutes.

## 4. Phase 3 — behavioral MATH accuracy under ablation (generation)

Follow the E2 generate-with-hooks pattern ([notebooks/03_E2_swap.ipynb](notebooks/03_E2_swap.ipynb) cell 3) with `intervene.interventions`. Load model via `extract.load_model_and_tokenizer`; take a seeded held-out subsample (`n_gen` ~ 60-100 for the prototype, per D6). For each language (emphasize low-resource `sw, te, th, bn`) and each condition {clean, alg1-ablate(lam), diffpca-ablate(lam)} over a small `lam` sweep, on **identical prompts** (paired):

- build the MATH prompt with `scoring.make_math_prompt`;
- generate greedily, score with `scoring.is_correct(extract_pred(out), gold)` and track output language via `scoring.detlang` (does ablation collapse to a default language while keeping accuracy?).

Fig E4.2 (accuracy vs lam, Alg1 vs DiffPCA), Fig E4.3 (per-language clean vs ablate), Table E4.B (paired deltas + bootstrap CIs via `geometry.bootstrap_ci`). 

Note the intervention-scope caveat (spec section 5): this repo ablates all positions + every decode step with no re-injection. Use that as the labeled baseline for the prototype; flag paper-faithful (prompt-only / high re-inject) as a follow-up condition.

## 5. Phase 4 — DiffPCA rank sweep north of 10 (H5)

`diffpca_subspace(acts, rank)` already accepts arbitrary rank (Alg1/`none` are capped at `L-1=10`). For `r in {10, 15, 20, 30, 50, 100}` (up to the stable ceiling for the current `n`):

- **capture:** re-run the E3 metric `geometry.captured_fraction` on held-out per-prompt translation vectors at each rank (direct extension of E3, no generation) — tests whether capture keeps climbing past 10;
- **intervention:** the Phase-2 probe frontier at each rank (cheap), plus behavioral at 1-2 representative ranks;
- overlay the DiffPCA scree (Phase 0) and draw Alg1/`none` rank-10 baselines as horizontal lines.

Fig E4.4 + Table E4.C. Read-out: plateau at ~10 vindicates the `L-1` cap; continued climb means language leaks into content x language interaction directions Alg1 cannot hold.

## 6. Write up

Add `docs/experiments/E4_results.md` (companion to the spec, mirroring E3_results.md structure): Phase-0 gate, the frontier, behavioral deltas, and the rank-sweep verdict, all model-stamped for 1.5B, with a "what this hands to the 3B/7B scale-out" section.

## Scale-out (later, not now)

Once validated on 1.5B, re-run with `Config(model_name="...3B/7B...")`. 7B is where the Alg1<DiffPCA gap is real (+0.100) but carries the massive-activation hazard — the DiffPCA fit already uses `unit_rows` guarding for it.