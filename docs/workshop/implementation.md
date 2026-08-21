# Trade-off grid — implementation notes

**Written 2026-08-21.** Code-level detail for the [trade-off grid](tradeoff_grid.md). Machinery
only — no design decisions here (those are in [`design_rationale.md`](design_rationale.md)).

## Engine: vLLM

Imported onto `shaanil` from `origin/e7-mgsm-results-2026-07-23` on 2026-08-21, surgically rather
than by merging the branch (68 commits, and its `evaluate.py` carries a `config` regression that
would undo the routed `results/<experiment>/<model_tag>/` layout from `55319f2`).

**Taken verbatim:** `src/vllm_backend.py`, `src/progress.py` (its only new dependency),
`tests/test_vllm_window.py`, `tests/test_progress.py`, `scripts/validate_vllm_vs_hf.py`,
`scripts/validate_vllm_firsttoken.py`, `scripts/validate_engine_parity.py`,
`scripts/smoke_te_window.py`, `scripts/prajna/validate_vllm.sbatch`,
`scripts/prajna/validate_engine_parity.sbatch`.

**Hand-ported into `src/evaluate.py`** (+99 lines): the `_VLLM_RUNNERS` process-wide singleton,
`_use_vllm()` / `_get_vllm_runner()`, the `intervention_spec` kwarg on `run_eval`, the routing
branch with its fail-loud guard, and the frame assembly. Not taken: the branch's
`RESULTS_DIR`-for-`results_path` swap and the Progress/batching refactor of
`_run_generative`/`_run_likelihood`.

**One line in `src/models.py`:** `GenConfig.repetition_penalty` — `run_eval_vllm` passes it through.

**Verified 2026-08-21:** full suite 180 passed / 1 skipped (incl. the 7 imported tests); imports
clean under `.venv`; `E5_ENGINE` unset still reports HF; the guard raises on hooks-without-spec.

## Using it

- `E5_ENGINE=vllm` routes the generative MGSM path. Unset = HF, byte-identical.
- **Interventions travel as a spec, not as hooks:** `run_eval(..., intervention_spec=<spec>)`.
  Passing HF `hooks` with no spec raises instead of silently generating clean output. So
  `e6_phase2_behavioral.py`, `e7_fixed_headtohead.py` and `e7_lambda_grid.py` are HF-only until
  they pass the kwarg; `e8_prompt_control.py` (C3, no hooks) runs on vLLM as-is.
- Knobs: `E5_VLLM_MAX_MODEL_LEN`, `E5_VLLM_GPU_MEM_UTIL`, `E5_VLLM_TP`, `E5_VLLM_ENFORCE_EAGER`.
- **Keep `E5_VLLM_MAX_MODEL_LEN` ≥ 8192.** At 4096 vLLM admits over-long te prompts and returns
  zero tokens with `finish_reason="length"` — silent empties, not an error. This is the te-flooring
  suspect; `scripts/smoke_te_window.py` checks it directly.
- **Two venvs on Prajna:** vLLM 0.7.3 pins an older transformers than the main `.venv`; the gates
  run each engine in its own env. Follow `scripts/prajna/validate_vllm.sbatch`.
- Run `validate_engine_parity` on the 7B before the grid — the A1 arms the E9 dots sit beside may be
  HF-produced (open.md Q1).

## Scripts to write

| script | what | notes |
| --- | --- | --- |
| `scripts/e9_dose_calibrate.py` | per-language dose→λ solve | CPU, off the `n=7500` cache, no generation. Emits `(lang, arm, rung) → lambda, dose_target, dose_measured`. |
| `scripts/e9_tradeoff_grid.py` | the sweep | reuses `build_layer_subspaces` + the three operators; passes `intervention_spec` so it runs on vLLM; emits per-item CSVs shaped like `results/E8/items/<model>__<arm>.csv` so `e8_joint_metric.py` and the figure code read them unchanged. |
| `fig_tradeoff()` patch | per-language faceting | currently pools languages per panel. |

New artifacts get an `engine` column (open.md Q1).
