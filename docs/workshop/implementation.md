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
  they pass the kwarg. `e8_prompt_control.py` (C3, no hooks) is legal at the `run_eval` seam, but
  "as-is" was wrong: until 2026-08-24 it loaded an HF model unconditionally (and crashed doing it).
  It now branches on `E5_ENGINE`, loads a tokenizer only on the vLLM path, and sizes
  `E5_VLLM_MAX_MODEL_LEN` from the longest prompt over all three conditions.
- Knobs: `E5_VLLM_MAX_MODEL_LEN`, `E5_VLLM_GPU_MEM_UTIL`, `E5_VLLM_TP`, `E5_VLLM_ENFORCE_EAGER`.
- **Keep `E5_VLLM_MAX_MODEL_LEN` ≥ 8192.** At 4096 vLLM admits over-long te prompts and returns
  zero tokens with `finish_reason="length"` — silent empties, not an error. This is the te-flooring
  suspect; `scripts/smoke_te_window.py` checks it directly.
- **Two venvs on Prajna:** vLLM 0.7.3 pins an older transformers than the main `.venv`; the gates
  run each engine in its own env. Follow `scripts/prajna/validate_vllm.sbatch`.
- Run `validate_engine_parity` on the 7B before the grid — the A1 arms the E9 dots sit beside may be
  HF-produced (open.md Q1).

## Scripts (landed)

| script | what | notes |
| --- | --- | --- |
| `src/e9_grid.py` | the arm set | ONE definition, imported by both scripts, so the calibrator and the sweep cannot enumerate different cells. 37 arms over 19 distinct `(basis, operator, rank)` edit-sets. |
| `src/dose.py` | the dose scale | `edit_energy_by_lang` (per-**language** `e_l`; the E6 table pooled them), `schedule_dose`, `scale_schedule`, `solve_alpha`, `pool_dose`. Promoted out of `e6_phase2_behavioral.py`, which loads a model at module level and so is not importable. |
| `operators.build_family_edits` | the (basis × operator) join | `projection_edit` cannot live in `_BUILDERS` (it takes a prebuilt subspace, not activations), so nothing joined the two halves; `e6_phase2_behavioral.py:245` papered over it with an `isinstance` test. Refuses the two algebraically absent cells via `family_cell_absent`. |
| `operators.layer_whitener` | covariance reuse | `Σ`, `W_sqrt`, `W_inv`, `S_inv_*` depend on neither `rank` nor `basis`, but `leace_edit`/`wiener_edit` recomputed them per call — 19 cells × 18 layers of redundant `d x d` eigendecompositions. Passed as `whiten=`; byte-identical to recomputing (tested). |
| `scripts/e9_dose_calibrate.py` | per-language dose→λ solve | CPU, off the `n=7500` cache, no generation. The only step that touches the big cache. Emits `results/E9/<tag>/E9_calib_<tag>.csv` + frozen edit-sets under `e9_specs/`. Measured 11 s/layer on an n=512 cache. |
| `scripts/e9_tradeoff_grid.py` | the sweep | reads the frozen specs — never the cache. Passes `hooks=` **and** `intervention_spec=` so one call site drives both engines. Shards per `(lang, arm)`, skips existing, `E9_REDUCE_ONLY=1` re-reduces. |
| `scripts/e9_smoke_compare.py` | the pre-grid gate | HF vs vLLM per-item agreement on the arms E9 will actually run, plus **no-op detection**: an intervened arm that matches `clean` on both engines is a FAIL, not a PASS. |
| `fig_tradeoff_grid()` | per-language faceting | new, alongside `fig_tradeoff()`. E9 conds are parameterized, so families are **parsed** (`e9_grid.parse_arm`) — the existing hardcoded `TRADEOFF_FAM` map would have silently dropped all 37 arms. |

Every new per-item row carries an `engine` column, stamped at the source in `evaluate.run_eval` and
`vllm_backend.run_eval_vllm` (open.md Q1), so C3/D1/D2 inherit it too.

**Fixed on the way:** `scripts/validate_engine_parity.py` passed `label=` to `coordinate_search`,
which has no such parameter and no `**kwargs` — the gate this doc asks for below died with
`TypeError` after the model load, the engine build and every per-language eval.
