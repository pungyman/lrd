# E11 status — where weight-space programming stands (handoff, 2026-11-16)

This is the live state of E11, written so that a Claude session that has never seen the work can
pick it up. The design and its rationale are in [`E11_weight_space_programming.md`](E11_weight_space_programming.md)
(the pre-registered proposal, with dated changes); this file is what has been run, what it showed,
what is decided, and what is unfinished. Update it, newest first, before a session ends.

## The one-paragraph version

E11 asks whether a frontier agent (Claude Opus 5.5, driven headless through Claude Code on a
subscription) can raise Qwen2.5's low-resource MGSM accuracy by editing its weights directly,
without gradients, after a November 2026 MIT blog post where an agent removed a reasoning-loop
direction from Qwen3.5-0.8B. The harness is built and validated on two engines. Phase 0 killed the
loop hypothesis for our languages. Two pilot agent runs, on Bengali, both found the same thing our
workshop paper warns about: the only edit that raised accuracy did it by making the model answer in
English. No counted run has been made.

## Where things live

- **Code:** `src/e11/` (harness, edit store, practice splits, scoring, engines, MCP server),
  `scripts/e11_run_agent.py` (launcher), `scripts/e11_prepare_practice.py`,
  `scripts/e11_close_run.py`, `tests/test_e11.py` (16 tests; the harness ones need the cached
  Qwen2.5-1.5B and the `data/e11` splits).
- **Data:** `data/e11/` is git-ignored and regenerable: `python scripts/e11_prepare_practice.py`
  downloads MathOctopus and writes `practice_<lang>.jsonl`, `heldout_<lang>.jsonl` and
  `splits.json`.
- **Run folders:** `results/E11/<model_tag>/<run>/`, holding `config.json`, `panel.json`, `state.json`,
  `calls.jsonl`, `kernel.jsonl`, `edits/`, `results/`, `transcript.jsonl`, and `final.json` once declared.
- **GPU box:** Neysa (see the Neysa section of `CLAUDE.md`). Several E11 files exist **only on
  Neysa** and are not yet in git; see *Unfinished*, item 1.

## What has run

**Phase 0, the failure census (Neysa, H100).** Frozen Qwen2.5-3B and 7B on practice problems in
te, bn, sw and en at a 4096-token cap, with sampled decoding. Telugu used MGSM-te test for the
census only, because MathOctopus has no Telugu; that split is never shown to an agent. The result:
repetition loops are **15% of Telugu failures on 3B and 3% on 7B**, under the pre-registered 30%
bar, so **H-A (the loop/obstacle track) is dropped**. Bengali 3B is about 34% accurate with
almost no loops. Swahili 3B is about 7–9% against English at 82–85%. The first submission (job
356) died in vLLM start-up on missing `ninja`/`nvcc`; the census itself ran after that fix. The
census's own broken-question filter dropped 14 items, 3 of them false positives; see
`practice.py` for the filter now in use.

**Phase 1, vLLM edit check (Neysa, jobs 361 and 362).** All 26 checks pass. Weights read back from
vLLM exactly after every commit and revert, the fused q/k/v and gate/up blocks included. A
zero edit and a full revert both reproduce the baseline 100%. A large edit to any single
projection changes 88–100% of outputs. Job 361 found that vLLM's prefix cache made two
unedited passes agree on only 16% of completions; `VllmBackend.generate` now clears the cache
before every pass, and job 362 confirmed 100% agreement. The doc's second Phase 1 gate, a known
edit (our folded E9 arm) reproducing its measured effect, has **not** been run.

**Mac pilot `pilot02` (committed, `results/E11/Qwen2.5-3B-Instruct/pilot02`).** 3B, Bengali,
unbriefed, 10 passes, MLX, greedy. Baseline 35.9% on 128 bn. Adding half the English-minus-Bengali
residual direction at layer 12 (through a `v_proj` bias trick) gave 45.3% on all 128 (24 gained,
12 lost) with **every answer in English**. Undoing the shift at layer 21 restored Bengali but
dropped to 25% with 16% loops; undoing it at layer 29 stayed 100% English. The agent declared the
**unedited model**, counting the language switch as damage. 31 minutes, 50 turns, about $1.28 of
usage. `pilot01` next to it was stopped after one pass on a loop-flag bug and is kept as the
record of that bug.

**Neysa pilot, also named `pilot01` (job 363, NOT in git).** 3B, Swahili, unbriefed, 50 passes,
sampled decoding, H100. Baselines sw 9.4%, en 82%. At last report, about 8 minutes in, it was
building conditional steering edits on `v_proj` in layers 5–13 to push Swahili toward the English
direction; four-times strength collapsed Swahili to 0.8% and was reverted. **How it ended is
unknown**: Neysa was unreachable when this was written. Its folder name clashes with the Mac
`pilot01`; rename it (e.g. `neysa-sw-pilot01`) when bringing it into git.

## Decided

- **H-A dropped** (Phase 0, above). The live question is H-B and H-S: can an edit improve
  low-resource reasoning at all, and does it do so other than by switching the output language?
- **Fixed panel** (2026-11-16): the agent no longer chooses problems. Each run draws a panel per
  language with its seed (default `--panel bn:128,en:64`), and every forward pass scores exactly
  that panel. Results report problems gained and lost against the unedited pass. An arm's three
  runs use `--seed 0`, `1`, `2`. Rationale in the E11 doc, *Fixed panel*.
- **Activation reads:** budget 50, matching forward passes. The cap exists to block proxy search,
  not for compute. Reads can return attention probabilities (`attention=True`).
- **Sampled decoding** for practice and test: temperature 0.7, top_p 0.8, top_k 20, no repetition
  penalty, fixed seed per prompt (decided on Neysa; lives in the unmerged patch, item 1).
- **Agent:** Opus 5.5 at effort `high` for headline runs. Fable 5.2 only as a declared ablation
  with its own three runs, never mixed into a comparison.
- **One arm** = a fixed setting (model, target language, target R or N, briefed or not, budget,
  agent model and effort) run three times and reported as mean and spread. Each run's
  `declare_final` edit is scored once on the held-out slice, then once on MGSM in all 11 languages
  plus English GSM8K, an MMLU subset and IFEval.
- **Task text** no longer says the model "repeats itself until it runs out of tokens" (false for
  bn and sw).

## Unfinished, in order

1. **Bring the Neysa-only work into git and merge it.** These exist only under
   `~/experiments` on Neysa:
   - `results/E11/patches/e11_harness_sampling_neysa.patch`, with sampled decoding (`Decoding` spec,
     `--top-p/--top-k/--repetition-penalty/--sample-seeds`), the vLLM fixes
     (`VLLM_ENABLE_V1_MULTIPROCESSING=0`, `VLLM_USE_FLASHINFER_SAMPLER=0`, vLLM start-up logs off
     stdout so the MCP channel survives, prefix cache cleared per pass) and MLX top_p/top_k;
   - `scripts/neysa/e11_phase0.sbatch`, `scripts/neysa/e11_check_vllm_edits.sbatch` and
     `scripts/neysa/e11_agent_run.sbatch`;
   - `scripts/e11_phase0_census.py` and `scripts/e11_check_vllm_edits.py`;
   - the Phase 0 results, the Phase 1 report (`results/E11/Qwen2.5-3B-Instruct/phase1_vllm_check/`)
     and the job-363 run folder.

   The patch was cut against the code as of commit `7706681`. Commits `7974a9f` (fixed panel,
   loop flag, attention reads, last-layer residual fix) touch the same functions: `forward()`,
   `activations()` and the launcher. So apply it with `git apply --3way` and resolve by hand.
   Then run `tests/test_e11.py` on Neysa, sync, and commit.
2. **Run the GPU checks on the merged code:** rerun `e11_check_vllm_edits` and add a check that
   attention reads and block-output residuals from `VllmBackend` match. The MLX side is validated;
   the GPU side of attention is untested.
3. **Audit the pilots' `kernel.jsonl`** for rule-breaking (hand-written forward passes, search
   loops). The protocol requires this before any run counts, and it has not been done for either
   pilot.
4. **Add a Target N option** (score = correct *and* in the question's language). Both pilots show
   that without it the cheapest gain is language substitution.
5. **Phase 1's second gate:** a known edit (the folded E9 arm) reproducing its measured effect.
6. **Then the counted runs.** Suggested first arm: 3B, Bengali or Swahili, Target R, unbriefed, 50
   passes, Opus 5.5 high, seeds 0/1/2, with Target N alongside. About 15–20 runs in all; each 50-pass
   run is a few hours on the H100.

## Rules that carry over

Never `sbatch`, `scancel` or `scontrol update` on any cluster without the user's explicit go-ahead
in the current turn, and never delegate that to a subagent or another session (`CLAUDE.md`, *Job
control*). Never select among runs or checkpoints by MGSM score; the declared edit is the result.
