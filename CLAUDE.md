# CLAUDE.md — orientation for a Claude session in this repo

Read this first, then run `scripts/status.sh`. This file is the **index and the invariants**;
it deliberately does not restate the science. Sessions on Prajna die when the user's login
drops, so nothing durable may live only in a conversation — write it down here or in
[`docs/experiments/campaign_status.md`](docs/experiments/campaign_status.md).

## What this is

A clean reimplementation of Zhao et al. 2025 (`2505.15257`), *Language–Reasoning Disentangle*:
isolate a low-rank "language subspace" in the residual stream, then intervene on it and measure
what happens to multilingual reasoning. Current deliverable is a **workshop paper** whose spine
is `docs/workshop/` — the finding is *language substitution*, not disentanglement.

**The live experiment is E11, weight-space programming** (since 2026-11-11): a Claude agent edits
Qwen2.5's weights directly, without gradients, to raise low-resource MGSM accuracy. It runs on
**Neysa**, not Prajna. Start from [`docs/experiments/E11_status.md`](docs/experiments/E11_status.md)
(state, decisions, unfinished work), then the design in `E11_weight_space_programming.md`.

## First move in any session

```bash
scripts/status.sh          # queue, recent jobs + their rc, artifact freshness, caches, git
```

That reconstructs derived state in one call. For state that is *not* derivable from the
filesystem — what campaign is live, what is blocked, what was decided this week — read
`docs/experiments/campaign_status.md`, and **update it before the session ends**.

## Where knowledge lives

| Question | Authority |
|---|---|
| What is currently running / done / next | `scripts/status.sh` + `docs/experiments/campaign_status.md` |
| The math (Algorithm 1, two-step SVD) | `docs/theory.md` (⚠ see Corrections #3) |
| Module APIs | `docs/modules/<module>.md` |
| An experiment's design and read-out | `docs/experiments/E<N>_*.md`, `docs/experiments/README.md` |
| Why a design choice was made | `docs/experiments/decisions.md` (decided), `open.md` (undecided) |
| The workshop paper: claims, figures, run spec | `docs/workshop/` |
| E11 (weight-space programming): live state, what is unfinished | `docs/experiments/E11_status.md` |
| E11 cluster ops (Neysa) | the Neysa section below, and the headers of `scripts/neysa/*.sbatch` |
| E7 cluster ops, in depth | `handoff_prajna.md` (E7-era; accurate for E7, predates vLLM/E8/E9) |
| E8 / E9 cluster ops | the header comments in `scripts/prajna/e{8,9}_prajna.sbatch` and `submit_e{8,9}.sh` — these are current and thorough |

Doc-writing convention in this repo: prose with rationale, not bullet dumps. Match it. Commit
subjects are lowercase, scoped, and say what changed and why (`git log` is a good sample).

## The box: Prajna (IIT-B AiML HPC)

- SLURM 23.11. A100s are on partition `dgx` **and QOS must also be `dgx`** or the job pends forever.
- **Login nodes run no Python workloads** beyond setup/prefetch/sync/status. Jobs there get killed.
- **No S3, no internet on compute nodes.** Everything is prefetched to the shared FS; jobs force
  `HF_HUB_OFFLINE=1`. Results go to a private HF dataset repo via `scripts/prajna/hf_sync_results.py`
  — the in-job sync **always fails on compute nodes**; re-run it from the login node. That
  `WARN: HF results sync failed` line is expected, not a fault.
- **Jobs run `--export=NONE`.** Your shell's exports do NOT reach them. Model and engine are passed
  **positionally**: `sbatch scripts/prajna/e9_prajna.sbatch grid Qwen/Qwen2.5-7B-Instruct`.
  `LRD_MODEL=... sbatch ...` is silently dropped and you get the `prajna_env.sh` default instead.
  Runtime env comes only from `scripts/prajna/prajna_env.sh` + `~/.lrd_secrets`.
- Submit **from the repo root** — the sbatch derives paths from `SLURM_SUBMIT_DIR`.
- The shared FS is intermittently slow. A `ls` that takes 90 s is the filesystem, not a hang;
  run long reads in the background rather than assuming failure.

### Job control — ask first (Prajna and Neysa)

**Never `sbatch`, `scancel`, or `scontrol update` without the user's explicit go-ahead in the
current turn**, on either cluster, and never delegate that authority to a subagent or another
session. A subagent once cancelled the
user's running jobs and cost eight hours. Reading (`squeue`, `scontrol show job`, logs) is free;
launching and killing are not.

## The box: Neysa (team GPU server, E11)

Reached by SSH from a work VM (the Mac reaches it only with a password, as `shaanil@10.10.0.10`).
What a session needs to know, all learned the hard way in November 2026:

- **SLURM, mostly shared.** One full H100 (`--gres=gpu:h100:1`) plus MIG slices
  (`gpu:3g.47gb:1`, `gpu:2g.24gb:1`, two `gpu:1g.12gb:1`); admins switch GPU1 between split and
  whole mode, so the list changes. `--qos=interactive` exists for short `srun` tests. `gpu-status`
  shows who holds what. Other users run multi-day jobs, and a job's listed time limit is not its
  real end time.
- **Repo at `~/experiments`** (`/localstorage/home/shaanil/experiments`), HF cache at `~/hf-cache`
  (home has ~100 GB; the user is in no project group). Only `python3` is on PATH, not `python`.
- **Internet works on login and compute** (Anthropic API, HF, PyPI, GitHub reachable), so Claude Code
  can run the E11 agent loop inside a job. `claude` CLI is installed.
- **vLLM 0.33 needs three settings here**, each found by a crash: `VLLM_USE_FLASHINFER_SAMPLER=0`
  (no `ninja`/`nvcc`; job 356 died on it), `VLLM_ENABLE_V1_MULTIPROCESSING=0` (otherwise the
  harness cannot reach the model in-process), and vLLM's start-up logging kept off **stdout**,
  because the E11 MCP server talks to Claude Code over stdout and a stray log line breaks the
  channel. These live in the Neysa patch and `scripts/neysa/*.sbatch` (see `E11_status.md`, item 1).
- **Job control is the same as Prajna:** ask first, every time (below).

## Worktrees and where the big files are

Four git worktrees share one clone. `git worktree list` is the source of truth.

| Path | Branch | Holds |
|---|---|---|
| `~/shaanil/LRD` | `shaanil` | **active**: E8/E9, the workshop paper |
| `~/shaanil/LRD-mmlu` | `mmlu` | E7-MMLU stack; **the physical activation-cache pool** |
| `~/shaanil/LRD-opt` | `opt` | multi-GPU / progress / checkpoint stack |
| `~/shaanil/LRD-vllm` | `e7-mgsm-results-2026-07-23` | E7 MGSM results branch; largest cache set |

**Activation caches are symlinked across worktrees**, so `data/activations/*.pt` in this repo may
be a 112-byte link into `LRD-mmlu` (the 7B cache is). Deleting a "spare" worktree therefore breaks
E8/E9 here. Check with `ls -la data/activations/` before trusting a size. Caches are
`acts_<tag>_n7500_stratified-s0.pt` (fp32, 14–43 GB) plus a `.meta.json` sidecar.

Model weights: `$HF_HOME` = `.hf_cache/` inside the repo (git-ignored).

## Conventions

- **Model tag** = the HF id after the slash: `Qwen/Qwen2.5-7B-Instruct` → `Qwen2.5-7B-Instruct`.
  Every artifact is stamped with it.
- **Results layout**: `results/E<N>/<model_tag>/…`. Older flat files under `results/E8/` predate it.
- **Languages** (11, alphabetical): `bn de en es fr ja ru sw te th zh`; low-resource: `bn sw te th`.
- **Every new per-item artifact carries an `engine` column** (`hf` | `vllm`), stamped at source in
  `evaluate.run_eval` / `vllm_backend.run_eval_vllm`. Historical `results/E8/items/*.csv` do not —
  their engine provenance is an open tracing job (`open.md` Q1).
- **Interventions are `scope="prompt_only"`** (prefill positions only, no decode steps). Every E7/E8
  number in hand is prefill-only. An `all_steps` scope exists and is unused (`open.md` Q2).
- Phase granularity is the checkpointing. Only `e9 grid`, `e8 d1` and `e10 probe` resume mid-phase —
  the first two by skipping existing per-`(lang, arm)` shards, E10 by skipping layers already in its
  `_INFLIGHT.csv` (since 2026-09-03) — so a walltime kill is fixed by resubmitting the same phase.
  `e8 c3` does **not**: it writes nothing until the end, and a walltime kill loses the whole phase.

## Corrections — claims in this repo that are known wrong or superseded

Verify against these before repeating anything from an older doc.

1. **vLLM *can* run interventions.** `docs/experiments/cluster_runplan.md` §6 says intervention arms
   are "stuck on HF `generate` (no vLLM speedup)". That is **wrong**. `src/vllm_backend.py` applies
   edits from an `InterventionSpec` inside the worker and **fails loud** if a caller passes HF hooks
   without a spec. Validated 2026-07-20 and again on 7B 2026-08-24. Roughly a 10× speedup.
2. **HF-vs-vLLM per-item `pred` agreement is not a validity metric.** Greedy decode is chaotic: one
   token flipped by a bf16 kernel difference changes the whole continuation, and on a benchmark
   where most answers are wrong, wrong answers are near-arbitrary. Measured **0.324 agreement on a
   *clean* arm** (Qwen2.5-7B/sw, no intervention either side) while the same model scores **0.979
   first-token argmax match** with HF's top-1 in vLLM's top-5 on 100% of prompts. **The engine gate
   is `scripts/validate_vllm_firsttoken.py`**, not end-to-end agreement. `scripts/e9_smoke_compare.py`
   was rewritten on 2026-08-24 to gate on McNemar-exact accuracy + fidelity delta + a non-no-op
   check, with `pred` agreement demoted to a printed diagnostic.
3. **`docs/theory.md` § "Scope of the intervention" is stale in both directions** — it mis-describes
   Zhao's code (their hook fires on decode too) *and* ours (we are `prompt_only`, not all-positions).
   Detail and the exact lines: `open.md` Q2.
4. **`te` flooring on the old vLLM path was a pipeline bug**, not model weakness: `max_model_len=4096`
   admitted over-long Telugu prompts and returned **zero tokens** with `finish_reason="length"`.
   Floor is now 8192 and E9 sizes the window from the actual prompts. Distrust any pre-fix "te is
   floored" claim for Qwen-7B / Mistral / Llama (gemma was unaffected).
5. **The committed 7B head-to-head (bn 0.136 / en 0.696) is the 2026-07-12 pilot run at a 256-token
   cap** — differentially truncation-confounded, and it biases the paired delta toward diffpca.
   Never put it on an axis with a 512-token vLLM run.
6. **7B E4 phase-0 geometry CSVs on `e7-mgsm-results` are fisher-variant clobbers** (0.06 where the
   real value is 0.73): `scripts/e4_phase0_geometry.py` ignores `LRD_RESULTS_DIR`. Restore from
   `65da0c2` rather than reading them.
7. **A 256-token cap is never acceptable for eval.** Aggressive ablation makes output ramblier, so it
   is clipped before the final answer more often than a gentler arm — the bias runs toward the
   hypothesis. 512 is the repo default; err high.
8. **The committed Qwen3-8B E3 headline CSV is pre-`enable_thinking` and must not be quoted.**
   `results/E3/Qwen3-8B/E3_headline_by_layer_Qwen3-8B_n7500.csv` was derived at
   `2026-07-12T05:12` — seven hours before `0c3ea45` fixed extraction to route through
   `build_chat_inputs(enable_thinking=False)`, so its cache was captured at the thinking-ON
   generation boundary. Against the post-fix cache it is off by a **mean of 0.127, growing
   monotonically with depth to 0.31 at L35**, while the Qwen2.5-7B control reproduces to **1e-4 on
   all 28 layers** (the fix is a no-op for Qwen2.5). `results/shared/trough_Qwen3-8B.json` inherits
   this: its `L20` is provenance-wrong, though the post-fix trough is `L21`, so the error is one
   layer. Measured 2026-09-01; the honest current-cache numbers are in
   `E3_rank_sweep_{math,mgsm}_Qwen3-8B_n7500.csv`. `results/E5/Qwen3-8B/` is the same era and has
   **not** been audited.
9. **~~`extract_trough.py` takes a global argmin~~ — FIXED 2026-09-02, but read the numbers it
   replaced.** On the post-fix Qwen3-8B cache the Version-A *global* minimum is **layer 1 (3%
   depth)**, an early-layer artifact rather than the mid-band subspace the campaign is about (L21,
   60%). That single rule was duplicated in three places and so produced three wrong Qwen3-8B
   outputs at once: the sweep's printed read-out **and its whole rank table** (job 300201's log
   reports rank buys at layer 1), the figure's trough marker, **and the figure's entire rank-curve
   panel**. It stood ready to seed E10's band at layer 1 for any model lacking a headline CSV.
   The rule now lives once, in `src/trough.py`, guarded to the interior `[0.15, 0.95]` of the
   stack and **reporting** any override rather than masking it — a genuine edge trough would be a
   finding, not something to clip. Distrust any pre-2026-09-02 Qwen3-8B trough, rank table, or
   `fig_rank_curve_*_Qwen3-8B`; `results/E3/Qwen3-8B/logs/e3_sweep_300201_Qwen3-8B.log` is
   uncorrected and stays that way as the record of what ran.

10. **The dgx A100s are 80 GB, not 40 GB.** Every dgx job header this account has logged (13 of ours,
    plus the other project's) reads `NVIDIA A100-SXM4-80GB, 81920 MiB`. The 2026-09-01 rule that
    "a 40 GB A100 would be *tighter* than the 46 GB L40S" and the routing of Qwen3-8B around `dgx`
    that followed from it (`campaign_status.md`, the smoke sbatch's old header) rest on a false
    premise; dgx is the roomiest card. The 40 GB-safe batch caps in `e8_prajna.sbatch` /
    `e9_prajna.sbatch` are merely conservative, not wrong. Separately, **`cn11-dgx` is a bad node as
    of 2026-09-03**: `import vllm` hung there for the full hour (job 301772) and two unrelated vLLM
    servers never came up on it the same morning while identical launches on cn14/cn17-dgx did.
    Pass `--exclude=cn11-dgx` on dgx submissions until it is cleared.

## Persistent-memory split

- **This file + `docs/experiments/campaign_status.md`**: project facts and campaign state. Committed,
  shared, survives everything.
- **Claude auto-memory** (`~/.claude/projects/.../memory/`): the user's own preferences and
  workflow habits. Not committed, not shared. Do not put project facts there that belong here.
