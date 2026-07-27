# HANDOFF — E7 on Prajna (IIT-B AiML HPC), Qwen2.5-3B-Instruct, single A100 via SLURM

You are a Claude session on the Prajna **login node**, babysitting a 3-job SLURM chain that runs
the full E7 experiment for **one model, `Qwen/Qwen2.5-3B-Instruct`** (tag `Qwen2.5-3B-Instruct`),
MGSM-only, per-language tuning — the E7 protocol defaults. Your jobs: launch/resubmit phases,
watch progress, debug failures, sync artifacts to Hugging Face, and give first-pass readings of
results. This file is your ground truth for *ops*; for the science read
[docs/experiments/E7_execution_flow.md](docs/experiments/E7_execution_flow.md) (what runs and why,
phase by phase — trust it, it was code-audited 2026-07-18) and
[docs/experiments/E7_diffpca_x_operator.md](docs/experiments/E7_diffpca_x_operator.md) (design).

## What is different about this box (vs every previous run)

1. **No S3.** The banked n=7500 activation caches are unreachable. The `core` job **re-extracts**
   the cache fresh on the A100 (`e5_scaleout.py --extract-only`, ~2-4 h, one thinking-OFF forward
   pass over 7500 MATH problems × 11 langs → `data/activations/acts_Qwen2.5-3B-Instruct_n7500_stratified-s0.pt`,
   ~23 GB fp32 + `.meta.json` sidecar). Every span/trough/λ in this run is fit on **this** cache —
   self-consistent by construction; do not mix in artifacts from the S3-cache runs.
2. **Results go to Hugging Face, not S3.** `scripts/prajna/hf_sync_results.py` uploads all
   model-stamped artifacts to the private dataset repo `$LRD_HF_RESULTS_REPO` (default
   `<your-namespace>/LRD-E7-prajna`). Each phase job attempts a sync at the end (non-fatal);
   **run it from the login node after each phase finishes** — compute nodes may be offline.
   Once, after `core`, also bank the fresh cache: `hf_sync_results.py --acts` (~23 GB).
3. **Compute nodes may have no internet.** Everything network-fetched was prefetched to the shared
   FS by `setup_prajna.sh` (model snapshot, MGSM train+test ×11, corpus JSONs). Each job **forces
   `HF_HUB_OFFLINE=1`** for its compute work (the prefetch guarantees locality; this also sidesteps a
   mixed-connectivity crash path in `load_or_extract_acts`) and runs `prefetch_prajna.py --check`
   as a preflight — which also refuses a non-MGSM `E5_TASKS`, since the prefetch stages MGSM only.
   If a job dies in preflight, re-run the prefetch (no `--check`) on the login node. `prefetch_prajna.py`
   is self-sufficient (it defaults `HF_HOME` and reads `~/.lrd_secrets` itself), so the bare recovery
   command below works from any shell without sourcing `prajna_env.sh` first.
4. **Jobs run with `--export=NONE`** — login-shell exports do NOT reach them. Runtime env comes
   only from `scripts/prajna/prajna_env.sh` + `~/.lrd_secrets` (HF_TOKEN, proxy exports if needed).
   This is deliberate hygiene: a stale `E5_TROUGH` export outranks the fresh trough measurement.

## Cluster facts (from the Prajna user manual)

- SLURM 23.11; A100s live on the `dgx` partition and **QOS must be `dgx` too** (a mismatched QOS
  pends forever with `Job's_QOS_not_permitted...` — check with `scontrol show job <id>`).
- Login nodes are for editing/submitting/transfers only — **never run Python workloads there**
  beyond the setup/prefetch/sync scripts (jobs on login nodes get terminated).
- `/home/<group>/<user>` is durable+quota'd; `/scratch` is big but **purged after 3 months
  without access**. If the repo lives on scratch, keep HF-syncing.
- Useful: `squeue --me`, `sinfo`, `scancel <id>`, `scontrol show job <id>`,
  `scontrol update jobid=<id> TimeLimit=...` (extending usually needs operator rights — ask
  hpc@iitb.ac.in / https://help.cc.iitb.ac.in if a healthy job is about to hit walltime).

## The job chain

`scripts/prajna/submit_e7_qwen3b.sh` (run from repo root) submits, on one A100 each:

| job | phase arg | walltime asked | contents | rough expectation (3B, A100) |
|---|---|---|---|---|
| `e7-core-3b` | `core` | 24 h | cache extraction → P0 smoke gate → **P1 trough (nb04, measured ONCE here)** → nb06 clean baselines → nb07 alg1 replication | ~6-10 h |
| `e7-nb08-3b` | `nb08` | 60 h | consumes core's trough (`--no-smoke --no-measure-trough`) → nb08 (§2 optuna arms, §3 reads, §4 rank sweep, §4a/§4a′, §4b Holm, §6 fig sweeps) → nb09 figures | ~25-45 h — the risk job |
| `e7-p4-3b` | `p4` | 60 h | consumes core's trough → `e6_phase2_behavioral.py` 10-arm operator×span matrix | ~20-35 h |

Wall-clock numbers are extrapolated from the L40S 1.5B calibration ([E7_execution_flow.md §7](docs/experiments/E7_execution_flow.md));
nobody has timed 3B per-language yet — **report actuals back into E7_results.md**. nb08 and p4 are
independent given core (p4 reads nothing nb08 writes); `PARALLEL=1 submit_e7_qwen3b.sh` runs them
concurrently if the QOS allows 2 GPUs.

**Trough seeding is measured once, in `core`.** `core` runs nb04 and writes
`results/shared/trough_Qwen2.5-3B-Instruct.json`; `nb08` and `p4` seed their λ-bands from that file
(`E5_TROUGH_JSON`, via `--no-measure-trough`) instead of re-measuring — so all three phases share
one provenance-identical trough (this is what a monolithic run does), the `PARALLEL=1` race on the
shared nb04 artifacts is gone, and each phase saves a redundant ~15-min measurement. If `core`'s
measurement failed (`trough: MEASUREMENT FAILED` in its log — non-fatal), the JSON is absent and
nb08/p4 fall back to the **`TROUGH_LAYER` dict (layer 25 for Qwen2.5-3B, from the n=512 map; only an
unlisted model would hit the 0.6·depth fallback)** — the same seed `core` itself used. So confirm
`core`'s trough succeeded before reading any band as measurement-seeded.

## Progress checks (what healthy looks like)

- `squeue --me` — states R/PD; PD with `(Dependency)` is the chain working as designed.
- `tail -f slurm_logs/e7-<phase>-3b-<jobid>.out` — the driver's per-phase lines
  (`extract: rc=0`, `smoke_model ...: rc=0`, `trough: layer N (rho=...) [measured]`, one line per
  notebook, in the `core` job). `trough: MEASUREMENT FAILED` is non-fatal but means `core`'s bands
  fell back to the `TROUGH_LAYER` dict (layer 25) and nb08/p4 will too — note it in the ledger
  before reading any band as measurement-seeded.
- `tail -f results/E5/Qwen2.5-3B-Instruct/E5_phase2_progress_Qwen2.5-3B-Instruct.log` (nb07),
  `..._phase3_...` (nb08), `results/E6/Qwen2.5-3B-Instruct/E6_phase2_progress_Qwen2.5-3B-Instruct.log` (p4) — live
  per-language accuracies stream here. `WARNING ... argmax at dose ceiling` lines are the boundary
  flag; with escalation (default 1 pass) the search widens and re-runs — one extra search per
  firing is normal, a *still*-pinned champion after escalation stays flagged (honest, expected).
- `results/scaleout_logs/Qwen2.5-3B-Instruct.log` — full subprocess output (tracebacks live here).
- Floored languages (bn especially) generate to the full 512-token cap on nearly every item —
  **a language taking 4-10× longer than en/de is load, not a hang** (bn alone was 131 min on the
  L40S 1.5B rank sweep). Before killing anything "stuck", check `nvidia-smi` utilization via
  `srun --jobid <id> --overlap nvidia-smi` or the progress log's timestamps.

## Failure playbook

- **A phase job fails** → read the tail of `results/scaleout_logs/Qwen2.5-3B-Instruct.log`, fix,
  resubmit *that phase*: `sbatch --job-name=e7-nb08-3b --time=60:00:00 scripts/prajna/e7_prajna.sbatch nb08`
  (dependencies: nb08/p4 need core's cache on disk — nothing else). Re-running a phase re-runs it
  from scratch and overwrites its model-stamped artifacts — that is safe and the only way.
- **P0 smoke FAIL** (G0 floor <0.4 on clean en/de/es/fr, or the arch assert) → do NOT bypass with
  `--no-smoke`; a floored clean baseline is a chat-template/parser bug that invalidates every
  downstream delta. Debug with `.venv/bin/python scripts/smoke_model.py --model Qwen/Qwen2.5-3B-Instruct --n-shot 8`
  in a short interactive `salloc -p dgx -q dgx --gres=gpu:1 --time=1:00:00`.
- **CUDA OOM in eval** → the wrapper sized the batch from detected VRAM (A100-40 GB → 32/16384,
  A100-80 GB → 64/32768). Halve it by editing the phase command in `e7_prajna.sbatch` to add
  `--eval-batch-size 16 --eval-max-batch-tokens 8192` (explicit flags beat the derived default).
- **Walltime kill risk on nb08/p4** → the sanctioned trim levers, in order of preference (all
  documented in [E7_execution_flow.md §7](docs/experiments/E7_execution_flow.md)): `E7_SWEEP_LANGS=bn,en,zh`
  (or `none`) for the §6 fig sweeps; `E7_RANK_GRID=1,3,10,30` (curve self-flags `grid_reduced`);
  `--n-trials 20`; `--n-dev-gen 50`; `--pool-dev low` (the biggest saver, ~-270k generations,
  buys group-average bias). Env knobs go into the sbatch phase command's environment (the job
  ignores your shell); flag knobs append to the wrapper call. Record any trim in the ledger.
- **Job pends forever** → `scontrol show job <id>` Reason field. QOS/partition mismatch or the
  dgx queue is simply busy (9 nodes, shared). `sinfo -p dgx` for node states.
- **Preflight MISSING lines** → login node: `.venv/bin/python scripts/prajna/prefetch_prajna.py`.

## Interpreting results (first-pass, before the user reads them)

Decision map: [E7_execution_flow.md §6](docs/experiments/E7_execution_flow.md). Artifacts are all
`results/*/Qwen2.5-3B-Instruct/*.csv` + `figs/*Qwen2.5-3B-Instruct*`. Calibrated expectations at 3B:

- 3B sits between the 1.5B H2 fail-branch (Δ=-0.020 measured) and the predicted 7B+ action zone —
  **a null H2 is a result, record it**; check `E5_phase3_diffpca_paired` + `lowres` + `holm`.
- Raw-DiffPCA arms and raw crosses DO run here (3B is not angular-forced) — their presence is
  correct, not a bug; on the 4 forced models they'd be absent.
- `rankinvest*` CSVs are **conditional by design** — absent means no rank beat r=10 on dev.
- Watch `response_fidelity` (the alg1 0.684 vs diffpca 0.991 sleeper at 1.5B) and the G3 rule: an
  accuracy win bought with collapsing fidelity is not a win.
- P4's `E6_phase2_crossverdict` (compounds/redundant/interferes per cross, Holm-corrected) is the
  E7 headline. `doseladder`/`ladderpaired` are skeletons (`E6_LADDER_K=1` — dose off, by decision).
- When a floored language's per-lang λ* looks pathological (e.g. ablate band at layers 1-2),
  that is the known per-language-tuning failure mode on noisy dev — flag it, don't reinterpret it
  as geometry (Q6 in the execution-flow doc).
- **Two E7_results.md ledger rows will never resolve — do NOT read them as failures** (pre-existing
  doc drift, unrelated to this run): (a) `figs/E7.1_acc_vs_dose_<tag>.png` (P4 north-star row) has
  **no writer in the repo** — reconstruct the frontier from `E6_phase2_agg/paired_<tag>.csv` instead;
  (b) `results/E6/<tag>/E6_phase0_massive_<tag>.csv` (attributed to P0/G2) is written only by the opt-in E6
  screen (`--with-screen`), which this chain does not run — G2 is settled by the registry
  (`angular="forced"` is pre-pinned), and the P0 smoke writes no CSV, so that row staying `pending`
  is correct.

After each phase: sync to HF, then summarize for the user: phase wall-clock, G0 status, trough
layer, headline deltas with CIs, any boundary-escalation firings, any trims applied.

## Bootstrap on a fresh box (already done if you can read this file on Prajna)

**Prerequisite: `scripts/prajna/*` and this file must be committed+pushed to the `shaanil` branch
before cloning** — a clone of an earlier commit ships none of this machinery. (If they are not
committed, `scp -r scripts/prajna handoff_prajna.md slurm_logs` from the laptop instead.)

```bash
# on the login node; repo via git clone (needs a GitHub token for MO-DadhichiT-42760/experiments,
# and this branch must carry the scripts/prajna commit) or scp -r from the laptop. Corpus JSONs are
# NOT in git; prefetch pulls them from MO-AI-Research/LRD-Dataset (HF_TOKEN required) — or scp
# data/parallel_multilingual_math/ over.
echo 'export HF_TOKEN=hf_...' > ~/.lrd_secrets && chmod 600 ~/.lrd_secrets   # + any proxy exports
scripts/prajna/setup_prajna.sh --tests     # venv + deps + prefetch + fast test suite
scripts/prajna/submit_e7_qwen3b.sh         # the 3-job chain
```

E7 is **MGSM-only** here — do not set `E5_TASKS` to the 3-benchmark set: the prefetch stages only
MGSM, and the preflight will refuse a non-`mgsm` `E5_TASKS` rather than let an offline job crash
hours in. Recovery for a preflight miss: `.venv/bin/python scripts/prajna/prefetch_prajna.py`
(self-sufficient — defaults `HF_HOME`, reads `~/.lrd_secrets`).
