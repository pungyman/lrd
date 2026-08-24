---
name: lrd-launch
description: Pre-flight checklist before submitting, resuming, or cancelling a SLURM job in this repo (E7/E8/E9 phases on Prajna). Use whenever the user asks to launch, resubmit, resume, stage, or kill a run, or asks "can we start X" — BEFORE any sbatch/scancel/scontrol command.
---

# Launching a job on Prajna

Getting this wrong is expensive: a dropped env var runs the wrong model for six hours, and a
mistaken `scancel` has already cost this user eight hours once. Work through the gate, then the
checklist.

## The gate — never skip

**Do not run `sbatch`, `scancel`, or `scontrol update` unless the user has said so in the current
turn.** Approval to launch one job is not approval to launch the next. Propose the exact command,
say what it will cost in wall-clock and GPU-hours, and wait.

Never delegate job control to a subagent, and never hand a subagent a brief that implies it
("babysit the queue", "keep the chain moving"). Reading the queue is free; changing it is not.

## Checklist

1. **Is it already running or already done?** `scripts/status.sh`. A resubmit that duplicates a
   live job wastes a GPU and can clobber shards.
2. **Submit from the repo root.** The sbatch derives every path from `SLURM_SUBMIT_DIR`, not from
   its own location.
3. **Pass the model POSITIONALLY.** Jobs run `--export=NONE`, so `LRD_MODEL=... sbatch ...` is
   silently dropped and the job runs the `prajna_env.sh` default instead — you get a full-length
   run of the wrong model with no error.

   ```
   sbatch --job-name=e9-grid-7b --time=12:00:00 \
     scripts/prajna/e9_prajna.sbatch grid Qwen/Qwen2.5-7B-Instruct
   ```

   Same trap for the engine on E8's `c3` (third positional arg: `c3 <model> hf|vllm`).
4. **Partition and QOS must both be `dgx`** for A100s. A mismatch pends forever with
   `Job's_QOS_not_permitted`; check `scontrol show job <id>` Reason if it will not start.
5. **Prefer the submit wrappers** — `scripts/prajna/submit_e8.sh`, `submit_e9.sh`,
   `submit_e7_qwen3b.sh`. They chain dependencies, set per-phase walltimes, and run the prefetch
   check on the login node so a missing file fails in seconds instead of hours in. `DRYRUN=1` prints
   the sbatch lines without submitting — use it to show the user what you propose to run.
6. **Preflight the inputs.** `prefetch_prajna.py --check --model <id>` covers corpus, MGSM and the
   model snapshot. Phases that need an activation cache need it *on this worktree* —
   `data/activations/acts_<tag>_n7500_stratified-s0.pt` is often a symlink into `~/shaanil/LRD-mmlu`
   or `LRD-vllm`, so confirm with `ls -la`, not with a size.
7. **Know what resumes.** Phase granularity is the checkpointing. Only `e9 grid` and `e8 d1` resume
   mid-phase, by skipping existing per-`(lang, arm)` shards — after a walltime kill, resubmit the
   same phase and it picks up. Everything else re-runs from scratch and overwrites its
   model-stamped artifacts, which is safe and is the only way.
8. **Respect the gates.** E9's `smoke` phase is chained `--dependency=afterok` ahead of `grid`, and
   E7's P0 smoke guards every downstream delta. If a gate fails, read *why* before overriding —
   but a gate that is measuring the wrong quantity is a bug in the gate, and that has happened here
   (see `docs/experiments/campaign_status.md`, 2026-08-24). Fix the gate and record the reasoning;
   do not quietly bypass it.

## After submitting

Record the job id, model, phase and expected wall-clock in
`docs/experiments/campaign_status.md` **immediately** — the user's Prajna login can drop at any
time, and an unrecorded launch becomes an unexplained job in someone else's queue.

Then: `squeue --me`, and `tail -f slurm_logs/<name>-<jobid>.out`. Expect
`WARN: HF results sync failed` at the end of every compute-node job — that is the air-gap, not a
failure. Run `scripts/prajna/hf_sync_results.py` from the login node afterwards.
