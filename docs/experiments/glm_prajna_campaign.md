# GLM-Z1 campaign and Qwen3 response recovery

Prepared 2026-09-12 on the laptop. No Prajna jobs were submitted. This plan is approved in
scope by the user; actual hardware, caches, environment compatibility and runtimes remain
unverified on Prajna. Existing manuscript edits were preserved.

Use `zai-org/GLM-Z1-9B-0414`, the current repository for the model previously named
`THUDM/GLM-Z1-9B-0414`. Artifact tags remain `GLM-Z1-9B-0414`. Pin and record the downloaded
snapshot revision. The registry already declares 40 layers, width 4096, reasoning on, and
16,384 generated tokens. Preserve its existing T=0.6/top_p=0.95 policy (no explicit top_k),
which follows our reasoning protocol; it is not the model card's top_k=40/30k recommendation.
Record actual engine defaults, including top_k, in the run report.

## Start on Prajna

Read CLAUDE.md, .claude/skills/lrd-launch/SKILL.md, this file, and the current campaign ledger.
Run scripts/status.sh and inspect other worktrees and live jobs before starting anything.
Pull `origin/shaanil` with fast-forward only after preserving local edits. Never reset away
cluster changes. The old handoff_prajna.md is E7-era and does not override newer corrections.
No compute workloads on the login node; setup, prefetch, queue inspection and upload are fine.

The new `scripts/prajna/glm_campaign.sbatch` takes an ABSOLUTE Python executable as its second
positional argument. Choose a separate GLM environment with transformers >=4.51.3, torch,
accelerate, datasets, pandas, scipy, scikit-learn, sentencepiece, langdetect, optuna and the
repository's other runtime dependencies. Inspect requirements and existing environments first.
Do not upgrade the production environments in place. The existing Qwen3 environment is a
possible starting point, not a validated GLM engine. Export an environment/package lock and
record model/tokenizer revisions. Run prefetch with the chosen interpreter on the login node:

```bash
GLM_PY=/absolute/path/to/validated/environment/bin/python
"$GLM_PY" scripts/prajna/prefetch_prajna.py --model zai-org/GLM-Z1-9B-0414
"$GLM_PY" scripts/prajna/prefetch_prajna.py --check --model zai-org/GLM-Z1-9B-0414
mkdir -p slurm_logs
```

These shell variables expand into positional arguments before sbatch; no exported configuration
is assumed to survive --export=NONE. Use HF initially. If choosing vLLM for throughput, first
validate GLM loading, the first-token engine gate and a separate smoke run, then freeze that
engine for every prompt arm and seed. Use a different label for each engine. CPU phases can
use a different compatible interpreter but must preserve numerical settings and record it.

## Work and dependencies

The allocation sizes below are planning ceilings, not measured runtime predictions. Confirm
partition/QOS limits and resources on Prajna. The historical bad-node report for cn11-dgx
is dated September 3: check its current state; the examples conservatively exclude it.
Print the proposed commands and budgets, record job IDs immediately, and use afterok dependencies.
Do not launch duplicates. Only GPU phases need `--gres=gpu:1`; sweep and probe phases use CPU.

| Phase | Dependency | Allocation ceiling | Purpose |
|---|---|---|---|
| smoke | prefetch | 1 A100, 4 h / 4 GPU-h | Architecture, forced thinking boundary, 102 short-sample prompt generations |
| extract | smoke accepted | 1 A100, 12 h / 12 GPU-h | n=7500 MATH activation cache, batch 16 |
| mgsmacts | smoke accepted | 1 A100, 2 h / 2 GPU-h | 250 MGSM problems × 11 languages, zero-shot cache |
| sweep | extract | 16 CPU cores, 256 GB, 12 h | Within-MATH rho/rank/layer; write shared trough JSON |
| sweepmgsm | extract + mgsmacts | 16 CPU cores, 256 GB, 12 h | Fit MATH, evaluate MGSM translation vectors |
| probe | sweep + mgsmacts | 16 CPU cores, 256 GB, 36 h | Frozen/retrained probes, existing rank/dose/control slices |
| prompt | smoke accepted | 1 A100, 24 h / 24 GPU-h initial | Nine conditions, 22,750 generations; resumable |
| prompt-replicate | prompt reviewed | 1 A100, 24 h / 24 GPU-h initial | Seed 1, baseline + four pivot/target arms; 12,750 generations |
| boundary | smoke accepted | 1 A100, 2 h / 2 GPU-h | 64 MGSM problems per language, paired prefix-position diagnostic |

A 24-hour prompt allocation might not finish on HF. Use smoke throughput to revise the estimate
before submitting, including long-trace/truncation load. Resumptions add GPU-hours; the table is
not a total campaign-cost guarantee. Native-cue and translation arms are retained for comparison
with the existing protocol. Primary macro-comparisons use the nine languages excluding en/zh.

Examples (submit from repository root, replace dependency IDs with actual successful jobs):

```bash
sbatch --gres=gpu:1 --time=04:00:00 --exclude=cn11-dgx scripts/prajna/glm_campaign.sbatch smoke "$GLM_PY" 0 hf glm-v1
sbatch --gres=gpu:1 --time=12:00:00 --exclude=cn11-dgx scripts/prajna/glm_campaign.sbatch extract "$GLM_PY" 0 hf glm-v1
sbatch --gres=gpu:1 --time=02:00:00 --exclude=cn11-dgx scripts/prajna/glm_campaign.sbatch mgsmacts "$GLM_PY" 0 hf glm-v1
sbatch --partition=a40 --qos=a40 --time=12:00:00 scripts/prajna/glm_campaign.sbatch sweep "$GLM_PY"
sbatch --partition=a40 --qos=a40 --time=12:00:00 scripts/prajna/glm_campaign.sbatch sweepmgsm "$GLM_PY"
sbatch --partition=a40 --qos=a40 --time=36:00:00 scripts/prajna/glm_campaign.sbatch probe "$GLM_PY"
sbatch --gres=gpu:1 --time=24:00:00 --exclude=cn11-dgx scripts/prajna/glm_campaign.sbatch prompt "$GLM_PY" 0 hf glm-v1
sbatch --gres=gpu:1 --time=24:00:00 --exclude=cn11-dgx scripts/prajna/glm_campaign.sbatch prompt-replicate "$GLM_PY" 1 hf glm-v1
sbatch --gres=gpu:1 --time=02:00:00 --exclude=cn11-dgx scripts/prajna/glm_campaign.sbatch boundary "$GLM_PY" 0 hf glm-v1
```

Smoke success requires reviewing actual outputs as well as its structural assertions. The sample
is too small to impose an accuracy threshold. Confirm nonempty completions, completed thinking
traces, sensible final-answer parsing and language identification, context lengths and memory.
Do not infer model weakness from a broken parser. Do not silently shorten the 16k generation cap.

The boundary diagnostic uses a single causal forward pass per problem and captures the final
position before `<think>` and the final position after the forced prefix. It fails if the
before-tokenization is not an exact prefix. It saves tensors, prompts, token IDs and descriptive
cosine/relative changes. It is not a full alternate-boundary rho/probe replication and cannot
establish language erasure. Keep these caches separate from canonical extraction. If the shift
is material, report it and propose a paired E3/probe follow-up rather than conflating boundaries.

## Retention and reproducibility

Prompt runs checkpoint 25 items at a time per condition/language, under
`results/E8/promptctl_shards/GLM-Z1-9B-0414_<label>-seed<N>/`. Each shard has full output (including
thinking), item ID, correctness, detected response/trace language, token count, truncation,
engine, run seed and generation seed. A manifest fingerprints prompts, code, tokenizer,
decoding settings and package versions. A changed manifest refuses resume: preserve the old
run and choose a new label, or restore its exact configuration. Never mix seeds or engines.
Per-shard seeds make resume deterministic within the same environment; this is a new sharded
protocol, not bitwise reproduction of the old single-call runs. Completed runs also write
`promptctl_joint_<tag>.csv` with strict fidelity and joint accuracy per language/condition.
Inspect truncation by arm and language. Preserve all hypotheses and null outcomes.

## Recover Qwen3 before rerunning

Search the live checkout, all known LRD worktrees, exports, and the private HF results dataset
for `promptctl_items_Qwen3-8B_think.csv[.gz]` and the corresponding `nothink` file. A completed
historical C3 job wrote the item file before its aggregate/paired summaries. Check job logs,
model/mode, decode settings, item counts and hashes. Do not combine partial runs or overwrite
historical artifacts. The existing recovery helper validates ID pairing and both saved marginals:

```bash
"$GLM_PY" scripts/recover_prompt_joint.py \
  --items /path/to/promptctl_items_Qwen3-8B_think.csv.gz \
  --reference results/E8/promptctl_agg_Qwen3-8B_think.csv \
  --out results/E8/recovered/Qwen3-8B_think_joint.csv
```

Repeat for nothink. Run analysis in a CPU allocation. The helper requires 250 items per cell
unless an explicitly justified different protocol uses --expected-n. It rejects duplicate
response keys, mismatched IDs, invalid booleans, different cell coverage and differences in
accuracy or conditional fidelity. If it rejects, investigate provenance; do not relax tolerances
to force a match. If only raw text exists, reconstruct labels using the original parser/detector
and validate against the same marginals. If originals cannot be recovered, record that fact;
do not claim a new run recovers the old results. A fresh, clearly labeled Qwen3 prompt rerun is
within the user's authorized scope if necessary, using the existing Qwen3 setup and preserving
both modes separately, full traces and PC_CHUNK_SIZE. Recompute its own baseline and all arms.

## Finish and publish

Keep the campaign ledger current with jobs, allocations, elapsed time, failures, retries,
provenance, artifact paths and interpretation. Stop dependent work on failed gates; fix and
re-gate rather than bypassing. Review clean baselines, rho curves, frozen/retrained contrast,
strict joint metrics and seed stability. Do not turn descriptive boundary shifts into causal claims.

From the login node, use `hf_sync_results.py --tag GLM-Z1-9B-0414` (and Qwen3 tags) to bank raw
prompt outputs, shards and numerical summaries. Its general upload excludes .pt: use --acts for
the MATH cache, and explicitly upload the MGSM and boundary .pt files to the private dataset,
preserving their repo-relative paths. Also bank logs and environment locks explicitly; verify
remote file presence and sizes. Large raw text/tensors stay in HF, small summaries/code/docs in Git.
Run relevant checks, review git diff, sync Overleaf via `python3 scripts/overleaf_sync.py sync`,
then commit and push the authorized changes to origin/shaanil. Never force-push. Report any sync
conflict without claiming publication. Do not revise manuscript claims automatically merely
because a run completed; provide the validated results and interpretation first.
