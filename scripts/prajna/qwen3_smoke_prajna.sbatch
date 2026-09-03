#!/bin/bash
# GPU smoke for the Qwen3 vLLM env, both thinking modes, before committing to a c3.
#
#   sbatch --partition=l40 --qos=l40 --time=01:00:00 \
#     scripts/prajna/qwen3_smoke_prajna.sbatch Qwen/Qwen3-8B
#
# WHY THIS EXISTS. `vllm-lrd-qwen3` (vLLM 0.8.5.post1 / torch 2.6.0 / transformers 4.51.3) was
# validated CPU-side only: config, tokenizer, ModelConfig, the c3 import surface, and the
# enable_thinking template. None of that runs a forward pass. `c3` writes nothing until the end
# and does not resume, so a model that loads but decodes badly costs the entire phase -- and the
# thinking arm is a multi-hour job. Ten minutes here buys that back.
#
# NOT the same gate as scripts/prajna/vllm_firsttoken_prajna.sbatch: that one validates the
# INTERVENTION seam (vLLM vs HF first-token equivalence under an InterventionSpec), which c3 does
# not use -- c3 is prompt-only, hooks=None. Run the first-token gate before an E9 arm on this env;
# run this one before a c3.
#
# Partition: any of l40 / a40 / dgx. The "route Qwen3 around dgx" rule of 2026-09-01 assumed 40 GB
# A100s; every dgx node this account has logged on is an A100-SXM4-80GB (CLAUDE.md Corrections #10),
# so dgx is the ROOMIEST card, not the tightest. What dgx has instead is a bad node: cn11-dgx hung
# `import vllm` for a full hour on 2026-09-03 (job 301772) and failed two unrelated vLLM launches
# the same morning -- pass --exclude=cn11-dgx until an admin clears it. The #SBATCH defaults below
# are l40 only because that is where the reference timings were taken; pass --partition/--qos.
#SBATCH --job-name=lrd-qwen3-smoke
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --gres=gpu:1
#SBATCH --partition=l40
#SBATCH --qos=l40
#SBATCH --time=01:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err
#SBATCH --export=NONE
set -uo pipefail

MODEL_ARG="${1:-Qwen/Qwen3-8B}"
REPO="${SLURM_SUBMIT_DIR:?SLURM_SUBMIT_DIR unset — submit with sbatch, from the repo root}"
[[ -f "$REPO/scripts/prajna/prajna_env.sh" ]] || {
  echo "ERROR: $REPO does not look like the LRD repo root — sbatch from the repo root." >&2; exit 2; }
export LRD_REPO="$REPO"
# Positional, not env: --export=NONE drops an exported LRD_MODEL (CLAUDE.md's standing trap).
export LRD_MODEL="$MODEL_ARG"
# shellcheck disable=SC1091
source "$REPO/scripts/prajna/prajna_env.sh"
cd "$REPO"

VPY="$LRD_VLLM_PY"   # resolved from LRD_TAG by prajna_env.sh: Qwen3 -> vllm-lrd-qwen3
echo "========================================================"
echo "SLURM JOB ${SLURM_JOB_ID:-<none>} | node=$(hostname) | GPU=${CUDA_VISIBLE_DEVICES:-?}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
echo "model=$LRD_MODEL tag=$LRD_TAG"
echo "vllm interpreter: $VPY"
echo "========================================================"
[[ -x "$VPY" ]] || { echo "ERROR: vLLM interpreter not found: $VPY" >&2; exit 5; }
# Bounded: on 2026-09-03 this import never returned on cn11-dgx (job 301772) and burned the whole
# hour, with the two dependent c3 jobs flipping to DependencyNeverSatisfied. The same morning two
# unrelated vLLM launches on that node also never came up, while identical launches on cn14/cn17-dgx
# did, so a stall here is the node, not the env -- fail in 15 min and say so. A healthy node imports
# in ~3 min (a40, 301259; login node, 2m42s FS-bound).
timeout 900 "$VPY" -c 'import vllm, torch, transformers; print("vllm", vllm.__version__, "| torch", torch.__version__, "| transformers", transformers.__version__)'
rc_imp=$?
if (( rc_imp == 124 )); then
  echo "ERROR: import vllm/torch hung for 15 min on $(hostname) -- suspect the node (cf. cn11-dgx 2026-09-03);" \
       "resubmit the chain with --exclude=$(hostname | cut -d. -f1)" >&2
  exit 5
fi
(( rc_imp == 0 )) || exit 5

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
# Mirror e8_prajna.sbatch's vLLM block EXACTLY -- this smoke gates c3, so it must run under c3's
# runtime, and on 2026-09-03 (job 301929) it did not: vLLM 0.8.5's V1 engine forks its EngineCore,
# and `run_eval` calls `get_device()` -> `torch.cuda.is_available()` first, which poisons the fork
# (torch raises "Cannot re-initialize CUDA in forked subprocess") while vLLM's own spawn guard only
# checks `torch.cuda.is_initialized()`, which stays False. The 0.7.3 env ran in-process and never
# cared. `spawn` re-imports the script in the child, so scripts/qwen3_vllm_smoke.py keeps its
# `if __name__ == "__main__":` guard for that reason.
export VLLM_LOGGING_LEVEL="${VLLM_LOGGING_LEVEL:-WARNING}"
export TOKENIZERS_PARALLELISM=false
export VLLM_WORKER_MULTIPROC_METHOD=spawn
"$REPO/.venv/bin/python" scripts/prajna/prefetch_prajna.py --check --model "$LRD_MODEL" || exit 4

rc=0
# Two processes, not two loops in one: a second LLM() in the same process either fights the first
# for VRAM or silently reuses its cached runner -- and its max_model_len, which differs per mode.
echo; echo "############ thinking ON (registry cap) ############"
E5_ENABLE_THINKING=1 "$VPY" scripts/qwen3_vllm_smoke.py --model "$LRD_MODEL" --n "${SMOKE_N:-8}" || rc=$?

echo; echo "############ thinking OFF (PC_MAX_NEW=1024, as c3 sets it) ############"
E5_ENABLE_THINKING=0 PC_MAX_NEW=1024 "$VPY" scripts/qwen3_vllm_smoke.py --model "$LRD_MODEL" --n "${SMOKE_N:-8}" || rc=$?

echo; echo "qwen3 smoke finished rc=$rc"
exit $rc
