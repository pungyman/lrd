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
# Partition: NOT dgx. Qwen3-8B peaked at 33.88 GiB of a 44.40 GiB L40S on the HF path, and a 40 GB
# A100 is TIGHTER than the 46 GB L40S/A40 -- the campaign has routed this work around dgx since
# 2026-09-01. Pass --partition/--qos explicitly; the #SBATCH defaults below are l40 for that reason.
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
"$VPY" -c 'import vllm, torch, transformers; print("vllm", vllm.__version__, "| torch", torch.__version__, "| transformers", transformers.__version__)' || exit 5

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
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
