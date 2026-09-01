#!/bin/bash
# Measure the peak GPU memory of the extract model pass. Submit FROM THE REPO ROOT:
#
#   sbatch --partition=l40 --qos=l40 --gres=gpu:1 --time=01:00:00 \
#          scripts/prajna/measure_gpu_peak.sbatch Qwen/Qwen3-8B
#
# The model arrives POSITIONALLY — this job is --export=NONE, so `LRD_MODEL=... sbatch ...` is
# silently dropped and you would measure prajna_env.sh's default model instead.
#
# Why a separate job rather than the extract phase: `load_or_extract_acts` returns early once the
# cache is on disk, so re-running `e9_prajna.sbatch extract` measures nothing, and deleting a
# 33-46 GB cache to force re-extraction is expensive and unsafe while downstream jobs read it.
# scripts/measure_gpu_peak.py runs only the worst-case (longest-prompt) batches, which is where
# the allocator high-water mark is set, so a few minutes reproduces the real peak. Small and
# CPU-light: an L40S is plenty, never submit this to dgx.
#SBATCH --job-name=lrd-gpumem
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --partition=l40
#SBATCH --qos=l40
#SBATCH --gres=gpu:1
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err
#SBATCH --export=NONE
set -euo pipefail

MODEL_ARG="${1:-}"

REPO="${SLURM_SUBMIT_DIR:?SLURM_SUBMIT_DIR unset — submit with sbatch, from the repo root}"
[[ -f "$REPO/scripts/prajna/prajna_env.sh" ]] || {
  echo "ERROR: $REPO does not look like the LRD repo root — sbatch from the repo root." >&2; exit 2; }
export LRD_REPO="$REPO"
[[ -n "$MODEL_ARG" ]] && export LRD_MODEL="$MODEL_ARG"
# shellcheck disable=SC1091
source "$REPO/scripts/prajna/prajna_env.sh"
cd "$REPO"

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1

PY="$REPO/.venv/bin/python"
[[ -x "$PY" ]] || { echo "ERROR: $PY missing — run scripts/prajna/setup_prajna.sh first." >&2; exit 1; }

echo "========================================================"
echo "SLURM JOB ${SLURM_JOB_ID:-<not-under-slurm>} | phase=gpumem | node=$(hostname) | GPU=${CUDA_VISIBLE_DEVICES:-?}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
echo "model=$LRD_MODEL tag=$LRD_TAG n=$LRD_N_SAMPLES repo=$REPO HF_HOME=$HF_HOME"
echo "========================================================"

# Independent of torch's own counters: this includes the CUDA context, which torch does not see.
GPU_PEAK_FILE="$(mktemp)"
( while true; do
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null \
      | sort -rn | head -1 >> "$GPU_PEAK_FILE"
    sleep 5
  done ) &
GPU_SAMPLER_PID=$!
# shellcheck disable=SC2064
trap "kill $GPU_SAMPLER_PID 2>/dev/null || true" EXIT

"$PY" scripts/prajna/prefetch_prajna.py --check --model "$LRD_MODEL"

rc=0
"$PY" scripts/measure_gpu_peak.py \
  --model "$LRD_MODEL" \
  --n-samples "$LRD_N_SAMPLES" \
  --batch-size "${LRD_EXTRACT_BATCH:-128}" \
  --n-longest "${LRD_N_LONGEST:-256}" || rc=$?

kill "$GPU_SAMPLER_PID" 2>/dev/null || true
GPU_PEAK_MIB="$(sort -rn "$GPU_PEAK_FILE" 2>/dev/null | head -1)"
GPU_TOTAL_MIB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | sort -rn | head -1)"
if [[ -n "$GPU_PEAK_MIB" && -n "$GPU_TOTAL_MIB" ]]; then
  echo "peak GPU memory (nvidia-smi, ${GPU_PEAK_MIB} MiB of ${GPU_TOTAL_MIB} MiB) = $(( 100 * GPU_PEAK_MIB / GPU_TOTAL_MIB ))% of card"
fi
rm -f "$GPU_PEAK_FILE"

echo "phase gpumem finished rc=$rc"
exit "$rc"
