#!/bin/bash
# E3 rank sweep ("rho vs layer vs rank") job for Prajna.
# Submit FROM THE REPO ROOT:
#   sbatch scripts/prajna/e3_prajna.sbatch <sweep|mgsmacts|sweepmgsm> [huggingface/model-id]
#
# The optional 2nd argument sets the model. Pass it POSITIONALLY — this job runs --export=NONE, so
# `LRD_MODEL=... sbatch ...` is silently dropped and every job would run the prajna_env default.
#
# Phases:
#
#   sweep      VERSION A. scripts/e3_rank_sweep.py in `math` mode: fit on the TRAIN half of the
#              n=7500 MATH cache, evaluate held-out translation vectors from the TEST half, over a
#              rank ladder. A strict extension of the committed E3 protocol (same 50/50 split,
#              same seed), so its rank-10 slice must reproduce the committed headline — the script
#              prints the trough for that comparison. CPU ONLY: this is linear algebra over an
#              existing cache, so it does NOT request a GPU and does NOT need the dgx partition.
#              It therefore never queues behind the E9 GPU work.
#
#   mgsmacts   VERSION B, step 1. scripts/e3_mgsm_acts.py: build the MGSM activation cache in all
#              11 languages, 0-shot. The ONLY GPU work in this file, and small — MGSM is 250
#              parallel problems against MATH's 7500. Idempotent: exits immediately if the cache
#              is already on disk. Does NOT need dgx: measured 2026-09-01 at 5m57s (R1-Distill,
#              300106) and 5m15s (Qwen3-8B, 300107) on one L40S. Submit it with
#              `--partition=l40 --qos=l40 --gres=gpu:1 --time=04:00:00` and leave the A100s alone.
#
#   sweepmgsm  VERSION B, step 2. The same sweep in `mgsm` mode: fit on ALL of MATH, evaluate
#              translation vectors built from the MGSM cache. Cross-corpus — the subspace never
#              sees the benchmark every intervention number is measured on. CPU only, like `sweep`.
#
# Phase granularity is the checkpointing: nothing here resumes mid-phase, and nothing needs to.
# `sweep` and `sweepmgsm` overwrite their own model-stamped CSV, which is safe and is the only way.
#
# Both sweep phases now ALSO write a per-pair side file, E3_pairrho_<mode>_<tag>_n<N>.csv — one row
# per (layer, subspace, rank, language pair) instead of the 55-pair average. Same compute, ~52k
# rows. It exists to settle the en/zh pivot cross seen in the committed E3.2 pair heatmap at the
# trough (2026-08-31 read); the job prints a pivot-vs-other gap at the trough and at the last layer.
# Set E3R_PAIRS=0 to skip it. The primary CSV is unchanged, so the paper figures are unaffected.
#
# NOTE sbatch spools this script, so paths derive from SLURM_SUBMIT_DIR, not $0.
#SBATCH --job-name=lrd-e3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=192G
#SBATCH --time=06:00:00
#SBATCH --partition=a40
#SBATCH --qos=a40
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err
#SBATCH --export=NONE
#
# On partitions and QOS. Prajna has no CPU-only queue, and **QOS must name the same thing as the
# partition** — the account's QOS list is {a40, debug, dgx, dgx-mpi, gh200, interactive, l4, l40,
# normal} and submitting with neither set fails outright with `Invalid qos specification` (the
# default partition is l40, whose default QOS is not valid here). So the header pins **a40**, and
# deliberately requests **no --gres**: the two sweep phases are linear algebra and want only cores
# and RAM. a40 also keeps them off `dgx`, where the E9 work runs — that separation is the point.
#
# `mgsmacts` is the one phase that needs a card. Give it the A100 resources on the command line:
#
#   sbatch --partition=dgx --qos=dgx --gres=gpu:1 --time=02:00:00 \
#          scripts/prajna/e3_prajna.sbatch mgsmacts Qwen/Qwen2.5-7B-Instruct
#
# Both partition AND qos must be `dgx` there or the job pends forever with Job's_QOS_not_permitted.
set -euo pipefail

PHASE="${1:?usage: sbatch e3_prajna.sbatch <sweep|mgsmacts|sweepmgsm> [model]}"
MODEL_ARG="${2:-}"

REPO="${SLURM_SUBMIT_DIR:?SLURM_SUBMIT_DIR unset — submit with sbatch, from the repo root}"
[[ -f "$REPO/scripts/prajna/prajna_env.sh" ]] || {
  echo "ERROR: $REPO does not look like the LRD repo root — sbatch from the repo root." >&2; exit 2; }
export LRD_REPO="$REPO"
# The model MUST arrive positionally: --export=NONE drops an exported LRD_MODEL and prajna_env.sh
# would silently fall back to its default model.
[[ -n "$MODEL_ARG" ]] && export LRD_MODEL="$MODEL_ARG"
# shellcheck disable=SC1091
source "$REPO/scripts/prajna/prajna_env.sh"
cd "$REPO"

# Compute nodes are air-gapped. prajna_env.sh does NOT set these — every sbatch in this directory
# exports them itself, and omitting them does not fail fast: HF then tries the network and dies
# with an httpx ConnectError at model load instead of reading the prefetched snapshot. The results
# sync at the bottom re-enables online access explicitly for its own call.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1

PY="$REPO/.venv/bin/python"
[[ -x "$PY" ]] || { echo "ERROR: $PY missing — run scripts/prajna/setup_prajna.sh first." >&2; exit 1; }

echo "========================================================"
echo "SLURM JOB ${SLURM_JOB_ID:-<not-under-slurm>} | phase=$PHASE | node=$(hostname)"
echo "model=$LRD_MODEL tag=$LRD_TAG n=$LRD_N_SAMPLES repo=$REPO HF_HOME=$HF_HOME"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo "(no GPU — expected for the sweep phases)"
echo "========================================================"

# GPU high-water sampler for the mgsmacts phase — see the long rationale in e9_prajna.sbatch.
# No-ops on the CPU-only sweep phases, which have no GPU allocated.
GPU_PEAK_FILE="$(mktemp)"
if nvidia-smi -L >/dev/null 2>&1; then
  ( while true; do
      nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null \
        | sort -rn | head -1 >> "$GPU_PEAK_FILE"
      sleep 15
    done ) &
  GPU_SAMPLER_PID=$!
  # shellcheck disable=SC2064
  trap "kill $GPU_SAMPLER_PID 2>/dev/null || true" EXIT
fi

CACHE="$REPO/data/activations/acts_${LRD_TAG}_n${LRD_N_SAMPLES}_stratified-s0.pt"
MGSM_ACTS="$REPO/data/activations/mgsm_acts_${LRD_TAG}_nshot0.pt"

require_cache() {
  # -s follows symlinks, which is what we want: the 7B cache is routinely a link into
  # ~/shaanil/LRD-mmlu, so a size check on the link itself would report 112 bytes and pass a
  # broken link. `ls -la` is printed so the log records which worktree actually served it.
  [[ -s "$CACHE" ]] || { echo "ERROR: activation cache missing or a dangling symlink: $CACHE" >&2
    echo "       run the E9 'extract' phase for this model first." >&2; exit 3; }
  ls -la "$CACHE"
  echo "using activation cache $CACHE ($(du -hL "$CACHE" | cut -f1))"
}

require_mgsm_acts() {
  [[ -s "$MGSM_ACTS" ]] || { echo "ERROR: MGSM activation cache missing: $MGSM_ACTS" >&2
    echo "       run the 'mgsmacts' phase for this model first." >&2; exit 3; }
  echo "using MGSM activations $MGSM_ACTS ($(du -hL "$MGSM_ACTS" | cut -f1))"
}

# The rank ladder. alg1/none are capped at L-1=10 by construction and the script drops the ranks
# above that for them rather than reporting numerical noise; diffpca carries the whole ladder.
export E3R_RANKS="${E3R_RANKS:-1,2,3,5,10,20,50,100}"

rc=0
case "$PHASE" in
  sweep)
    require_cache
    E3R_MODE=math "$PY" scripts/e3_rank_sweep.py || rc=$?
    ;;

  mgsmacts)
    # The only GPU phase. 0-shot on purpose — MGSM's few-shot exemplars are localized per language,
    # so an 8-shot prompt would make the final-token residual mostly about the exemplar block and
    # inflate the language signal for the wrong reason.
    export E3M_NSHOT="${E3M_NSHOT:-0}"
    export E3M_SPLIT="${E3M_SPLIT:-test}"
    export E3M_BATCH="${E3M_BATCH:-16}"
    "$PY" scripts/e3_mgsm_acts.py || rc=$?
    ;;

  sweepmgsm)
    require_cache
    require_mgsm_acts
    E3R_MODE=mgsm "$PY" scripts/e3_rank_sweep.py || rc=$?
    ;;

  *)
    echo "ERROR: unknown phase '$PHASE' (want sweep|mgsmacts|sweepmgsm)" >&2; exit 2 ;;
esac

# Push artifacts to the HF results repo. Explicitly online; non-fatal, because compute nodes are
# air-gapped — re-run scripts/prajna/hf_sync_results.py from the login node afterwards.
HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 HF_DATASETS_OFFLINE=0 "$PY" scripts/prajna/hf_sync_results.py \
  || echo "WARN: HF results sync failed (air-gapped node or missing HF_TOKEN) — run hf_sync_results.py from the login node."

if [[ -n "${GPU_SAMPLER_PID:-}" ]]; then
  kill "$GPU_SAMPLER_PID" 2>/dev/null || true
  GPU_PEAK_MIB="$(sort -rn "$GPU_PEAK_FILE" 2>/dev/null | head -1)"
  GPU_TOTAL_MIB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | sort -rn | head -1)"
  if [[ -n "$GPU_PEAK_MIB" && -n "$GPU_TOTAL_MIB" ]]; then
    echo "peak GPU memory (nvidia-smi, ${GPU_PEAK_MIB} MiB of ${GPU_TOTAL_MIB} MiB) = $(( 100 * GPU_PEAK_MIB / GPU_TOTAL_MIB ))% of card"
  fi
  rm -f "$GPU_PEAK_FILE"
fi

echo "phase $PHASE finished rc=$rc"
exit "$rc"
