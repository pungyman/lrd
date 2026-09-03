#!/bin/bash
# E10 ("does ablation erase language, or only move it?") job for Prajna.
# Submit FROM THE REPO ROOT:
#   sbatch scripts/prajna/e10_prajna.sbatch <probe> [huggingface/model-id]
#
# The optional 2nd argument sets the model. Pass it POSITIONALLY — this job runs --export=NONE, so
# `LRD_MODEL=... sbatch ...` is silently dropped and the job runs the prajna_env default.
#
# Phases:
#
#   probe   scripts/e10_probe_erasure.py — the frozen-vs-retrained probe sweep, three slices
#           (layer / rank / dose). Projection only: LEACE at lambda=1 provably leaves no linear
#           probe above chance, so including it would measure its construction rather than the
#           subspace. Design: docs/experiments/E10_probe_erasure.md.
#
# NO GPU. This is linear algebra plus multinomial logistic fits over two cached activation sets.
# Prajna has no CPU-only queue and QOS must name the same thing as the partition, so the header
# pins **l40** (2-day limit, and off `dgx`/`a40` where the E9 and E3 work sit) and requests no
# --gres. If l40 is full, a40 is the drop-in alternative: `--partition=a40 --qos=a40`.
#
# DEPENDENCY: needs the MGSM activation cache, which the E3 `mgsmacts` phase builds. That phase is
# the one piece of GPU work in this chain and it fits comfortably on an L40 too (Qwen2.5-7B in
# bf16 is ~15 GB against 48 GB of card), so the whole E10 line can stay off `dgx`:
#
#   sbatch --partition=l40 --qos=l40 --gres=gpu:1 --time=02:00:00 \
#          scripts/prajna/e3_prajna.sbatch mgsmacts Qwen/Qwen2.5-7B-Instruct
#
# MEMORY is set by the MATH cache, not by the probe: torch.load pulls the whole ~33 GB n=7500
# tensor in at 7B. Lower --mem only if you also narrow E10_LAYERS.
#
# RESUME: the probe flushes results/E10/<tag>/E10_probe_erasure_<tag>_INFLIGHT.csv after every layer
# and a resubmit of the same phase skips the layers already in it, so a walltime kill costs at most
# one layer (the trough block, ~45 arms, is the big one). E10_RESUME=0 in the environment below
# forces a fresh run; a changed trough invalidates the file automatically.
#
# WALLTIME: 300223 (Qwen3-8B, l40, 16 threads) took 7.7 h. Do NOT size an a40 run from that figure
# unless the thread pin below is in place: 301105 ran 3.5x slower there without it.
#
# NOTE sbatch spools this script, so paths derive from SLURM_SUBMIT_DIR, not $0.
#SBATCH --job-name=lrd-e10
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=192G
#SBATCH --time=24:00:00      # ~1,265 multinomial fits; 5-11 h expected, 24 h is headroom
#SBATCH --partition=l40
#SBATCH --qos=l40
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err
#SBATCH --export=NONE
set -euo pipefail

PHASE="${1:?usage: sbatch e10_prajna.sbatch <probe> [model]}"
MODEL_ARG="${2:-}"

REPO="${SLURM_SUBMIT_DIR:?SLURM_SUBMIT_DIR unset — submit with sbatch, from the repo root}"
[[ -f "$REPO/scripts/prajna/prajna_env.sh" ]] || {
  echo "ERROR: $REPO does not look like the LRD repo root — sbatch from the repo root." >&2; exit 2; }
export LRD_REPO="$REPO"
# The model MUST arrive positionally: --export=NONE drops an exported LRD_MODEL.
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

# Pin BLAS/torch threads to the cgroup, not the node. OpenBLAS (numpy/sklearn) and torch size their
# pools from the visible core count: 64 on an a40 node, 32 on an l40, against the 16 this job is
# allowed. Job 301105 on cn39-a40 ran every layer ~3.5x slower than 300223 on cn44-l40 for the same
# work (L0 6562 s vs 1888 s), which is oversubscription, not a slower CPU -- and it timed out at 14 h
# with the trough block unfinished. Unset, this bites hardest exactly where the a40 fallback is used.
NT="${SLURM_CPUS_PER_TASK:-16}"
export OMP_NUM_THREADS="$NT" OPENBLAS_NUM_THREADS="$NT" MKL_NUM_THREADS="$NT"
echo "threads pinned to $NT (SLURM_CPUS_PER_TASK)"

echo "========================================================"
echo "SLURM JOB ${SLURM_JOB_ID:-<not-under-slurm>} | phase=$PHASE | node=$(hostname)"
echo "model=$LRD_MODEL tag=$LRD_TAG n=$LRD_N_SAMPLES repo=$REPO"
echo "========================================================"

CACHE="$REPO/data/activations/acts_${LRD_TAG}_n${LRD_N_SAMPLES}_stratified-s0.pt"
MGSM_ACTS="$REPO/data/activations/mgsm_acts_${LRD_TAG}_nshot0.pt"

rc=0
case "$PHASE" in
  probe)
    # -s follows symlinks: the 7B MATH cache is routinely a link into ~/shaanil/LRD-mmlu, so a
    # size check on the link itself would report 112 bytes and pass a broken link.
    [[ -s "$CACHE" ]] || { echo "ERROR: MATH cache missing or a dangling symlink: $CACHE" >&2; exit 3; }
    [[ -s "$MGSM_ACTS" ]] || { echo "ERROR: MGSM activations missing: $MGSM_ACTS" >&2
      echo "       run the E3 'mgsmacts' phase for this model first." >&2; exit 3; }
    ls -la "$CACHE" "$MGSM_ACTS"

    # Slices, not a factorial: the full cross is ~4,500 cells and days of CPU for three lines.
    export E10_SLICES="${E10_SLICES:-layer,rank,dose}"
    export E10_RANKS="${E10_RANKS:-1,2,3,5,10,20,50,100}"
    export E10_LAMS="${E10_LAMS:-0,0.25,0.5,0.75,1.0}"
    export E10_FOLDS="${E10_FOLDS:-5}"
    # 5 permutations at 3 layers, not 20 at all 28: under permuted labels the probe fits noise, so
    # the floor is ~1/L wherever it is taken, and measuring it everywhere cost ~70% of the job.
    export E10_PERMS="${E10_PERMS:-5}"
    export E10_FLOOR_LAYERS="${E10_FLOOR_LAYERS:-}"
    "$PY" scripts/e10_probe_erasure.py || rc=$?
    ;;

  *)
    echo "ERROR: unknown phase '$PHASE' (want probe)" >&2; exit 2 ;;
esac

HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 HF_DATASETS_OFFLINE=0 "$PY" scripts/prajna/hf_sync_results.py \
  || echo "WARN: HF results sync failed (air-gapped node or missing HF_TOKEN) — run hf_sync_results.py from the login node."

echo "phase $PHASE finished rc=$rc"
exit "$rc"
