#!/bin/bash
# E8 ("language substitution" workshop paper) job for Prajna — single A100 on the dgx partition.
# Submit FROM THE REPO ROOT via scripts/prajna/submit_e8.sh, or directly:
#   sbatch scripts/prajna/e8_prajna.sbatch <extract|c3|d1|b2|d2> [huggingface/model-id]
#
# The optional 2nd argument sets the model. Pass it POSITIONALLY — this job runs --export=NONE, so
# `LRD_MODEL=... sbatch ...` is silently dropped and every job would run the prajna_env default.
#
# Phases (phase granularity IS the checkpointing — nothing resumes mid-phase except d1, which
# shards per (lang, arm, cell) and skips existing shards):
#
#   extract  build the n=7500 activation cache for $LRD_MODEL (no-op if already present).
#            Prajna has no S3 access, so the H100-era caches are re-derived here rather than
#            transferred. Deterministic given the same corpus + seed; the b2 phase asserts the
#            rebuilt basis matches the banked one where both exist (Qwen2.5-3B).
#   c3       prompt-level control (C3 / paper §6). NEEDS NO CACHE AND NO SUBSPACE — no hooks are
#            installed at all — so it can run first, or concurrently with extract on another node.
#   d1       Zhao's 4x4 lambda grid replication (D1 / paper §8). Needs the cache.
#   b2       fidelity-locked evaluation on the frozen test half (B2 / confirms paper §5).
#            Needs the cache AND results/E8/lambda_reselect_<tag>.csv from scripts/e8_lambda_reselect.py.
#   d2       layer-permutation A/B: the released code's actual (2a+1) schedule vs matched layers
#            (D2 / paper §8). Needs the cache.
#
# NOTE sbatch spools this script, so paths derive from SLURM_SUBMIT_DIR, not $0.
#SBATCH --job-name=lrd-e8
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --gres=gpu:1
#SBATCH --partition=dgx
#SBATCH --qos=dgx
#SBATCH --time=12:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err
#SBATCH --export=NONE
set -euo pipefail

PHASE="${1:?usage: sbatch e8_prajna.sbatch <extract|c3|d1|b2|d2> [model]}"
MODEL_ARG="${2:-}"

# --export=NONE gives a clean env, so no stale E5_*/E7_*/E8_* export from the login shell can
# leak in (the E5_TROUGH class of bug). Everything needed is re-established below.
REPO="${SLURM_SUBMIT_DIR:?SLURM_SUBMIT_DIR unset — submit with sbatch, from the repo root}"
[[ -f "$REPO/scripts/prajna/prajna_env.sh" ]] || {
  echo "ERROR: $REPO does not look like the LRD repo root — sbatch from the repo root." >&2; exit 2; }
export LRD_REPO="$REPO"
# The model MUST arrive as a positional argument, not an env var: this job runs --export=NONE, so
# an LRD_MODEL exported by the submitting shell is dropped and prajna_env.sh would silently fall
# back to its default model. Setting it here, before sourcing, makes prajna_env's ${LRD_MODEL:-...}
# pick it up (and derive LRD_TAG from it).
[[ -n "$MODEL_ARG" ]] && export LRD_MODEL="$MODEL_ARG"
# shellcheck disable=SC1091
source "$REPO/scripts/prajna/prajna_env.sh"
cd "$REPO"
PY="$REPO/.venv/bin/python"
[[ -x "$PY" ]] || { echo "ERROR: $PY missing — run scripts/prajna/setup_prajna.sh first." >&2; exit 1; }

echo "========================================================"
echo "SLURM JOB ${SLURM_JOB_ID:-<not-under-slurm>} | phase=$PHASE | node=$(hostname) | GPU=${CUDA_VISIBLE_DEVICES:-?}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
echo "model=$LRD_MODEL tag=$LRD_TAG n=$LRD_N_SAMPLES repo=$REPO HF_HOME=$HF_HOME"
echo "========================================================"

# Force HF offline for compute (see e7_prajna.sbatch for the full rationale: a MITM'd-but-reachable
# hub makes extract's download path raise an uncaught SSLError, whereas offline raises the
# LocalEntryNotFoundError that IS caught and falls through to extraction). The sync at the end
# explicitly re-enables online.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
"$PY" scripts/prajna/prefetch_prajna.py --check --model "$LRD_MODEL"

# Decode settings shared by every generative phase. Batch/token caps are conservative for a
# 40 GB A100 at 7B/bf16 with a 512-token cap; raise E5_EVAL_MAX_BATCH_TOKENS if nvidia-smi shows
# headroom (on MPS bigger batches backfired via swap — that does not apply here).
export E5_TASKS=mgsm
export E5_EVAL_BATCH="${E5_EVAL_BATCH:-32}"
export E5_EVAL_MAX_BATCH_TOKENS="${E5_EVAL_MAX_BATCH_TOKENS:-16384}"
export HTH_DTYPE="${HTH_DTYPE:-bf16}"

CACHE="$REPO/data/activations/acts_${LRD_TAG}_n${LRD_N_SAMPLES}_stratified-s0.pt"
RESELECT="$REPO/results/E8/lambda_reselect_${LRD_TAG}.csv"

require_cache() {
  [[ -s "$CACHE" ]] || { echo "ERROR: activation cache missing: $CACHE" >&2
    echo "       run the 'extract' phase for this model first." >&2; exit 3; }
  echo "using activation cache $CACHE ($(du -h "$CACHE" | cut -f1))"
}

not_implemented() {
  echo "ERROR: phase '$1' has no entry point yet — $2" >&2
  echo "       (declared here so the submit chain and walltimes are settled; see" >&2
  echo "        docs/workshop_proposal_and_plan.md §4 for the spec.)" >&2
  exit 4
}

rc=0
case "$PHASE" in
  extract)
    "$PY" scripts/e5_scaleout.py --extract-only --models "$LRD_MODEL" \
          --n-samples "$LRD_N_SAMPLES" --batch-size 128 || rc=$?
    ;;

  c3)
    # No cache, no subspace, no hooks. ~3 conditions x 10 langs x 125 items = 3750 generations.
    E5_MODEL="$LRD_MODEL" "$PY" scripts/e8_prompt_control.py || rc=$?
    ;;

  d1)
    require_cache
    # Shards per (lang, arm, cell) under results/E7/<tag>/lambda_grid/ and skips existing shards,
    # so a walltime kill is resumable by resubmitting this same phase.
    E5_MODEL="$LRD_MODEL" E5_N_SAMPLES="$LRD_N_SAMPLES" \
      LG_LANGS="${LG_LANGS:-de,te,sw,bn,th,ru}" LG_N="${LG_N:-100}" \
      "$PY" scripts/e7_lambda_grid.py || rc=$?
    ;;

  b2)
    require_cache
    [[ -s "$RESELECT" ]] || { echo "ERROR: $RESELECT missing — run scripts/e8_lambda_reselect.py"\
      " (CPU, no GPU) and commit the result before submitting b2." >&2; exit 3; }
    not_implemented b2 "scripts/e8_locked_eval.py is not written yet"
    ;;

  d2)
    require_cache
    not_implemented d2 "scripts/e8_layer_permutation.py is not written yet"
    ;;

  *)
    echo "ERROR: unknown phase '$PHASE'" >&2; exit 2 ;;
esac

# Push artifacts to the HF results repo (the Prajna stand-in for the S3 results bucket). Explicitly
# online. Non-fatal: on an air-gapped compute node, re-run from the login node afterwards.
HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 HF_DATASETS_OFFLINE=0 "$PY" scripts/prajna/hf_sync_results.py \
  || echo "WARN: HF results sync failed (air-gapped node or missing HF_TOKEN) — run hf_sync_results.py from the login node."

echo "phase $PHASE finished rc=$rc"
exit "$rc"
