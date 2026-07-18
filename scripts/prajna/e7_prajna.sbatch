#!/bin/bash
# E7 phase job for Prajna (single A100 on the dgx partition). Submit FROM THE REPO ROOT via
# scripts/prajna/submit_e7_qwen3b.sh (which sets --job-name/--time per phase), or directly:
#   sbatch scripts/prajna/e7_prajna.sbatch <extract|core|nb08|p4|all>
#
# Phases (the chain is NOT resumable inside a phase — phase granularity IS the checkpointing):
#   extract  build the n=7500 activation cache only (no-op if present)
#   core     extract (no-op if cached) + P0 smoke + P1 trough + nb06 clean + nb07 alg1   (~6-10 h)
#   nb08     P0+P1 (cheap, re-derived) + nb08 DiffPCA head-to-head + nb09 figures        (the long one)
#   p4       P0+P1 + e6_phase2_behavioral operator x span matrix                          (the E7 payload)
#   all      the whole chain in one job (only if the queue allows a very long walltime)
#
# NOTE sbatch spools this script, so paths are derived from SLURM_SUBMIT_DIR, not $0.
#SBATCH --job-name=lrd-e7
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --gres=gpu:1
#SBATCH --partition=dgx
#SBATCH --qos=dgx
#SBATCH --time=60:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err
#SBATCH --export=NONE
set -euo pipefail

PHASE="${1:?usage: sbatch e7_prajna.sbatch <extract|core|nb08|p4|all>}"

# --export=NONE gives a clean env (no stale E5_*/E7_* exports from the login shell — the E5_TROUGH
# class of bug); everything needed is re-established from prajna_env.sh + ~/.lrd_secrets.
REPO="${SLURM_SUBMIT_DIR:?SLURM_SUBMIT_DIR unset — submit with sbatch, from the repo root}"
[[ -f "$REPO/scripts/prajna/prajna_env.sh" ]] || {
  echo "ERROR: $REPO does not look like the LRD repo root — sbatch from the repo root." >&2; exit 2; }
export LRD_REPO="$REPO"
# shellcheck disable=SC1091
source "$REPO/scripts/prajna/prajna_env.sh"
cd "$REPO"
PY="$REPO/.venv/bin/python"
[[ -x "$PY" ]] || { echo "ERROR: $PY missing — run scripts/prajna/setup_prajna.sh first." >&2; exit 1; }

echo "========================================================"
echo "SLURM JOB $SLURM_JOB_ID | phase=$PHASE | node=$(hostname) | GPU=${CUDA_VISIBLE_DEVICES:-?}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
echo "model=$LRD_MODEL n=$LRD_N_SAMPLES repo=$REPO HF_HOME=$HF_HOME"
echo "========================================================"

# Force HF fully offline for the compute work. The prefetch guarantees every network artifact is on
# the shared FS, so the run never needs the hub — and forcing offline sidesteps the mixed-connectivity
# trap: on a node where the hub is reachable-but-MITM'd, extract.load_or_extract_acts calls
# _download_acts_from_hf FIRST, whose except only catches EntryNotFoundError/RepositoryNotFoundError;
# a raw SSLError/ProxyError would propagate and kill extraction. Offline makes that path raise
# LocalEntryNotFoundError (a subclass that IS caught), so it falls cleanly through to extraction.
# The end-of-job sync explicitly re-enables online (below) since it must reach the hub.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
echo "HF offline mode forced for compute phases (prefetched shared-FS cache only)"

# Preflight: every network artifact must already be local; fails in seconds, not mid-run. Also
# refuses a non-mgsm E5_TASKS, whose extra datasets the prefetch does NOT stage (E7 is MGSM-only).
"$PY" scripts/prajna/prefetch_prajna.py --check --model "$LRD_MODEL"

# Per-notebook cell timeout: nb08's rank-sweep cell can exceed e5_scaleout's 86400 s default at 3B
# with per-language tuning; 72 h keeps nbconvert from killing a healthy long cell.
NB_TIMEOUT=259200
TROUGH_JSON="$REPO/results/trough_${LRD_TAG}.json"

extract() {
  "$PY" scripts/e5_scaleout.py --extract-only --models "$LRD_MODEL" \
        --n-samples "$LRD_N_SAMPLES" --batch-size 128
}

# nb08/p4 CONSUME the trough core measured (they do NOT re-measure it). This mirrors a monolithic
# e5_scaleout run — measure once, seed everything from it — which (a) makes cross-phase band seeding
# provenance-identical instead of each phase re-deriving it, (b) removes the PARALLEL=1 race where two
# jobs would rewrite trough_<tag>.json / nb04's shared CSV at once, and (c) saves the redundant ~15-min
# nb04 per phase. --no-smoke: core already gated G0, so afterok means smoke passed. If core's
# measurement failed, the JSON is absent -> unset -> tuning._resolve_trough falls to the dict (layer
# 25 for this model), exactly as core itself did. --n-samples keeps the wrapper's cache gate in
# lockstep with the LRD_N_SAMPLES the extraction used.
consume_trough_env() {
  if [[ -s "$TROUGH_JSON" ]]; then
    export E5_TROUGH_JSON="$TROUGH_JSON"
    echo "seeding bands from core's measured trough: $TROUGH_JSON"
  else
    unset E5_TROUGH_JSON
    echo "WARN: $TROUGH_JSON absent (core's trough measurement failed?) -> dict/0.6*depth seeding"
  fi
}

rc=0
case "$PHASE" in
  extract)
    extract || rc=$? ;;
  core)
    extract
    scripts/run_e7_singlecard.sh --no-pull "$LRD_MODEL" --n-samples "$LRD_N_SAMPLES" \
        --timeout "$NB_TIMEOUT" --no-e6 --notebooks 06_E5_benchmarks 07_E5_replication || rc=$? ;;
  nb08)
    consume_trough_env
    scripts/run_e7_singlecard.sh --no-pull "$LRD_MODEL" --n-samples "$LRD_N_SAMPLES" \
        --timeout "$NB_TIMEOUT" --no-smoke --no-measure-trough \
        --no-e6 --notebooks 08_E5_diffpca_headtohead 09_E5_figures || rc=$? ;;
  p4)
    consume_trough_env
    # empty --notebooks skips the notebook loop; the E6 operator matrix (P4) then runs.
    scripts/run_e7_singlecard.sh --no-pull "$LRD_MODEL" --n-samples "$LRD_N_SAMPLES" \
        --timeout "$NB_TIMEOUT" --no-smoke --no-measure-trough --notebooks || rc=$? ;;
  all)
    extract
    scripts/run_e7_singlecard.sh --no-pull "$LRD_MODEL" --n-samples "$LRD_N_SAMPLES" \
        --timeout "$NB_TIMEOUT" || rc=$? ;;
  *)
    echo "ERROR: unknown phase '$PHASE'" >&2; exit 2 ;;
esac

# Push artifacts to the HF results repo. Explicitly online (the compute phases forced offline above).
# Non-fatal: on a truly air-gapped compute node this still fails — re-run hf_sync_results.py from the
# login node afterwards (the handoff documents this as the routine post-phase step anyway).
HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 HF_DATASETS_OFFLINE=0 "$PY" scripts/prajna/hf_sync_results.py \
  || echo "WARN: HF results sync failed (air-gapped node or missing HF_TOKEN) — run hf_sync_results.py from the login node."

echo "phase $PHASE finished rc=$rc"
exit "$rc"
