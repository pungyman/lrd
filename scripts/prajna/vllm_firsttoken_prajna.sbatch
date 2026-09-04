#!/bin/bash
# First-token vLLM/HF equivalence gate for the E9 grid model (Qwen2.5-7B).
#
#   sbatch scripts/prajna/vllm_firsttoken_prajna.sbatch [huggingface/model-id]
#
# WHY THIS AND NOT e9_prajna.sbatch's `smoke`. The smoke gate compares end-to-end `pred` agreement,
# which scripts/validate_vllm_firsttoken.py's own docstring calls "the wrong instrument": greedy
# decoding is chaotic, one bf16-flipped token cascades, and on a benchmark where most answers are
# wrong the wrong answers are near-arbitrary strings. Measured on the 7B sw smoke: 0.324 agreement
# on the CLEAN arm, where both engines run identical mathematics. This job runs the instrument that
# does discriminate — ONE forward pass per prompt (max_tokens=1), argmax + top-k logprobs, and a
# RELATIVE verdict (intervened vs the clean floor) that is robust to the engines' numerical floor.
#
# Three steps, two venvs: vLLM 0.7.3 pins an older transformers than the main venv, so importing
# the HF path under it fails on unrelated API drift (which would look like a validation failure).
# The spec is frozen to disk between them so both engines ablate with byte-identical M_s and lambda.
#
# SCOPE LIMIT, stated up front: validate_vllm_firsttoken.py builds its OWN InterventionSpec
# (diffPCA at cfg.rank, bands from place_bands(trough_layer(...))). Qwen2.5-7B is not in the trough
# table, so it takes the ~0.6*n_layers fallback — those are NOT E9's bands (E9 uses
# paper_fixed_schedule: ablate 10..19, re-inject 20..27). This job therefore validates the ENGINE's
# intervention math on the shared intervention_spec seam that E9 rides on; it does not exercise an
# E9 arm's frozen AffineSpec. Pointing it at results/E9/<tag>/e9_specs/ is the strictly better gate.
#SBATCH --job-name=vllm-ft-7b
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=192G
#SBATCH --gres=gpu:1
#SBATCH --partition=dgx
#SBATCH --qos=dgx
#SBATCH --time=02:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err
#SBATCH --export=NONE
set -euo pipefail

MODEL_ARG="${1:-}"
REPO="${SLURM_SUBMIT_DIR:?SLURM_SUBMIT_DIR unset — submit with sbatch, from the repo root}"
[[ -f "$REPO/scripts/prajna/prajna_env.sh" ]] || {
  echo "ERROR: $REPO does not look like the LRD repo root." >&2; exit 2; }
export LRD_REPO="$REPO"
# Positional, not env: this job is --export=NONE, so an exported LRD_MODEL would be dropped.
[[ -n "$MODEL_ARG" ]] && export LRD_MODEL="$MODEL_ARG"
# shellcheck disable=SC1091
source "$REPO/scripts/prajna/prajna_env.sh"
cd "$REPO"

PY="$REPO/.venv/bin/python"
VPY="${E9_VLLM_PY:-/home/vis-comp/vaibhav.rathore/miniconda3/envs/vllm-lrd/bin/python}"
[[ -x "$PY"  ]] || { echo "ERROR: $PY missing — run setup_prajna.sh first." >&2; exit 1; }
[[ -x "$VPY" ]] || { echo "ERROR: vLLM interpreter not found: $VPY" >&2; exit 5; }

N="${FT_N:-48}"
LANGS="${FT_LANGS:-en,sw}"
TOPK="${FT_TOPK:-5}"
MAX_DROP="${FT_MAX_DROP:-0.10}"
SPEC="$REPO/results/vllm_ft_spec_${LRD_TAG}.pt"
HF_OUT="$REPO/results/vllm_ft_hf_${LRD_TAG}.json"
VL_OUT="$REPO/results/vllm_ft_vllm_${LRD_TAG}.json"

echo "========================================================"
echo "SLURM JOB ${SLURM_JOB_ID:-<none>} | first-token gate | node=$(hostname) | GPU=${CUDA_VISIBLE_DEVICES:-?}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
echo "model=$LRD_MODEL tag=$LRD_TAG n=$N/lang langs=$LANGS topk=$TOPK max_drop=$MAX_DROP"
echo "========================================================"

# Offline for compute (same rationale as e9_prajna.sbatch: a reachable-but-MITM'd hub raises an
# uncaught SSLError on the download path, whereas offline raises the caught LocalEntryNotFoundError).
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export VLLM_LOGGING_LEVEL="${VLLM_LOGGING_LEVEL:-WARNING}"
export TOKENIZERS_PARALLELISM=false
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export E5_N_SAMPLES="$LRD_N_SAMPLES"

CACHE="$REPO/data/activations/acts_${LRD_TAG}_n${LRD_N_SAMPLES}_stratified-s0.pt"
[[ -s "$CACHE" ]] || { echo "ERROR: activation cache missing: $CACHE" >&2; exit 3; }
echo "using activation cache $CACHE"

rc=0
echo "== 1/3: HF engine (main venv) — freeze spec + capture first tokens =="
"$PY" scripts/validate_vllm_firsttoken.py --emit hf \
      --model "$LRD_MODEL" --n "$N" --langs "$LANGS" --topk "$TOPK" \
      --spec-out "$SPEC" --out "$HF_OUT" || rc=$?

if [[ "$rc" == "0" ]]; then
  echo "== 2/3: vLLM engine (isolated env) — SAME frozen spec =="
  "$VPY" -c 'import vllm, torch; print("vllm", vllm.__version__, "| torch", torch.__version__)'
  "$VPY" scripts/validate_vllm_firsttoken.py --emit vllm \
        --model "$LRD_MODEL" --n "$N" --langs "$LANGS" --topk "$TOPK" \
        --spec-in "$SPEC" --out "$VL_OUT" || rc=$?
fi

if [[ "$rc" == "0" ]]; then
  echo "== 3/3: compare (relative: intervened vs clean floor) =="
  "$PY" scripts/validate_vllm_firsttoken.py --compare "$HF_OUT" "$VL_OUT" \
        --max-drop "$MAX_DROP" || rc=$?
fi

echo "first-token gate finished rc=$rc"
exit "$rc"
