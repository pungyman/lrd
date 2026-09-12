#!/bin/bash
#SBATCH --job-name=lrd-glm
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=256G
#SBATCH --time=24:00:00
#SBATCH --partition=dgx
#SBATCH --qos=dgx
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err
#SBATCH --export=NONE
# Submit from repo root. GPU phases require --gres=gpu:1; CPU phases request none.
# Arguments: phase ABSOLUTE_PYTHON_PATH [seed=0] [engine=hf] [label=glm-v1]
set -euo pipefail
PHASE="${1:?phase required}"
PY="${2:?absolute Python path required}"
SEED="${3:-0}"
ENGINE="${4:-hf}"
LABEL="${5:-glm-v1}"
[[ "$PY" = /* && -x "$PY" ]] || { echo 'Python must be an executable absolute path'; exit 2; }
[[ "$SEED" =~ ^[0-9]+$ && "$LABEL" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
[[ "$ENGINE" == hf || "$ENGINE" == vllm ]] || exit 2
export LRD_REPO="${SLURM_SUBMIT_DIR:?submit from repository root}"
cd "$LRD_REPO"
export LRD_MODEL=zai-org/GLM-Z1-9B-0414
source scripts/prajna/prajna_env.sh
export E5_MODEL="$LRD_MODEL" E5_ENGINE="$ENGINE"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}" TOKENIZERS_PARALLELISM=false
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_LOGGING_LEVEL=WARNING
export E5_EVAL_BATCH=4 E5_EVAL_MAX_BATCH_TOKENS=8192 E5_KEEP_TRACE=1
export PC_CHUNK_SIZE=25 PC_RUN_LABEL="${LABEL}-seed${SEED}" PC_SEED="$SEED"
export PC_SPLIT=all PC_PIVOTS=en,zh PC_NATIVE_CUE=1 PC_REQUIRE_NATIVE=1
export PC_LANGS=bn,de,en,es,fr,ja,ru,sw,te,th,zh
# Explicitly use the existing reasoning protocol, not the model card's 30k suggestion.
export PC_MAX_NEW=16384
REVISION_FILE="results/GLM/${LRD_TAG}/environment/model_revision.txt"
[[ -s "$REVISION_FILE" ]] || { echo "Missing pinned revision: $REVISION_FILE"; exit 3; }
export LRD_MODEL_REVISION="$(< "$REVISION_FILE")"
[[ "$LRD_MODEL_REVISION" =~ ^[0-9a-f]{40}$ ]] || exit 3
export PYTHONUNBUFFERED=1
mkdir -p slurm_logs
printf 'phase=%s model=%s python=%s seed=%s engine=%s label=%s\n' "$PHASE" "$LRD_MODEL" "$PY" "$SEED" "$ENGINE" "$LABEL"
timeout 900 "$PY" -c 'import torch, transformers; from packaging.version import Version; print(torch.__version__, transformers.__version__); assert Version(transformers.__version__) >= Version("4.51.3")'
git rev-parse HEAD
printf 'revision=%s node=%s job=%s\n' "$LRD_MODEL_REVISION" "${HOSTNAME:-unknown}" "$SLURM_JOB_ID"
if [[ "$PHASE" =~ ^(smoke|extract|mgsmacts|prompt|prompt-replicate|boundary)$ ]]; then
  nvidia-smi --query-gpu=name,memory.total --format=csv
  nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu --format=csv -l 30 \
    > "slurm_logs/glm-${PHASE}-${SLURM_JOB_ID}-gpu.csv" &
  GPU_MONITOR=$!
  trap 'kill "$GPU_MONITOR" 2>/dev/null || true' EXIT
fi
CACHE="data/activations/acts_${LRD_TAG}_n${LRD_N_SAMPLES}_stratified-s0.pt"
MGSM="data/activations/mgsm_acts_${LRD_TAG}_nshot0.pt"
case "$PHASE" in
 smoke)
   export PC_N=2 PC_CONDITIONS=clean,en_cot,zh_cot,en_cot_target,zh_cot_target
   export PC_RUN_LABEL="${LABEL}-smoke-seed${SEED}"
   "$PY" scripts/glm_boundary_check.py --n 2 --out "results/GLM/${LRD_TAG}/${LABEL}-smoke-boundary"
   "$PY" scripts/e8_prompt_control.py
   "$PY" - <<'PYCODE'
import os
from pathlib import Path
import pandas as pd
p = Path('results/E8') / f"promptctl_items_{os.environ['LRD_TAG']}_{os.environ['PC_RUN_LABEL']}.csv"
df = pd.read_csv(p, keep_default_na=False)
assert (df.n_new_tokens > 0).all(), 'Empty generations: inspect context limits/template'
assert df.output.astype(str).str.len().gt(0).all(), 'Missing saved outputs'
assert df.output.astype(str).str.contains('</think>', regex=False).any(), 'No completed thinking traces'
assert not df.truncated.all(), 'Every generation truncated; inspect token cap/parser'
assert set(df.engine) == {os.environ['E5_ENGINE']}, 'Wrong inference engine'
print('Smoke structure passed. Inspect actual reasoning, answers, languages and truncation before launch.')
PYCODE
   ;;
 extract)
   "$PY" scripts/e5_scaleout.py --extract-only --models "$LRD_MODEL" --n-samples "$LRD_N_SAMPLES" --batch-size 16
   ;;
 mgsmacts) E3M_BATCH=8 "$PY" scripts/e3_mgsm_acts.py ;;
 sweep)
   [[ -s "$CACHE" ]] || { echo "Missing $CACHE"; exit 3; }
   E3R_MODE=math "$PY" scripts/e3_rank_sweep.py
   "$PY" scripts/extract_trough.py --model "$LRD_MODEL" --n "$LRD_N_SAMPLES" \
     --csv "results/E3/$LRD_TAG/E3_rank_sweep_math_${LRD_TAG}_n${LRD_N_SAMPLES}.csv"
   ;;
 sweepmgsm)
   [[ -s "$CACHE" && -s "$MGSM" ]] || exit 3
   E3R_MODE=mgsm "$PY" scripts/e3_rank_sweep.py
   ;;
 probe)
   [[ -s "$CACHE" && -s "$MGSM" && -s "results/shared/trough_${LRD_TAG}.json" ]] || exit 3
   E10_SLICES=layer,rank,dose E10_FOLDS=5 E10_PERMS=5 "$PY" scripts/e10_probe_erasure.py
   ;;
 prompt) "$PY" scripts/e8_prompt_control.py ;;
 prompt-replicate)
   [[ "$SEED" != 0 ]] || { echo 'Replicate requires a nonzero seed'; exit 2; }
   PC_CONDITIONS=clean,en_cot,zh_cot,en_cot_target,zh_cot_target "$PY" scripts/e8_prompt_control.py
   ;;
 boundary) "$PY" scripts/glm_boundary_check.py --n 64 --out "results/GLM/${LRD_TAG}/${LABEL}-boundary" ;;
 *) echo 'Expected smoke|extract|mgsmacts|sweep|sweepmgsm|probe|prompt|prompt-replicate|boundary'; exit 2 ;;
esac
# Bank from login node after completion: compute nodes have no network.
echo "Completed $PHASE; sync raw artifacts to HF from the login node."
