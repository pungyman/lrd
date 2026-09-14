#!/bin/bash
#SBATCH --job-name=lrd-glm-finalize
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --partition=a40
#SBATCH --qos=a40
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err
#SBATCH --export=NONE
# Reassemble a language-split prompt run and recompute its statistics. CPU only, no GPU,
# no model, no engine: generation already happened and the per-item CSVs are the record.
#
# Arguments: ABSOLUTE_PYTHON_PATH BASE_LABEL SEED [expected_total]
#   e.g. ... /abs/python glm-v1v 0 22750
set -euo pipefail
PY="${1:?absolute Python path required}"
BASE="${2:?base label required}"
SEED="${3:-0}"
TOTAL="${4:-22750}"
[[ "$PY" = /* && -x "$PY" ]] || { echo 'Python must be an executable absolute path'; exit 2; }
export LRD_REPO="${SLURM_SUBMIT_DIR:?submit from repository root}"
cd "$LRD_REPO"
export LRD_MODEL=zai-org/GLM-Z1-9B-0414
source scripts/prajna/prajna_env.sh
export E5_MODEL="$LRD_MODEL" E5_ENGINE=vllm
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1
MERGED="results/E8/promptctl_items_${LRD_TAG}_${BASE}-seed${SEED}.csv"

SPLIT_FILES=()
for g in g1 g2 g3 g4 g5 g6; do
  SPLIT_FILES+=("results/E8/promptctl_items_${LRD_TAG}_${BASE}-${g}-seed${SEED}.csv")
done

"$PY" scripts/glm_merge_shards.py --items "${SPLIT_FILES[@]}" \
  --out "$MERGED" --expected-n 250 --expected-total "$TOTAL"

# Recompute agg/paired/joint through the generation script's own statistics tail, so the
# split path and the single-job path cannot drift apart.
PC_FROM_ITEMS="$MERGED" PC_RUN_LABEL="${BASE}-seed${SEED}" PC_SEED="$SEED" \
  PC_LANGS=bn,de,en,es,fr,ja,ru,sw,te,th,zh PC_PIVOTS=en,zh PC_NATIVE_CUE=1 \
  PC_REQUIRE_NATIVE=1 PC_SPLIT=all PC_MAX_NEW=16384 \
  "$PY" scripts/e8_prompt_control.py
echo "Finalized ${BASE}-seed${SEED}; sync raw artifacts to HF from the login node."
