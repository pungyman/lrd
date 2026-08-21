#!/bin/bash
# GPU gate for the INTEGRATED E5_ENGINE routing: one real dev eval through evaluate.run_eval AND
# tuning.coordinate_search on HF (E5_ENGINE=hf) vs vLLM (E5_ENGINE=vllm) — same schema, accuracy
# within a few points, a real wall-clock speedup, and the vLLM engine singleton built once/reused.
# Three steps, each engine in its OWN venv (vLLM 0.7.3 pins transformers 4.49; the HF venv is newer),
# the spec frozen to disk by step 1 and loaded by step 2 so both ablate with byte-identical M_s/λ.
#   sbatch scripts/prajna/validate_engine_parity.sbatch [model]
#SBATCH --job-name=engine-parity
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=140G
#SBATCH --gres=gpu:1
#SBATCH --partition=l40
#SBATCH --qos=l40
#SBATCH --time=03:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err
#SBATCH --export=NONE
set -euo pipefail

MODEL="${1:-Qwen/Qwen2.5-3B-Instruct}"
REPO="${SLURM_SUBMIT_DIR:?submit from the LRD-vllm worktree root}"
export LRD_REPO="$REPO"
export LRD_MODEL="$MODEL"
# shellcheck disable=SC1091
source "$REPO/scripts/prajna/prajna_env.sh"
cd "$REPO"

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export E5_TASKS=mgsm
export VLLM_LOGGING_LEVEL=WARNING
export TOKENIZERS_PARALLELISM=false
export VLLM_WORKER_MULTIPROC_METHOD=spawn

HFPY="$REPO/.venv/bin/python"
VPY="/home/vis-comp/vaibhav.rathore/miniconda3/envs/vllm-lrd/bin/python"

TAG="${MODEL##*/}"
SPEC="results/engine_parity_spec_${TAG}.pt"
HF_CSV="results/engine_parity_hf_${TAG}.csv"
VL_CSV="results/engine_parity_vllm_${TAG}.csv"
HF_JSON="results/engine_parity_hf_${TAG}.json"
VL_JSON="results/engine_parity_vllm_${TAG}.json"

echo "== engine parity | model=$MODEL | node=$(hostname) =="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
"$VPY" -c "import vllm, torch; print('vllm', vllm.__version__, '| torch', torch.__version__)"

rc=0
echo "== step 1/3: HF arms + frozen spec (main venv, E5_ENGINE=hf) =="
E5_ENGINE=hf "$HFPY" scripts/validate_engine_parity.py --emit hf --model "$MODEL" \
    --n 125 --langs en,bn --max-new-tokens 512 \
    --spec-out "$SPEC" --out-csv "$HF_CSV" --out-json "$HF_JSON" || rc=$?

if [[ "$rc" == "0" ]]; then
  echo "== step 2/3: vLLM arms via integrated run_eval (isolated venv, E5_ENGINE=vllm) =="
  E5_ENGINE=vllm "$VPY" scripts/validate_engine_parity.py --emit vllm --model "$MODEL" \
      --n 125 --langs en,bn --max-new-tokens 512 \
      --spec-in "$SPEC" --out-csv "$VL_CSV" --out-json "$VL_JSON" || rc=$?
fi

if [[ "$rc" == "0" ]]; then
  echo "== step 3/3: schema + accuracy + speedup report =="
  "$HFPY" scripts/validate_engine_parity.py \
      --compare "$HF_CSV" "$VL_CSV" "$HF_JSON" "$VL_JSON" --model "$MODEL" || rc=$?
fi

echo "engine parity finished rc=$rc"
exit "$rc"
