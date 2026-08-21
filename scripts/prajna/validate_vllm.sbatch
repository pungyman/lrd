#!/bin/bash
# GPU gate for the vLLM backend: HF vs vLLM per-item agreement, clean AND intervened.
# Three steps, each engine in its OWN venv (vLLM 0.7.3 pins an older transformers than the main
# venv; importing the HF path under it would fail on unrelated API drift and look like a
# validation failure). The spec is frozen to disk by step 1 and loaded by step 2, so both engines
# ablate with byte-identical M_s and λ.
#   sbatch scripts/prajna/validate_vllm.sbatch [model]
#SBATCH --job-name=vllm-validate
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=140G
#SBATCH --gres=gpu:1
#SBATCH --partition=a40
#SBATCH --qos=a40
#SBATCH --time=03:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err
#SBATCH --export=NONE
set -euo pipefail

MODEL="${1:-Qwen/Qwen2.5-1.5B-Instruct}"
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

TAG="${MODEL##*/}"
SPEC="results/vllm_val_spec_${TAG}.pt"
HF_CSV="results/vllm_val_hf_${TAG}.csv"
VL_CSV="results/vllm_val_vllm_${TAG}.csv"

echo "== vLLM validation | model=$MODEL | node=$(hostname) =="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
"/home/vis-comp/vaibhav.rathore/miniconda3/envs/vllm-lrd/bin/python" -c "import vllm, torch; print('vllm', vllm.__version__, '| torch', torch.__version__)"

rc=0
echo "== step 1/3: HF reference arms (main venv) =="
"$REPO/.venv/bin/python" scripts/validate_vllm_vs_hf.py --emit hf --model "$MODEL" \
    --n 32 --langs en,sw --max-new-tokens 256 --spec-out "$SPEC" --out "$HF_CSV" || rc=$?

if [[ "$rc" == "0" ]]; then
  echo "== step 2/3: vLLM arms (isolated venv, frozen spec) =="
  "/home/vis-comp/vaibhav.rathore/miniconda3/envs/vllm-lrd/bin/python" scripts/validate_vllm_vs_hf.py --emit vllm --model "$MODEL" \
      --n 32 --langs en,sw --max-new-tokens 256 --spec-in "$SPEC" --out "$VL_CSV" || rc=$?
fi

if [[ "$rc" == "0" ]]; then
  echo "== step 3/3: agreement report =="
  "$REPO/.venv/bin/python" scripts/validate_vllm_vs_hf.py --compare "$HF_CSV" "$VL_CSV" || rc=$?
fi

echo "vllm validation finished rc=$rc"
exit "$rc"
