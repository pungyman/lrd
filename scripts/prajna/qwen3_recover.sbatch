#!/bin/bash
#SBATCH --job-name=lrd-qwen3-recover
#SBATCH --partition=a40
#SBATCH --qos=a40
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --export=NONE
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
PY="${1:?absolute Python interpreter}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
for mode in think nothink; do
  "$PY" scripts/recover_prompt_joint.py \
    --items "results/E8/promptctl_items_Qwen3-8B_${mode}.csv" \
    --reference "results/E8/promptctl_agg_Qwen3-8B_${mode}.csv" \
    --out "results/E8/recovered/Qwen3-8B_${mode}_joint.csv"
done
