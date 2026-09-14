#!/bin/bash
#SBATCH --job-name=lrd-glm-review
#SBATCH --partition=a40
#SBATCH --qos=a40
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --export=NONE
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
PY="${1:?absolute Python interpreter}"
LABEL="${2:-glm-v1}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
"$PY" scripts/glm_smoke_report.py \
  --items "results/E8/promptctl_items_GLM-Z1-9B-0414_${LABEL}-smoke-seed0.csv" \
  --out "results/GLM/GLM-Z1-9B-0414/${LABEL}-smoke-review" \
  --boundary "results/GLM/GLM-Z1-9B-0414/${LABEL}-smoke-boundary"
