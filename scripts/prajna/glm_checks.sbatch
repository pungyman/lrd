#!/bin/bash
#SBATCH --job-name=lrd-glm-checks
#SBATCH --partition=a40
#SBATCH --qos=a40
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --export=NONE
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
PY="${1:?absolute Python interpreter}"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
if [[ "${2:-}" != tests-only ]]; then
  "$PY" scripts/qwen3_recovery_report.py
fi
"$PY" -m pytest tests/test_glm_campaign.py tests/test_models.py tests/test_extract.py tests/test_overleaf_sync.py
