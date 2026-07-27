#!/usr/bin/env bash
# Submit the E7 Qwen2.5-3B chain on Prajna as three dependent single-A100 jobs:
#   core (extract + P0/P1 + nb06/07)  ->  nb08 (+nb09)  ->  p4 (operator matrix)
#
# Phase-granular jobs are the checkpointing: the chain is NOT resumable inside a phase, so if a
# walltime kill / node failure eats one phase you resubmit THAT phase, not the whole run:
#   sbatch --job-name=e7-nb08-3b --time=60:00:00 scripts/prajna/e7_prajna.sbatch nb08
#
# nb08 and p4 are scientifically independent (p4 rebuilds its spans from the cache; it reads
# nothing nb08 writes) AND consume core's trough instead of re-measuring it (e7_prajna.sbatch passes
# --no-smoke --no-measure-trough), so they share no writable P1 artifact — PARALLEL=1 runs them side
# by side after core with no race. They are chained sequentially by default to occupy ONE GPU at a
# time; flip PARALLEL=1 only if your QOS actually grants two concurrent GPUs.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$HERE/prajna_env.sh"
cd "$LRD_REPO"
PARALLEL="${PARALLEL:-0}"

mkdir -p slurm_logs
[[ -x .venv/bin/python ]] || { echo "ERROR: run scripts/prajna/setup_prajna.sh first." >&2; exit 1; }
# Fail here (login node, seconds) rather than inside the first GPU job.
.venv/bin/python scripts/prajna/prefetch_prajna.py --check --model "$LRD_MODEL"

core=$(sbatch --parsable --job-name=e7-core-3b --time=24:00:00 scripts/prajna/e7_prajna.sbatch core)
echo "submitted core  : $core   (extract + smoke + trough + nb06/07, ~6-10 h)"

nb08=$(sbatch --parsable --job-name=e7-nb08-3b --time=60:00:00 \
       --dependency=afterok:"$core" scripts/prajna/e7_prajna.sbatch nb08)
echo "submitted nb08  : $nb08   (afterok:$core — DiffPCA head-to-head + rank sweep + figures)"

p4_dep="afterok:$nb08"
[[ "$PARALLEL" == "1" ]] && p4_dep="afterok:$core"
p4=$(sbatch --parsable --job-name=e7-p4-3b --time=60:00:00 \
     --dependency="$p4_dep" scripts/prajna/e7_prajna.sbatch p4)
echo "submitted p4    : $p4   ($p4_dep — the operator x span matrix, the E7 payload)"

echo
echo "watch:   squeue --me"
echo "logs:    tail -f slurm_logs/e7-core-3b-$core.out"
echo "live:    tail -f results/E5/${LRD_TAG}/E5_phase*_progress_${LRD_TAG}.log results/E6/${LRD_TAG}/E6_phase2_progress_${LRD_TAG}.log"
echo "sync:    .venv/bin/python scripts/prajna/hf_sync_results.py   # from the login node, any time"
