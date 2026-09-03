#!/usr/bin/env bash
# Submit the E9 ("fidelity-accuracy trade-off grid") chain on Prajna.
#
# A straight line, unlike E8's: every phase needs the previous one's output.
#
#     extract ──► calib ──► smoke ──► grid ──►  paper Figure 3 (the dot cloud)
#     (33 GB     (per-lang   (HF vs    (37 arms x 11 langs x 250 items,
#      cache)     lambda)     vLLM)     shard-resumable)
#
# One model: Qwen2.5-7B (design_rationale.md "Why Qwen2.5-7B is the grid model"). Override with
# E9_MODELS, but note the arm set and rank cap derive from the cache's language count, not the model.
#
# The grid is the only resumable-mid-phase step (one shard per (lang, arm), existing shards skipped).
# To resume it after a walltime kill, just resubmit:
#   sbatch --job-name=e9-grid-7b --time=12:00:00 \
#     scripts/prajna/e9_prajna.sbatch grid Qwen/Qwen2.5-7B-Instruct
# (the model is POSITIONAL — the job runs --export=NONE, so LRD_MODEL=... sbatch is dropped)
#
# Stage the grid to keep every intermediate state a complete figure. The stage is a POSITIONAL
# KEY=VALUE after the model -- `E9_STAGES=... sbatch ...` is dropped by --export=NONE (found the
# hard way 2026-09-03; the job would have run all four stages):
#   sbatch ... grid <model> E9_STAGES=clean,centre   # 6 centre points, all languages
#   sbatch ... grid <model> E9_STAGES=lambda         # then the dose axis
#   sbatch ... grid <model> E9_STAGES=rank           # then the rank axis
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$HERE/prajna_env.sh"
cd "$LRD_REPO"

MODELS="${E9_MODELS:-Qwen/Qwen2.5-7B-Instruct}"
PHASES="${E9_PHASES:-extract,calib,smoke,grid}"
DRYRUN="${DRYRUN:-0}"

mkdir -p slurm_logs
[[ -x .venv/bin/python ]] || { echo "ERROR: run scripts/prajna/setup_prajna.sh first." >&2; exit 1; }

# Walltimes: generous, since a kill costs a resubmit. extract is ~2x the 3B's. calib is CPU-bound
# (d x d covariance + eigendecomposition per layer, 18 layers) -- measured at ~11 s/layer on an
# n=512 cache, so a few hours is ample headroom at n=7500. grid is ~104.5k generations on vLLM.
walltime() {
  case "$1" in
    extract) echo "06:00:00" ;;
    calib)   echo "06:00:00" ;;
    smoke)   echo "03:00:00" ;;
    grid)    echo "12:00:00" ;;
    *)       echo "08:00:00" ;;
  esac
}

submit() {   # submit <jobname> <phase> [dependency]
  local name="$1" phase="$2" dep="${3:-}" args=()
  args+=(--parsable --job-name="$name" --time="$(walltime "$phase")")
  [[ -n "$dep" ]] && args+=(--dependency="$dep")
  if [[ "$DRYRUN" == "1" ]]; then
    echo "DRYRUN sbatch ${args[*]} scripts/prajna/e9_prajna.sbatch $phase $LRD_MODEL" >&2
    echo "000000"; return
  fi
  sbatch "${args[@]}" scripts/prajna/e9_prajna.sbatch "$phase" "$LRD_MODEL"
}

has() { [[ ",$PHASES," == *",$1,"* ]]; }

echo "models: $MODELS"
echo "phases: $PHASES"
echo

IFS=',' read -r -a model_list <<< "$MODELS"
for model in "${model_list[@]}"; do
  export LRD_MODEL="$model"
  export LRD_TAG="${model##*/}"
  short="$(echo "$LRD_TAG" | tr 'A-Z' 'a-z' | sed 's/-instruct//; s/-it$//; s/qwen2\.5-//; s/gemma-2-//')"
  echo "=== $LRD_TAG ==="

  # Fail on the login node in seconds rather than inside the first GPU job.
  if [[ "$DRYRUN" != "1" ]]; then
    .venv/bin/python scripts/prajna/prefetch_prajna.py --check --model "$LRD_MODEL"
  fi

  dep=""
  for ph in extract calib smoke grid; do
    has "$ph" || continue
    id=$(submit "e9-$ph-$short" "$ph" "$dep")
    printf '  %-8s: %s   %s\n' "$ph" "$id" "${dep:+($dep)}"
    dep="afterok:$id"
  done
  echo
done

cat <<EOF
watch:    squeue --me
logs:     tail -f slurm_logs/e9-*-\$JOBID.out
progress: tail -f results/E9/\$LRD_TAG/E9_calib_progress_\$LRD_TAG.log     # the calibration
          cat results/E9/\$LRD_TAG/E9_grid_bar_\$LRD_TAG.txt              # the grid's live bar
sync:     .venv/bin/python scripts/prajna/hf_sync_results.py    # from the login node, any time

The smoke phase is a GATE: it runs one language on both engines and refuses the grid if HF and vLLM
disagree, or if an intervened arm turns out to be a silent no-op. Read its VERDICT line before
letting the grid job start (it is chained --dependency=afterok, so a FAIL blocks the grid).
EOF
