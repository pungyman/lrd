#!/usr/bin/env bash
# Submit the E8 ("language substitution" workshop paper) chain on Prajna.
#
# The dependency structure is not a straight line, because C3 needs no activation cache at all
# (no subspace, no hooks — just three prompt variants), while d1/b2/d2 all need one:
#
#     c3  ──────────────────────────────────────────►  paper §6      (no cache; submitted first)
#     extract ──┬── d1 ──►  paper §8 (lambda grid)
#               ├── d2 ──►  paper §8 (layer permutation A/B)
#               └── b2 ──►  confirms paper §5
#
# Per-model, because each model needs its own cache. Default is the three models where the
# fidelity/accuracy trade is forced (Qwen2.5-7B, Qwen2.5-3B, gemma-2-2b — see §1.2b of
# docs/workshop/proposal_and_plan.md); override with E8_MODELS.
#
# Qwen2.5-3B doubles as the re-extraction sanity check: its n=7500 cache was also built on the
# H100 box, so comparing the rebuilt basis against the banked one verifies that re-deriving here
# (rather than transferring from S3, which Prajna cannot reach) is faithful.
#
# Phase granularity IS the checkpointing. To resubmit one phase after a walltime kill:
#   sbatch --job-name=e8-d1-7b --time=10:00:00 \
#     scripts/prajna/e8_prajna.sbatch d1 Qwen/Qwen2.5-7B-Instruct
# (the model is POSITIONAL — the job runs --export=NONE, so LRD_MODEL=... sbatch is dropped)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$HERE/prajna_env.sh"
cd "$LRD_REPO"

MODELS="${E8_MODELS:-Qwen/Qwen2.5-7B-Instruct,Qwen/Qwen2.5-3B-Instruct,google/gemma-2-2b-it}"
PHASES="${E8_PHASES:-c3,extract,d1}"     # b2,d2 once their entry points land
DRYRUN="${DRYRUN:-0}"
# Decode engine for the generative c3 phase. Forwarded POSITIONALLY to the job, because the job runs
# --export=NONE and would drop an exported E5_ENGINE (same trap as LRD_MODEL). Empty = the job's own
# default (vLLM for c3).
E8_ENGINE="${E8_ENGINE:-}"
case "$E8_ENGINE" in
  ""|hf|vllm) ;;
  *) echo "ERROR: E8_ENGINE='$E8_ENGINE' unknown (want hf|vllm)" >&2; exit 2 ;;
esac

mkdir -p slurm_logs
[[ -x .venv/bin/python ]] || { echo "ERROR: run scripts/prajna/setup_prajna.sh first." >&2; exit 1; }

# Walltimes: generous, since a kill costs a resubmit. c3 is 7 conds over 250 items at a 1024-token
# cap = 16,750 generations (the old 3-cond / 125-item / 512-cap version took 17:54, so budget
# 1.5-2.5 h); c3 does NOT shard or resume, so a walltime kill costs the whole phase. d1 is 6 langs
# x 2 arms x 15 cells x 100 items but shards and resumes.
walltime() {
  case "$1" in
    extract) echo "04:00:00" ;;
    c3)      echo "08:00:00" ;;
    d1)      echo "12:00:00" ;;
    b2)      echo "12:00:00" ;;
    d2)      echo "06:00:00" ;;
    *)       echo "08:00:00" ;;
  esac
}

submit() {   # submit <jobname> <phase> [dependency]
  local name="$1" phase="$2" dep="${3:-}" args=() job=()
  args+=(--parsable --job-name="$name" --time="$(walltime "$phase")")
  [[ -n "$dep" ]] && args+=(--dependency="$dep")
  # model (and, for c3, the engine) passed POSITIONALLY, not via env: the job is --export=NONE
  # (see e8_prajna.sbatch), so exported knobs are silently dropped.
  job=("$phase" "$LRD_MODEL")
  [[ "$phase" == "c3" && -n "$E8_ENGINE" ]] && job+=("$E8_ENGINE")
  if [[ "$DRYRUN" == "1" ]]; then
    echo "DRYRUN sbatch ${args[*]} scripts/prajna/e8_prajna.sbatch ${job[*]}" >&2
    echo "000000"; return
  fi
  sbatch "${args[@]}" scripts/prajna/e8_prajna.sbatch "${job[@]}"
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

  # C3 needs no cache -> no dependency, goes to the queue immediately.
  if has c3; then
    id=$(submit "e8-c3-$short" c3)
    echo "  c3      : $id   (no cache needed — prompt control, paper §6; engine=${E8_ENGINE:-vllm})"
  fi

  ex=""
  if has extract; then
    ex=$(submit "e8-extract-$short" extract)
    echo "  extract : $ex   (n=${LRD_N_SAMPLES} activation cache; Prajna has no S3, so re-derived)"
  fi
  dep=""
  [[ -n "$ex" ]] && dep="afterok:$ex"

  for ph in d1 d2 b2; do
    if has "$ph"; then
      id=$(submit "e8-$ph-$short" "$ph" "$dep")
      echo "  $ph      : $id   ${dep:+($dep)}"
    fi
  done
  echo
done

cat <<EOF
watch:   squeue --me
logs:    tail -f slurm_logs/e8-*-\$JOBID.out
sync:    .venv/bin/python scripts/prajna/hf_sync_results.py    # from the login node, any time

Before submitting b2, run the CPU-only selection step and make sure its output is present:
  .venv/bin/python scripts/e8_lambda_reselect.py     # writes results/E8/lambda_reselect_<tag>.csv
EOF
