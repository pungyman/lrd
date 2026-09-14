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
# Arguments: phase ABSOLUTE_PYTHON_PATH [seed=0] [engine=hf] [label=glm-v1] [langs=all] [chunk=25]
#            [slices=layer,rank,dose] [out_suffix=]
# `slices`/`out_suffix` split the E10 probe across concurrent jobs BY SLICE. That axis is
# safe: the layer slice touches every layer, so it measures the floor at {first, trough,
# last} exactly as an undivided run would, and the rank/dose ladders live wholly at the
# trough where the floor is measured directly and nothing is inherited. Splitting by LAYER
# would move the floor-measurement layers and change the mean every other layer inherits.
# `langs` is a comma-separated SUBSET used to fan one prompt phase across several GPUs.
# Per-shard seeds are shard_seed(seed, cond, lang, start) -- independent of which other
# languages share the job -- so a language-split run is seed-identical to a single run.
# Each concurrent split needs its OWN label: exclusive_run holds a non-blocking flock on
# the shard directory, and the resume manifest fingerprints that split's prompt set.
set -euo pipefail
PHASE="${1:?phase required}"
PY="${2:?absolute Python path required}"
SEED="${3:-0}"
ENGINE="${4:-hf}"
LABEL="${5:-glm-v1}"
LANGS_ARG="${6:-}"
CHUNK_ARG="${7:-25}"
SLICES_ARG="${8:-layer,rank,dose}"
SUFFIX_ARG="${9:-}"
LAYERS_ARG="${10:-all}"
FLOOR_ARG="${11:-}"
[[ "$PY" = /* && -x "$PY" ]] || { echo 'Python must be an executable absolute path'; exit 2; }
[[ "$SEED" =~ ^[0-9]+$ && "$LABEL" =~ ^[a-zA-Z0-9_-]+$ ]] || exit 2
[[ "$ENGINE" == hf || "$ENGINE" == vllm ]] || exit 2
[[ -z "$LANGS_ARG" || "$LANGS_ARG" =~ ^[a-z]{2}(,[a-z]{2})*$ ]] || { echo 'langs must be comma-separated two-letter codes'; exit 2; }
[[ "$CHUNK_ARG" =~ ^[0-9]+$ ]] || { echo 'chunk must be a nonnegative integer'; exit 2; }
[[ "$SLICES_ARG" =~ ^(layer|rank|dose)(,(layer|rank|dose))*$ ]] || { echo 'slices must be from layer,rank,dose'; exit 2; }
[[ -z "$SUFFIX_ARG" || "$SUFFIX_ARG" =~ ^[A-Za-z0-9_-]+$ ]] || { echo 'out_suffix must be alphanumeric'; exit 2; }
[[ "$LAYERS_ARG" == all || "$LAYERS_ARG" =~ ^[0-9]+(,[0-9]+)*$ ]] || { echo 'layers must be "all" or comma-separated integers'; exit 2; }
[[ -z "$FLOOR_ARG" || "$FLOOR_ARG" == all || "$FLOOR_ARG" =~ ^[0-9]+(,[0-9]+)*$ ]] || { echo 'floor_layers must be empty, "all" or comma-separated integers'; exit 2; }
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
# PC_CHUNK_SIZE is BOTH the checkpoint granularity and the only concurrency throttle on the
# vLLM path: run_eval_vllm takes no batch_size, so a chunk is exactly what the engine gets
# to batch continuously, and the chunk does not finish until its LONGEST sequence does.
# At 25, a single generation running to the 16k cap leaves the GPU decoding one or two
# sequences at ~28 tok/s for most of the chunk instead of ~1500 tok/s aggregate. It is
# fingerprinted into the resume manifest, so it must be chosen before the first shard.
export PC_CHUNK_SIZE="$CHUNK_ARG" PC_RUN_LABEL="${LABEL}-seed${SEED}" PC_SEED="$SEED"
export PC_SPLIT=all PC_PIVOTS=en,zh PC_NATIVE_CUE=1 PC_REQUIRE_NATIVE=1
export PC_LANGS=bn,de,en,es,fr,ja,ru,sw,te,th,zh
[[ -n "$LANGS_ARG" ]] && export PC_LANGS="$LANGS_ARG"
# Explicitly use the existing reasoning protocol, not the model card's 30k suggestion.
export PC_MAX_NEW=16384
REVISION_FILE="results/GLM/${LRD_TAG}/environment/model_revision.txt"
[[ -s "$REVISION_FILE" ]] || { echo "Missing pinned revision: $REVISION_FILE"; exit 3; }
export LRD_MODEL_REVISION="$(< "$REVISION_FILE")"
[[ "$LRD_MODEL_REVISION" =~ ^[0-9a-f]{40}$ ]] || exit 3
export PYTHONUNBUFFERED=1
mkdir -p slurm_logs
printf 'phase=%s model=%s python=%s seed=%s engine=%s label=%s langs=%s\n' "$PHASE" "$LRD_MODEL" "$PY" "$SEED" "$ENGINE" "$LABEL" "$PC_LANGS"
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
   # E10_LAYERS shards the layer slice; E10_FLOOR_LAYERS pins which shard MEASURES each
   # permutation floor, so that {first, trough, last} are each measured exactly once across
   # the shards. A shard given a floor layer outside its own range measures none, keeps the
   # 1/L placeholder, and is reconciled by scripts/glm_merge_probe.py, which rewrites every
   # inherited acc_floor to the mean of the union and recomputes acc_over_floor -- exactly
   # what an undivided run does at its own end. `acc` is per-layer and unaffected.
   # NB a ${VAR:+NAME=value} expansion is NOT an assignment prefix -- bash parses assignment
   # prefixes before expanding, so that form runs "E10_FLOOR_LAYERS=0" as a command (exit 127,
   # seen on job 309729). Export it conditionally instead.
   if [[ -n "$FLOOR_ARG" ]]; then export E10_FLOOR_LAYERS="$FLOOR_ARG"; fi
   E10_SLICES="$SLICES_ARG" E10_OUT_SUFFIX="$SUFFIX_ARG" E10_LAYERS="$LAYERS_ARG" \
     E10_FOLDS=5 E10_PERMS=5 "$PY" scripts/e10_probe_erasure.py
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
