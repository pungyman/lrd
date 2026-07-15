#!/usr/bin/env bash
# E7 data-parallel driver — run the ladder across N GPUs (one model per GPU) on a g5/g6 12xlarge
# (4× 24 GB, 192 GB RAM). The pipeline is single-device, so this is a pure orchestration layer:
# each model runs in its own `e5_scaleout.py` process pinned to one GPU via CUDA_VISIBLE_DEVICES.
#
# The BINDING constraint is system RAM, not VRAM: the fp32 activation caches are held CPU-resident for
# the whole P3/E6 run (~14-43 GB each for the non-thinking models). So this is a RAM-BUDGETED GPU pool:
# a model is dispatched to a free GPU only while Σ(resident caches + overhead) stays under the budget —
# 4-wide on the small models, self-capping to ≤3 once the 43 GB Llama/Mistral lanes are in flight.
#
# Prereq: scripts/e5_scaleout.py must isolate notebook execution per model (results/executed_nb/<tag>/)
# — see run_notebook. Without that, concurrent lanes race the shared notebooks/*.ipynb.
#
# Usage:
#   scripts/run_e7_multigpu.sh --tier non-thinking          # the 7 non-thinking models across all GPUs
#   scripts/run_e7_multigpu.sh Qwen/Qwen2.5-7B-Instruct google/gemma-2-2b-it   # specific models
#   NGPU=2 scripts/run_e7_multigpu.sh --tier non-thinking --subset             # 2-lane smoke
#   scripts/run_e7_multigpu.sh --no-pull --tier non-thinking                   # caches already local
# Env overrides: NGPU (default = detected GPUs), HEADROOM_GB (default 20), EVAL_BATCH (default 16),
#   EVAL_MAX_TOKENS (default 4096), SKIP_WARMUP (1 to skip the serial dataset warmup), S3_ACTS_URI.
# NOTE: the reasoning tier does NOT fit 24 GB (R1-14B bf16 ~30 GB) — this driver targets non-thinking.
set -euo pipefail
set -m                                                   # each & lane in its own process group (clean kill)

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$REPO"
PY="$REPO/.venv/bin/python"
ACTS_DIR="$REPO/data/activations"
LOGDIR="$REPO/results/scaleout_logs"
S3_ACTS_URI="${S3_ACTS_URI:-s3://echome-tts-project/LRD/h100-2026-07-11/activations}"
N_SAMPLES=7500
HEADROOM_GB="${HEADROOM_GB:-20}"
OVERHEAD_GB=10                                            # per-process interpreter + torch/CUDA host ctx
EVAL_BATCH="${EVAL_BATCH:-16}"                            # 24 GB / 7-8B bf16 (token cap is the real guard)
EVAL_MAX_TOKENS="${EVAL_MAX_TOKENS:-4096}"

# ---- args: --no-pull / --tier X / bare model ids / passthrough flags ------------------------------
PULL=1; TIER=""; MODELS=(); PASS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --no-pull) PULL=0; shift ;;
    --tier)    TIER="$2"; shift 2 ;;
    -*)        PASS+=("$1"); shift ;;                     # extra e5_scaleout flag (use =form for values)
    *)         MODELS+=("$1"); shift ;;                   # bare HF ids
  esac
done

[[ -x "$PY" ]] || { echo "ERROR: $PY not found — create the venv first." >&2; exit 1; }
mkdir -p "$ACTS_DIR" "$LOGDIR"

# ---- resolve the full HF ids + short tags this run needs (reuse the models.py tier map) -----------
if   [[ ${#MODELS[@]} -gt 0 ]]; then TAG_SRC=("${MODELS[@]}")
elif [[ -n "$TIER" ]];         then TAG_SRC=(--tier "$TIER")
else                                TAG_SRC=(--tier non-thinking); fi   # default: the non-thinking tier
MODELS=()
while IFS= read -r _id; do MODELS+=("$_id"); done < <("$PY" - "${TAG_SRC[@]}" <<'PY'
import sys
sys.path.insert(0, "src")
from models import TIERS, LADDER_13
a = sys.argv[1:]
ids = list(TIERS.get(a[1], LADDER_13)) if (a and a[0] == "--tier") else (a or list(TIERS["non-thinking"]))
for m in ids:
    print(m)
PY
)
[[ ${#MODELS[@]} -gt 0 ]] || { echo "ERROR: could not resolve target models." >&2; exit 1; }
TAGS=(); for m in "${MODELS[@]}"; do TAGS+=("${m##*/}"); done
echo "== models (${#MODELS[@]}): ${TAGS[*]} =="

# ---- per-model fp32 cache footprint (decimal GB, ceil'd) — drives the RAM budget -----------------
cache_gb() { case "$1" in
  Qwen2.5-1.5B-Instruct)    echo 15 ;;   # 14.2
  gemma-2-2b-it)            echo 20 ;;   # 19.8
  Qwen2.5-3B-Instruct)      echo 25 ;;   # 24.3
  Phi-3.5-mini-instruct)    echo 33 ;;   # 32.4
  Qwen2.5-7B-Instruct)      echo 34 ;;   # 33.1
  Llama-3.1-8B-Instruct)    echo 44 ;;   # 43.3
  Mistral-7B-Instruct-v0.3) echo 44 ;;   # 43.3
  *)                        echo 40 ;;   # unknown/reasoning — conservative
esac; }

# ---- 1) pull ONLY the needed caches from S3 (skip with --no-pull) ---------------------------------
if [[ "$PULL" -eq 1 ]]; then
  command -v aws >/dev/null || { echo "ERROR: aws CLI not found; use --no-pull if caches are local." >&2; exit 1; }
  INCLUDES=()
  for tag in "${TAGS[@]}"; do
    INCLUDES+=(--include "acts_${tag}_n${N_SAMPLES}_stratified-s0.pt"
               --include "acts_${tag}_n${N_SAMPLES}_stratified-s0.pt.meta.json")
  done
  echo "== pulling ${#TAGS[@]} cache(s) from ${S3_ACTS_URI} -> ${ACTS_DIR} =="
  aws s3 cp --recursive "$S3_ACTS_URI/" "$ACTS_DIR/" --exclude "*" "${INCLUDES[@]}"
fi

# ---- 2) cache-presence report (a MISSING cache silently triggers GPU re-extraction) --------------
echo "== cache presence (n=${N_SAMPLES}) =="
"$PY" - "$ACTS_DIR" "$N_SAMPLES" "${TAGS[@]}" <<'PY'
import sys, pathlib
acts_dir, n, tags = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3:]
miss = []
for tag in tags:
    pt = acts_dir / f"acts_{tag}_n{n}_stratified-s0.pt"
    ok = pt.exists() and pt.with_suffix(".pt.meta.json").exists()
    print(f"  [{'OK ' if ok else 'MISS'}] {tag}")
    if not ok:
        miss.append(tag)
if miss:
    print(f"WARNING: {len(miss)} cache(s) missing — those models will RE-EXTRACT on GPU "
          f"(needs the model + the parallel-MATH corpus): {', '.join(miss)}")
PY

# ---- 3) serial dataset+tokenizer warmup: populate the SHARED data/benchmarks/ HF cache ONCE so the
#         lanes don't idle on the datasets filelock during first download (SKIP_WARMUP=1 to skip) ---
if [[ "${SKIP_WARMUP:-0}" != 1 ]]; then
  echo "== warming benchmark datasets (serial, once) =="
  "$PY" - <<'PY'
import sys
sys.path.insert(0, "src")
from config import Config
from benchmarks import TASKS, benchmark_languages, load_benchmark
cfg = Config(n_samples=7500)
for task in TASKS:
    for lang in benchmark_languages(task):
        try:
            load_benchmark(task, lang, "test", cfg=cfg, n_shot=(8 if task == "mgsm" else 0))
            print("  warm", task, lang, flush=True)
        except Exception as e:
            print("  warm-skip", task, lang, repr(e)[:120], flush=True)
print("warmup done", flush=True)
PY
fi

# ---- 4) RAM-budgeted GPU-pool scheduler ----------------------------------------------------------
NGPU="${NGPU:-$(nvidia-smi -L 2>/dev/null | wc -l | tr -d ' ')}"; NGPU="${NGPU:-4}"
[[ "$NGPU" -ge 1 ]] || NGPU=1
TOTAL_GB="$(free -g 2>/dev/null | awk '/^Mem:/{print $2}')"; TOTAL_GB="${TOTAL_GB:-192}"
BUDGET_GB=$(( TOTAL_GB - HEADROOM_GB ))
echo "== scheduler: NGPU=$NGPU | RAM ${TOTAL_GB}G - ${HEADROOM_GB}G headroom = budget ${BUDGET_GB}G | eval-batch ${EVAL_BATCH}/${EVAL_MAX_TOKENS} =="

# pending models, largest-cache-first (long poles start early; small ones fill the gaps)
PENDING=()
while IFS= read -r m; do PENDING+=("$m"); done < <(
  for m in "${MODELS[@]}"; do printf '%s\t%s\n' "$(cache_gb "${m##*/}")" "$m"; done | sort -rn | cut -f2
)

# GPU-indexed slots (one job per GPU): "" = free
JOB_PID=(); JOB_RES=(); JOB_TAG=()
for ((g=0; g<NGPU; g++)); do JOB_PID[g]=""; JOB_RES[g]=0; JOB_TAG[g]=""; done

_reserved() { local s=0 g; for ((g=0; g<NGPU; g++)); do [[ -n "${JOB_PID[g]}" ]] && s=$((s + JOB_RES[g])); done; echo "$s"; }
_nbusy()    { local n=0 g; for ((g=0; g<NGPU; g++)); do [[ -n "${JOB_PID[g]}" ]] && n=$((n + 1)); done; echo "$n"; }

cleanup() {
  trap - INT TERM
  echo "== interrupted — terminating lanes ==" >&2
  local g
  for ((g=0; g<NGPU; g++)); do [[ -n "${JOB_PID[g]}" ]] && kill -TERM -"${JOB_PID[g]}" 2>/dev/null || true; done
  sleep 3
  for ((g=0; g<NGPU; g++)); do [[ -n "${JOB_PID[g]}" ]] && kill -KILL -"${JOB_PID[g]}" 2>/dev/null || true; done
  exit 130
}
trap cleanup INT TERM

launch() {  # <hf_id> <gpu> <reserve_gb>
  local m="$1" gpu="$2" need="$3" tag="${1##*/}" log="$LOGDIR/mgpu_${1##*/}.log"
  echo "[dispatch $(date '+%H:%M:%S')] $tag -> GPU $gpu (reserve ${need}G, in-flight $(( $(_reserved) + need ))/${BUDGET_GB}G) -> $log"
  CUDA_VISIBLE_DEVICES="$gpu" "$PY" scripts/e5_scaleout.py \
      --skip-extract --n-samples "$N_SAMPLES" --models "$m" \
      --eval-batch-size="$EVAL_BATCH" --eval-max-batch-tokens="$EVAL_MAX_TOKENS" \
      ${PASS[@]+"${PASS[@]}"} > "$log" 2>&1 &
  JOB_PID[gpu]=$!; JOB_RES[gpu]="$need"; JOB_TAG[gpu]="$tag"
}

dispatch() {  # scan pending largest-first; launch every model that fits a free GPU within budget
  local newpending=() m need gpu g cur
  for m in ${PENDING[@]+"${PENDING[@]}"}; do
    need=$(( $(cache_gb "${m##*/}") + OVERHEAD_GB ))
    gpu=-1; for ((g=0; g<NGPU; g++)); do [[ -z "${JOB_PID[g]}" ]] && { gpu=$g; break; }; done
    cur=$(_reserved)
    if [[ "$gpu" -ge 0 ]] && { [[ $((cur + need)) -le "$BUDGET_GB" ]] || [[ "$(_nbusy)" -eq 0 ]]; }; then
      launch "$m" "$gpu" "$need"
    else
      newpending+=("$m")
    fi
  done
  PENDING=(${newpending[@]+"${newpending[@]}"})
}

reap() {  # free any GPU whose lane has exited
  local g pid rc
  for ((g=0; g<NGPU; g++)); do
    pid="${JOB_PID[g]}"; [[ -z "$pid" ]] && continue
    if ! kill -0 "$pid" 2>/dev/null; then
      wait "$pid"; rc=$?
      echo "[done $(date '+%H:%M:%S')] ${JOB_TAG[g]} rc=$rc (freed GPU $g, ${JOB_RES[g]}G)"
      JOB_PID[g]=""; JOB_RES[g]=0; JOB_TAG[g]=""
    fi
  done
}

while [[ "${#PENDING[@]}" -gt 0 || "$(_nbusy)" -gt 0 ]]; do
  dispatch
  if [[ "$(_nbusy)" -gt 0 ]]; then sleep 5; reap; fi
done
trap - INT TERM
echo "== all lanes complete: ${TAGS[*]} =="
