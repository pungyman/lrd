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
# Prereqs (both landed — do not revert):
#   - e5_scaleout.py isolates notebook execution per model (results/executed_nb/<tag>/), else lanes
#     race the shared notebooks/*.ipynb.
#   - nb08 `_dose_rows` .clone()s its subsample; without it _dose_X pins a SECOND full copy of the
#     cache (~43 GB) per lane and 3 lanes OOM-kill a 192 GB box.
#
# Usage:
#   scripts/run_e7_multigpu.sh --tier non-thinking          # the 7 non-thinking models across all GPUs
#   scripts/run_e7_multigpu.sh --pull-only --tier non-thinking   # stage caches, then exit (idempotent)
#   scripts/run_e7_multigpu.sh Qwen/Qwen2.5-7B-Instruct google/gemma-2-2b-it   # specific models
#   NGPU=2 scripts/run_e7_multigpu.sh --tier non-thinking --subset             # 2-lane smoke
#   scripts/run_e7_multigpu.sh --no-pull --tier non-thinking                   # caches already local
# Env overrides: NGPU (default = detected GPUs), HEADROOM_GB (default 20), EVAL_BATCH /
#   EVAL_MAX_TOKENS (default sized from the detected per-GPU VRAM; 16/4096 on 24 GB or unknown
#   cards), E5_TASKS (DEFAULT mgsm — the E7 MGSM-only mode; comma list overrides, e.g.
#   mgsm,mmlu,xwinograd for the full set), SKIP_WARMUP (1 to skip the serial dataset warmup),
#   S3_ACTS_URI, LANE_THREADS (per-lane BLAS/OMP cap; default = vCPU / NGPU).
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
# Per-lane eval batch sized from the DETECTED per-GPU VRAM (same ladder as run_e7_singlecard.sh §0;
# lanes are one-model-per-GPU, so per-card VRAM is the right basis). Explicit EVAL_BATCH /
# EVAL_MAX_TOKENS exports still win. `|| true`: pipefail + no nvidia-smi (CPU staging box) must not
# kill --pull-only; empty -> 0 -> the conservative 16/4096 branch.
VRAM_MB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ' || true)"
VRAM_MB="${VRAM_MB:-0}"
# nvidia-smi error text lands on STDOUT ("No devices were found" / NVML init failures) — a
# non-numeric VRAM_MB reaches `-ge` as a variable NAME and set -u makes that a fatal shell error.
[[ "$VRAM_MB" =~ ^[0-9]+$ ]] || VRAM_MB=0
if   [[ "$VRAM_MB" -ge 80000 ]]; then _EB=64; _ET=32768   # H100 / GB202 (80-96 GB)
elif [[ "$VRAM_MB" -ge 40000 ]]; then _EB=32; _ET=16384   # L40S / A100-40 (40-48 GB)
else                                  _EB=16; _ET=4096    # A10G / L4 (24 GB) — also the safe unknown
fi
EVAL_BATCH="${EVAL_BATCH:-$_EB}"
EVAL_MAX_TOKENS="${EVAL_MAX_TOKENS:-$_ET}"

# $REPO-anchored, not BASH_SOURCE: usage() runs after the `cd "$REPO"` above, so a relative
# invocation path (e.g. `bash LRD/scripts/run_e7_multigpu.sh --help`) would no longer resolve.
# Pattern-addressed (not line numbers) so the block survives edits above it.
usage() { sed -n '/^# Usage:/,/^set -euo/p' "$REPO/scripts/run_e7_multigpu.sh" | sed '$d' >&2; exit 2; }

# ---- args: --no-pull / --pull-only / --tier X / bare model ids / passthrough flags ----------------
PULL=1; PULL_ONLY=0; TIER=""; MODELS=(); PASS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --no-pull)   PULL=0; shift ;;
    --pull-only) PULL_ONLY=1; shift ;;
    -h|--help)   usage ;;
    --tier)      [[ $# -ge 2 ]] || { echo "ERROR: --tier needs a value (non-thinking|reasoning|all)" >&2; exit 2; }
                 TIER="$2"; shift 2 ;;
    --tier=*)    TIER="${1#*=}"                           # equals form must NOT fall to the `-*)` arm:
                                                          # TIER would stay empty and the run silently
                                                          # dispatch the DEFAULT tier instead of the asked one
                 [[ -n "$TIER" ]] || { echo "ERROR: --tier= needs a value (non-thinking|reasoning|all)" >&2; exit 2; }
                 shift ;;
    # --models feeds the wrapper's OWN model list (pull + gate + per-lane dispatch), so it must NOT
    # fall through to PASS: each lane already passes `--models <its model>`, and a stray bare
    # `--models` in PASS would argparse-last-win to an EMPTY list -> every lane runs the full ladder,
    # racing the same per-tag artifacts. Zero ids must fail LOUDLY (an empty shell var would
    # otherwise silently dispatch the default tier).
    --models|--models=*)
                 _nm=${#MODELS[@]}
                 if [[ "$1" == *=* && -n "${1#*=}" ]]; then MODELS+=("${1#*=}"); fi
                 shift
                 while [[ $# -gt 0 && "$1" != -* ]]; do MODELS+=("$1"); shift; done
                 [[ ${#MODELS[@]} -gt "$_nm" ]] || { echo "ERROR: --models needs at least one model id" >&2; exit 2; } ;;
    # multi-value (nargs="*") e5_scaleout flags: consume EVERY following non-flag token. argparse
    # does NOT split commas, so the old "--flag=a,b" advice fed a single bogus comma-joined value.
    --notebooks|--e4-models)
                 PASS+=("$1"); shift
                 while [[ $# -gt 0 && "$1" != -* ]]; do PASS+=("$1"); shift; done ;;
    # value-taking e5_scaleout flags: consume the following token too, so the SPACE form works.
    # Without this the value (e.g. the `16` of `--eval-batch-size 16`) falls to the `*)` arm and
    # becomes a bogus model id, silently discarding --tier.
    # (list mirrors every single-value flag in e5_scaleout.py's argparse — keep in sync with
    #  run_e7_singlecard.sh's copy.)
    --n-samples|--batch-size|--eval-batch-size|--eval-max-batch-tokens|--n-dev-gen|--n-trials|--pool-dev|--search|--mde|--timeout|--s3-uri)
                 [[ $# -ge 2 ]] || { echo "ERROR: $1 needs a value" >&2; exit 2; }
                 # keep the wrapper's n in lockstep with a passthrough --n-samples: pull, gate and
                 # the lanes' E5_N_SAMPLES all derive from N_SAMPLES (see singlecard for the trap).
                 if [[ "$1" == "--n-samples" ]]; then N_SAMPLES="$2"; fi
                 PASS+=("$1" "$2"); shift 2 ;;
    --n-samples=*)                                        # equals form must sync N_SAMPLES too
                 N_SAMPLES="${1#*=}"; PASS+=("$1"); shift ;;
    -*)          PASS+=("$1"); shift ;;                   # boolean / already =value flag
    *)           MODELS+=("$1"); shift ;;                 # bare HF ids
  esac
done

[[ -x "$PY" ]] || { echo "ERROR: $PY not found — create the venv first." >&2; exit 1; }
mkdir -p "$ACTS_DIR" "$LOGDIR"

# E5_TASKS DEFAULTS to mgsm (2026-07-18 — the E7 protocol is MGSM-only; every headline reads MGSM).
# Exported BEFORE the §3 warmup, which imports src/benchmarks.py and warms exactly TASKS. A caller's
# export/prefix overrides; full set: E5_TASKS=mgsm,mmlu,xwinograd.
export E5_TASKS="${E5_TASKS:-mgsm}"

# ---- resolve the full HF ids + short tags this run needs (reuse the models.py tier map) -----------
# A typo'd tier MUST fail loudly: silently falling back to LADDER_13 would pull ~500 GB and dispatch
# the reasoning models, which cannot fit a 24 GB card.
if [[ ${#MODELS[@]} -gt 0 && -n "$TIER" ]]; then
  echo "ERROR: got both --tier '$TIER' and model id(s) '${MODELS[*]}'. Models would silently win and" >&2
  echo "       --tier be discarded — usually a mis-parsed flag value. Pass one or the other." >&2
  exit 2
fi
if   [[ ${#MODELS[@]} -gt 0 ]]; then TAG_SRC=("${MODELS[@]}")
elif [[ -n "$TIER" ]];         then TAG_SRC=(--tier "$TIER")
else                                TAG_SRC=(--tier non-thinking); fi   # default: the non-thinking tier
MODELS=()
while IFS= read -r _id; do MODELS+=("$_id"); done < <("$PY" - "${TAG_SRC[@]}" <<'PY'
import sys
sys.path.insert(0, "src")
from models import TIERS
a = sys.argv[1:]
if a and a[0] == "--tier":
    if a[1] not in TIERS:
        sys.exit(f"ERROR: unknown tier {a[1]!r} — pick one of: {', '.join(sorted(TIERS))}")
    ids = list(TIERS[a[1]])
else:
    ids = a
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
# `sync`, not `cp`: cp has no skip-if-present, so a re-invocation (or the smoke -> full-run sequence)
# re-downloads every byte and an interrupted pull restarts from zero. The sidecar is
# `<stem>.meta.json` — acts_meta_path() is acts_cache_path().with_suffix(".meta.json"), which
# REPLACES the .pt. An `<stem>.pt.meta.json` include matches nothing and silently ships no metadata,
# and load_acts_meta() then FileNotFoundErrors on every model.
if [[ "$PULL" -eq 1 ]]; then
  command -v aws >/dev/null || { echo "ERROR: aws CLI not found; use --no-pull if caches are local." >&2; exit 1; }
  INCLUDES=()
  for tag in "${TAGS[@]}"; do
    INCLUDES+=(--include "acts_${tag}_n${N_SAMPLES}_stratified-s0.pt"
               --include "acts_${tag}_n${N_SAMPLES}_stratified-s0.meta.json")
  done
  echo "== syncing ${#TAGS[@]} cache(s) from ${S3_ACTS_URI} -> ${ACTS_DIR} =="
  aws s3 sync "$S3_ACTS_URI/" "$ACTS_DIR/" --exclude "*" "${INCLUDES[@]}"
fi

# ---- 2) cache-presence report (a MISSING cache silently triggers a CPU re-extraction) -------------
echo "== cache presence (n=${N_SAMPLES}) =="
"$PY" - "$ACTS_DIR" "$N_SAMPLES" "${TAGS[@]}" <<'PY'
import sys, pathlib
acts_dir, n, tags = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3:]
miss = []
for tag in tags:
    pt = acts_dir / f"acts_{tag}_n{n}_stratified-s0.pt"
    meta = pt.with_suffix(".meta.json")          # mirrors extract.acts_meta_path (.pt -> .meta.json)
    ok = pt.exists() and meta.exists()
    size = f"{pt.stat().st_size / 1e9:6.1f} GB" if pt.exists() else "   absent"
    print(f"  [{'OK ' if ok else 'MISS'}] {tag:28s} {size}{'' if meta.exists() else '  (sidecar MISSING)'}")
    if not ok:
        miss.append(tag)
if miss:
    sys.exit(f"ERROR: {len(miss)} cache(s) incomplete: {', '.join(miss)}\n"
             f"  A missing cache does NOT skip work — the phases call load_or_extract_acts(), which\n"
             f"  falls through to a fresh EXTRACTION on a miss despite --skip-extract. Fix the pull\n"
             f"  (re-run --pull-only; sync is resumable), then re-run.")
PY

# NOTE: the n=7500 caches above are ALL this run needs. The E6 P0/P1 cache screen (e6_phase01) —
# which hardcodes n_samples=512 and would therefore want a SECOND, unbanked cache — is now OPT-IN
# and OFF by default (e5_scaleout.py --with-screen). Do not re-enable it without staging n=512
# first: a miss sends load_or_extract_acts(device="cpu") into a CPU re-extraction, i.e. a hang,
# on a run launched with --skip-extract.

if [[ "$PULL_ONLY" -eq 1 ]]; then
  echo "== --pull-only: caches staged, exiting before dispatch =="
  exit 0
fi

# ---- 3) serial dataset+tokenizer warmup: populate the SHARED data/benchmarks/ HF cache ONCE so the
#         lanes don't idle on the datasets filelock during first download (SKIP_WARMUP=1 to skip).
#         HARD-FAILS on any language the run will actually evaluate: a gated repo (Global-MMLU terms)
#         or a bad HF_TOKEN otherwise surfaces hours later, inside every lane, after GPU time is spent.
if [[ "${SKIP_WARMUP:-0}" != 1 ]]; then
  echo "== warming benchmark datasets (serial, once) =="
  "$PY" - <<'PY'
import sys
sys.path.insert(0, "src")
from config import Config
from benchmarks import TASKS, eval_languages, load_benchmark
cfg = Config(n_samples=7500)
bad = []
for task in TASKS:
    # eval_languages(task, cfg), NOT benchmark_languages(task): the latter includes languages the run
    # never evaluates (e.g. XWinograd 'pt', absent from config.LANGS) and would fail the gate on a
    # dataset the run does not need.
    for lang in eval_languages(task, cfg):
        try:
            load_benchmark(task, lang, "test", cfg=cfg, n_shot=(8 if task == "mgsm" else 0))
            print("  warm", task, lang, flush=True)
        except Exception as e:
            print("  FAIL", task, lang, repr(e)[:200], flush=True)
            bad.append(f"{task}/{lang}: {type(e).__name__}")
if bad:
    sys.exit("ERROR: %d benchmark load(s) failed BEFORE dispatch — fix these, they would kill every\n"
             "  lane hours in:\n    %s\n  Common cause: HF_TOKEN unset, or the account has not accepted\n"
             "  the CohereLabs/Global-MMLU dataset terms on huggingface.co." % (len(bad), "\n    ".join(bad)))
print("warmup done", flush=True)
PY
fi

# ---- decode hygiene + trough-seed guard (parity with run_e7_singlecard.sh §3). e5_scaleout
#      re-derives the decode env per model from the registry either way; E5_REASON_MAX_NEW_TOKENS
#      deliberately survives as the reasoning-cap speed lever (models.py §6).
unset E5_ENABLE_THINKING E5_MAX_NEW_TOKENS 2>/dev/null || true
if [[ -n "${E5_TROUGH:-}" ]]; then
  echo "WARNING: inherited E5_TROUGH=${E5_TROUGH} — it OUTRANKS every lane's fresh trough measurement" >&2
  echo "         (precedence: E5_TROUGH > E5_TROUGH_JSON) and applies ONE global layer index to every" >&2
  echo "         model. unset it unless that is deliberate." >&2
fi

# ---- 4) RAM-budgeted GPU-pool scheduler ----------------------------------------------------------
NGPU="${NGPU:-$(nvidia-smi -L 2>/dev/null | wc -l | tr -d ' ')}"; NGPU="${NGPU:-4}"
[[ "$NGPU" -ge 1 ]] || NGPU=1
TOTAL_GB="$(free -g 2>/dev/null | awk '/^Mem:/{print $2}')"; TOTAL_GB="${TOTAL_GB:-192}"
BUDGET_GB=$(( TOTAL_GB - HEADROOM_GB ))
# Per-lane BLAS cap. The estimator builds (np.cov / eigh in src/operators.py) are CPU-bound and each
# lane's OpenBLAS/MKL otherwise grabs all vCPUs -> N-way oversubscription across concurrent lanes.
NCPU="$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 48)"
LANE_THREADS="${LANE_THREADS:-$(( NCPU / NGPU ))}"; [[ "$LANE_THREADS" -ge 1 ]] || LANE_THREADS=1
echo "== scheduler: NGPU=$NGPU | RAM ${TOTAL_GB}G - ${HEADROOM_GB}G headroom = budget ${BUDGET_GB}G |" \
     "eval-batch ${EVAL_BATCH}/${EVAL_MAX_TOKENS} | ${LANE_THREADS} BLAS threads/lane of ${NCPU} vCPU |" \
     "tasks=${E5_TASKS} =="

# pending models, largest-cache-first (long poles start early; small ones fill the gaps)
PENDING=()
while IFS= read -r m; do PENDING+=("$m"); done < <(
  for m in "${MODELS[@]}"; do printf '%s\t%s\n' "$(cache_gb "${m##*/}")" "$m"; done | sort -rn | cut -f2
)

# GPU-indexed slots (one job per GPU): "" = free
JOB_PID=(); JOB_RES=(); JOB_TAG=()
for ((g=0; g<NGPU; g++)); do JOB_PID[g]=""; JOB_RES[g]=0; JOB_TAG[g]=""; done
FAILED=()

_reserved() { local s=0 g; for ((g=0; g<NGPU; g++)); do [[ -n "${JOB_PID[g]}" ]] && s=$((s + JOB_RES[g])); done; echo "$s"; }
_nbusy()    { local n=0 g; for ((g=0; g<NGPU; g++)); do [[ -n "${JOB_PID[g]}" ]] && n=$((n + 1)); done; echo "$n"; }

_kill_lanes() {
  local g
  for ((g=0; g<NGPU; g++)); do [[ -n "${JOB_PID[g]}" ]] && kill -TERM -"${JOB_PID[g]}" 2>/dev/null || true; done
  sleep 3
  for ((g=0; g<NGPU; g++)); do [[ -n "${JOB_PID[g]}" ]] && kill -KILL -"${JOB_PID[g]}" 2>/dev/null || true; done
}
cleanup() {            # INT/TERM: explicit teardown, then die
  trap - INT TERM EXIT
  echo "== interrupted — terminating lanes ==" >&2
  _kill_lanes
  exit 130
}
on_exit() {            # any OTHER exit path (incl. set -e): never leak orphan lanes holding GPUs+RAM
  local rc=$?
  trap - EXIT
  [[ "$(_nbusy)" -eq 0 ]] || { echo "== driver exiting (rc=$rc) with lanes in flight — terminating ==" >&2; _kill_lanes; }
  exit "$rc"
}
trap cleanup INT TERM
trap on_exit EXIT

launch() {  # <hf_id> <gpu> <reserve_gb>
  local m="$1" gpu="$2" need="$3" tag="${1##*/}" log="$LOGDIR/mgpu_${1##*/}.log"
  echo "[dispatch $(date '+%H:%M:%S')] $tag -> GPU $gpu (reserve ${need}G, in-flight $(( $(_reserved) + need ))/${BUDGET_GB}G) -> $log"
  CUDA_VISIBLE_DEVICES="$gpu" \
  OMP_NUM_THREADS="$LANE_THREADS" MKL_NUM_THREADS="$LANE_THREADS" \
  OPENBLAS_NUM_THREADS="$LANE_THREADS" NUMEXPR_NUM_THREADS="$LANE_THREADS" \
  "$PY" scripts/e5_scaleout.py \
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
      # `rc=0; wait || rc=$?`, NOT a bare `wait`: a bare `wait` is a simple command under `set -e`,
      # so the FIRST lane that exits nonzero (e5_scaleout returns 1 whenever any phase fails) would
      # kill this driver before rc is even read — orphaning every other lane. A failed lane must not
      # abort the pool; record it and report at the end.
      rc=0; wait "$pid" || rc=$?
      echo "[done $(date '+%H:%M:%S')] ${JOB_TAG[g]} rc=$rc (freed GPU $g, ${JOB_RES[g]}G)"
      [[ "$rc" -eq 0 ]] || FAILED+=("${JOB_TAG[g]}(rc=$rc)")
      JOB_PID[g]=""; JOB_RES[g]=0; JOB_TAG[g]=""
    fi
  done
}

while [[ "${#PENDING[@]}" -gt 0 || "$(_nbusy)" -gt 0 ]]; do
  dispatch
  if [[ "$(_nbusy)" -gt 0 ]]; then
    # backgrounded sleep + wait, NOT a foreground `sleep 5`: with `set -m` a foreground child owns the
    # terminal, so Ctrl-C's SIGINT goes to IT and not to this driver — `set -e` then kills the driver
    # rc=130 with the trap never running, silently orphaning every lane.
    sleep 5 & _s=$!; wait "$_s" 2>/dev/null || true
    reap
  fi
done
trap - INT TERM EXIT
if [[ ${#FAILED[@]} -gt 0 ]]; then
  echo "== FAILED lanes (${#FAILED[@]}/${#TAGS[@]}): ${FAILED[*]} — see $LOGDIR/mgpu_<tag>.log ==" >&2
  exit 1
fi
echo "== all lanes complete: ${TAGS[*]} =="
