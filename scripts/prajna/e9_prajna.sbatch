#!/bin/bash
# E9 ("fidelity-accuracy trade-off grid") job for Prajna — single A100 on the dgx partition.
# Submit FROM THE REPO ROOT via scripts/prajna/submit_e9.sh, or directly:
#   sbatch scripts/prajna/e9_prajna.sbatch <extract|calib|smoke|grid|lamgrid> [huggingface/model-id]
#
# The optional 2nd argument sets the model. Pass it POSITIONALLY — this job runs --export=NONE, so
# `LRD_MODEL=... sbatch ...` is silently dropped and every job would run the prajna_env default.
#
# Phases:
#
#   extract  build the n=7500 activation cache for $LRD_MODEL (no-op if already present). Prajna
#            has no S3 access, so the H100-era caches are re-derived here. ~33 GB at 7B.
#   calib    scripts/e9_dose_calibrate.py — the per-language dose->lambda solve. CPU-bound (d x d
#            covariances + eigendecompositions per layer); needs the cache and lots of RAM, no GPU.
#            Writes results/E9/<tag>/E9_calib_<tag>.csv + e9_specs/. Idempotent: re-running
#            overwrites, and nothing downstream reads a partial write (the CSV is written last).
#   smoke    the pre-grid gate. ONE language, three conds (clean / the centre arm / its 1.5x dose
#            rung) on BOTH engines, so it doubles as the 7B HF-vs-vLLM parity check. The 1.5x rung
#            is what makes this exercise the dose solve — the centre alone runs Zhao's lambda
#            verbatim and would not catch a calibration bug until full scale.
#   grid     scripts/e9_tradeoff_grid.py — the sweep. Shards per (lang, arm) and SKIPS existing
#            shards, so a walltime kill is resumed by resubmitting this same phase. Runs under the
#            vLLM env when E5_ENGINE=vllm (the default here).
#   lamgrid  scripts/e9_lambda_grid.py — the raw (lambda_mid x lambda_high) grid on the projection
#            arms. The `grid` phase moves BOTH bands with one alpha, so every asymmetric schedule
#            is unreachable there; this phase sweeps the two independently. Needs `calib` only for
#            its frozen e9_specs/ edit-sets — no dose solve is used. Shards per (lang, cell), so it
#            resumes exactly like `grid`. Knobs are set in the case block below, NOT in your shell
#            (--export=NONE). Its 1024-token cap is deliberate: at 512 clean `te` truncates 0.788
#            and `bn` 0.368, which confounds those panels before any intervention lands.
#
# Phase granularity is the checkpointing everywhere EXCEPT grid and lamgrid, which resume per shard.
#
# NOTE sbatch spools this script, so paths derive from SLURM_SUBMIT_DIR, not $0.
#SBATCH --job-name=lrd-e9
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=192G
#SBATCH --gres=gpu:1
#SBATCH --partition=dgx
#SBATCH --qos=dgx
#SBATCH --time=12:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err
#SBATCH --export=NONE
set -euo pipefail

PHASE="${1:?usage: sbatch e9_prajna.sbatch <extract|calib|smoke|grid|lamgrid> [model] [KEY=VALUE ...]}"
MODEL_ARG="${2:-}"
# Phase knobs arrive POSITIONALLY too, as KEY=VALUE after the model, for the same reason the model
# does: --export=NONE drops `E9_STAGES=... sbatch ...` silently and the grid runs every stage. Only
# the knobs the phase scripts read are accepted, so a typo fails here rather than being ignored.
#   sbatch ... e9_prajna.sbatch grid deepseek-ai/DeepSeek-R1-Distill-Qwen-7B E9_STAGES=clean,centre
#
# MULTI-GPU. `E9_LANES=N` runs N engines inside ONE job, one per allocated GPU, split by language.
# Ask for the GPUs and the CPUs to go with them -- the default 16 CPUs is sized for one lane:
#   sbatch --gres=gpu:4 --cpus-per-task=32 --partition=l40 --qos=l40 --time=12:00:00 \
#     --job-name=e9-grid-r1d scripts/prajna/e9_prajna.sbatch grid <model> E9_LANES=4
# This is the right axis because the QOS caps JOBS (MaxJobsPU=4), not GPUs: four lanes in one job
# cost one slot. It is data parallel, not tensor parallel -- see the grid case block for why.
for kv in "${@:3}"; do
  case "$kv" in
    E9_STAGES=*|E9_LANGS=*|E9_ARMS=*|E9_N=*|E9_NSHOT=*|E5_ENGINE=*|E9_SMOKE_LANG=*|E9_SMOKE_ARMS=*|E9_LANES=*|E5_EVAL_BATCH=*|E5_EVAL_MAX_BATCH_TOKENS=*)
      export "${kv?}"; echo "knob: $kv" ;;
    *) echo "ERROR: unknown phase knob '$kv' (accepted: E9_STAGES E9_LANGS E9_ARMS E9_N E9_NSHOT E5_ENGINE E9_SMOKE_LANG E9_SMOKE_ARMS E9_LANES E5_EVAL_BATCH E5_EVAL_MAX_BATCH_TOKENS)" >&2; exit 2 ;;
  esac
done

# --export=NONE gives a clean env, so no stale E5_*/E9_* export from the login shell can leak in
# (the E5_TROUGH class of bug). Everything needed is re-established below.
REPO="${SLURM_SUBMIT_DIR:?SLURM_SUBMIT_DIR unset — submit with sbatch, from the repo root}"
[[ -f "$REPO/scripts/prajna/prajna_env.sh" ]] || {
  echo "ERROR: $REPO does not look like the LRD repo root — sbatch from the repo root." >&2; exit 2; }
export LRD_REPO="$REPO"
# The model MUST arrive positionally, not as an env var: this job is --export=NONE, so an exported
# LRD_MODEL is dropped and prajna_env.sh would silently fall back to its default model.
[[ -n "$MODEL_ARG" ]] && export LRD_MODEL="$MODEL_ARG"
# shellcheck disable=SC1091
source "$REPO/scripts/prajna/prajna_env.sh"
cd "$REPO"

PY="$REPO/.venv/bin/python"
# vLLM pins an older transformers than the main venv, so it lives in its own conda env -- and
# WHICH env depends on the model: prajna_env.sh sets LRD_VLLM_PY from LRD_TAG, because Qwen3 needs
# vLLM 0.8.5 while everything else stays on the validated 0.7.3 (see scripts/prajna/validate_vllm.sbatch).
# E9_VLLM_PY still overrides, but only if set INSIDE this script -- jobs run --export=NONE.
VPY="${E9_VLLM_PY:-$LRD_VLLM_PY}"
[[ -x "$PY" ]] || { echo "ERROR: $PY missing — run scripts/prajna/setup_prajna.sh first." >&2; exit 1; }

echo "========================================================"
echo "SLURM JOB ${SLURM_JOB_ID:-<not-under-slurm>} | phase=$PHASE | node=$(hostname) | GPU=${CUDA_VISIBLE_DEVICES:-?}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
echo "model=$LRD_MODEL tag=$LRD_TAG n=$LRD_N_SAMPLES repo=$REPO HF_HOME=$HF_HOME"
echo "========================================================"

# Record the GPU high-water mark. Until 2026-09-01 this job only ever queried the card's
# *capacity* (the line above), never its usage, and extract.py's memory helpers were MPS-only and
# returned NaN on CUDA — so no run had ever produced a peak-memory number, and the question of
# whether this work fits an L40S and can route around the dgx QOS ceiling stayed open for months.
# This samples memory.used every 15 s and prints the maximum in the epilogue. It costs nothing,
# and unlike torch's counters it includes the CUDA context, so it is the figure to compare
# against the card. Guarded so CPU-only phases (calib) are unaffected.
GPU_PEAK_FILE="$(mktemp)"
if nvidia-smi -L >/dev/null 2>&1; then
  ( while true; do
      nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null \
        | sort -rn | head -1 >> "$GPU_PEAK_FILE"
      sleep 15
    done ) &
  GPU_SAMPLER_PID=$!
  # shellcheck disable=SC2064
  trap "kill $GPU_SAMPLER_PID 2>/dev/null || true" EXIT
fi

# Force HF offline for compute (rationale in e7_prajna.sbatch: a MITM'd-but-reachable hub makes
# extract's download path raise an uncaught SSLError, whereas offline raises the
# LocalEntryNotFoundError that IS caught and falls through to extraction). The sync re-enables it.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
"$PY" scripts/prajna/prefetch_prajna.py --check --model "$LRD_MODEL"

# Decode settings shared by every generative phase. Batch/token caps are the 40 GB-A100-safe values
# from the E8 job; raise E5_EVAL_MAX_BATCH_TOKENS if nvidia-smi shows headroom.
#
# THE BATCH DEFAULT MUST KNOW WHETHER THE MODEL REASONS. Both caps below describe the PROMPT side --
# E5_EVAL_MAX_BATCH_TOKENS is a prompt-token budget, and nothing in run_eval's batching consults
# max_new_tokens at all. At the 512-token cap of a non-reasoning model that is harmless. At the
# reasoning cap of 16384 a batch of 32 asks for 32 concurrent sequences x ~19k positions of KV,
# ~35 GB on top of a 15 GB model, and the CUDA allocator answers by retrying rather than failing:
# job 302604 sat at 0 of 750 generations for 2h15m emitting one `allocation failed with OOM`
# warning every 30 s, and 302692 repeated it because an earlier version of this fix was placed
# BELOW this line and so never saw an unset value. 4 is measured-safe on a 46 GB L40S. vLLM is
# unaffected: it pages its own KV and ignores these entirely.
export E5_TASKS=mgsm
if [[ -z "${E5_EVAL_BATCH:-}" ]]; then
  _IS_REASONING=$("$PY" -c "import sys; sys.path.insert(0, '$REPO/src'); from models import model_spec; print(int(model_spec('$LRD_MODEL').is_reasoning))" 2>/dev/null || echo "")
  case "$_IS_REASONING" in
    1) E5_EVAL_BATCH=4;  echo "batch: reasoning model -> E5_EVAL_BATCH=4 (32 OOM-thrashes at the 16384 cap)" ;;
    0) E5_EVAL_BATCH=32 ;;
    # The registry could not be read. Do NOT fall through to 32: on a reasoning model that is the
    # thrash above, which costs a whole walltime and looks like a hang rather than an error.
    *) echo "ERROR: could not read is_reasoning for $LRD_MODEL — pass E5_EVAL_BATCH=<n> explicitly." >&2; exit 7 ;;
  esac
fi
export E5_EVAL_BATCH
export E5_EVAL_MAX_BATCH_TOKENS="${E5_EVAL_MAX_BATCH_TOKENS:-16384}"
export E5_MODEL="$LRD_MODEL"
export E5_N_SAMPLES="$LRD_N_SAMPLES"
# vLLM hygiene + the context-window floor. At 4096 vLLM admits over-long te prompts and returns
# zero tokens with finish_reason="length" — silent empties, not an error. e9_tradeoff_grid.py sizes
# the window from the actual prompts and floors it at 8192; this is the belt-and-braces default.
export VLLM_LOGGING_LEVEL="${VLLM_LOGGING_LEVEL:-WARNING}"
export TOKENIZERS_PARALLELISM=false
export VLLM_WORKER_MULTIPROC_METHOD=spawn

CACHE="$REPO/data/activations/acts_${LRD_TAG}_n${LRD_N_SAMPLES}_stratified-s0.pt"
CALIB="$REPO/results/E9/${LRD_TAG}/E9_calib_${LRD_TAG}.csv"

require_cache() {
  [[ -s "$CACHE" ]] || { echo "ERROR: activation cache missing: $CACHE" >&2
    echo "       run the 'extract' phase for this model first." >&2; exit 3; }
  echo "using activation cache $CACHE ($(du -h "$CACHE" | cut -f1))"
}

require_calib() {
  [[ -s "$CALIB" ]] || { echo "ERROR: calibration missing: $CALIB" >&2
    echo "       run the 'calib' phase for this model first." >&2; exit 3; }
  echo "using calibration $CALIB ($(wc -l < "$CALIB") lines)"
}

require_vllm() {
  [[ -x "$VPY" ]] || { echo "ERROR: vLLM interpreter not found: $VPY" >&2
    echo "       set E9_VLLM_PY, or run this phase with E5_ENGINE=hf." >&2; exit 5; }
  "$VPY" -c 'import vllm, torch; print("vllm", vllm.__version__, "| torch", torch.__version__)'
}

rc=0
case "$PHASE" in
  extract)
    "$PY" scripts/e5_scaleout.py --extract-only --models "$LRD_MODEL" \
          --n-samples "$LRD_N_SAMPLES" --batch-size 128 || rc=$?
    ;;

  calib)
    require_cache
    # CPU only — the GPU allocation is incidental (this partition has no CPU-only queue we use).
    E9_DOSE_ROWS="${E9_DOSE_ROWS:-512}" E9_DOSE_POOL="${E9_DOSE_POOL:-geo}" \
      "$PY" scripts/e9_dose_calibrate.py || rc=$?
    ;;

  smoke)
    require_calib
    # ONE language x three conds, on BOTH engines. The centre arm runs Zhao's lambda verbatim; the
    # d150 rung is dose-calibrated, so this covers the solve too.
    #
    # Each engine writes its OWN shard dir via E9_SHARD_DIR. The alternative -- both writing the
    # grid's dir and moving it aside between engines -- would silently relocate a COMPLETED grid's
    # shards if anyone re-ran the smoke afterwards. 750 duplicated generations (about a minute on
    # vLLM) is a cheap price for a phase that cannot damage the grid.
    SM_LANG="${E9_SMOKE_LANG:-sw}"
    SM_ARMS="${E9_SMOKE_ARMS:-clean,e9_alg1_proj_r10_d100,e9_alg1_proj_r10_d150}"
    # The HF leg's batch is set once, above, where the value is still unset and a caller's choice is
    # still distinguishable from the default -- not here, which is below it.
    echo "smoke: HF leg at E5_EVAL_BATCH=$E5_EVAL_BATCH"
    echo "== smoke 1/2: HF engine | lang=$SM_LANG | arms=$SM_ARMS =="
    E5_ENGINE=hf E9_SHARD_DIR=e9_grid_smoke_hf E9_LANGS="$SM_LANG" E9_ARMS="$SM_ARMS" \
      "$PY" scripts/e9_tradeoff_grid.py || rc=$?
    if [[ "$rc" == "0" ]]; then
      echo "== smoke 2/2: vLLM engine (isolated env), same lang + arms =="
      require_vllm
      E5_ENGINE=vllm E9_SHARD_DIR=e9_grid_smoke_vllm E9_LANGS="$SM_LANG" E9_ARMS="$SM_ARMS" \
        "$VPY" scripts/e9_tradeoff_grid.py || rc=$?
    fi
    if [[ "$rc" == "0" ]]; then
      echo "== smoke: HF vs vLLM per-item agreement =="
      "$PY" scripts/e9_smoke_compare.py \
        "$REPO/results/E9/${LRD_TAG}/e9_grid_smoke_hf" \
        "$REPO/results/E9/${LRD_TAG}/e9_grid_smoke_vllm" || rc=$?
    fi
    ;;

  grid)
    require_calib
    ENGINE="${E5_ENGINE:-vllm}"
    [[ "$ENGINE" == "vllm" ]] && require_vllm
    GPY="$PY"; [[ "$ENGINE" == "vllm" ]] && GPY="$VPY"
    LANES="${E9_LANES:-1}"

    if [[ "$LANES" -le 1 ]]; then
      E5_ENGINE="$ENGINE" "$GPY" scripts/e9_tradeoff_grid.py || rc=$?
    else
      # DATA parallel, one engine per GPU -- NOT tensor parallel. The grid is throughput-bound on
      # ~104.5k independent generations, so splitting the WORK beats splitting the MODEL: an 8B
      # model fits one card, and tensor parallelism would pay an all-reduce per layer to gain
      # nothing. It would also move the model out of this process, which is exactly what breaks the
      # intervention hook seam (job 301937) -- so `E5_VLLM_TP` stays unset here deliberately.
      #
      # Lanes cooperate through the shard directory rather than through a scheduler: a shard is
      # written last, so a shard on disk is complete, and every lane skips what it finds. Splitting
      # by LANGUAGE (not by arm) keeps each lane's engine loaded once and each stage a complete
      # figure when the lanes finish.
      #
      # The split is round-robin over a LOW-RESOURCE-FIRST ordering, not over the alphabet. The
      # four low-resource languages generate far longer continuations than the rest -- te and bn
      # are the ones that truncate at 512 on the 7B (tradeoff_grid.md) -- so they set each lane's
      # runtime, and a plain alphabetical round-robin at 4 lanes puts bn (index 0) and te (index 8)
      # in the SAME lane while another lane gets neither. Dealing the expensive ones out first
      # gives each lane at most one.
      GPUS="${CUDA_VISIBLE_DEVICES:-}"
      IFS=',' read -r -a _gpu <<< "$GPUS"
      [[ ${#_gpu[@]} -eq 0 ]] && _gpu=(0)
      if [[ "$LANES" -gt "${#_gpu[@]}" ]]; then
        echo "ERROR: E9_LANES=$LANES but only ${#_gpu[@]} GPU(s) allocated (CUDA_VISIBLE_DEVICES=$GPUS)." >&2
        echo "       submit with --gres=gpu:$LANES." >&2; exit 6
      fi
      # The languages come from the calibration table, not from a list duplicated here.
      ALL_LANGS="${E9_LANGS:-$("$PY" -c "
import pandas, sys
print(','.join(sorted(pandas.read_csv(sys.argv[1]).lang.unique())))" "$CALIB")}"
      # LOW_RESOURCE lives in src/evaluate.py; read it rather than restating it here.
      ALL_LANGS="$("$PY" -c "
import sys
sys.path.insert(0, sys.argv[1] + '/src')
from evaluate import LOW_RESOURCE
langs = [l for l in sys.argv[2].split(',') if l]
print(','.join(sorted(langs, key=lambda l: (l not in LOW_RESOURCE, l))))" "$REPO" "$ALL_LANGS")"
      IFS=',' read -r -a _lang <<< "$ALL_LANGS"
      echo "grid: $LANES lanes over ${#_lang[@]} languages on GPUs ${_gpu[*]:0:$LANES}"
      declare -a _group
      for i in "${!_lang[@]}"; do
        j=$(( i % LANES ))
        _group[$j]="${_group[$j]:+${_group[$j]},}${_lang[$i]}"
      done
      declare -a _pid
      for (( j=0; j<LANES; j++ )); do
        [[ -z "${_group[$j]:-}" ]] && continue          # more lanes than languages
        lane_log="slurm_logs/${SLURM_JOB_NAME:-lrd-e9}-${SLURM_JOB_ID:-0}.lane${j}.out"
        echo "  lane $j -> GPU ${_gpu[$j]} langs ${_group[$j]}  ($lane_log)"
        CUDA_VISIBLE_DEVICES="${_gpu[$j]}" E9_LANE="$j" E9_LANGS="${_group[$j]}"           E5_ENGINE="$ENGINE" "$GPY" scripts/e9_tradeoff_grid.py > "$lane_log" 2>&1 &
        _pid[$j]=$!
      done
      for (( j=0; j<LANES; j++ )); do
        [[ -z "${_pid[$j]:-}" ]] && continue
        if ! wait "${_pid[$j]}"; then
          echo "lane $j FAILED (see its log)" >&2; rc=1
        else
          echo "lane $j done"
        fi
      done
      # Every lane reduces at its own exit, so the last one to finish may have written a partial
      # aggregate -- it globs the shard dir, and a lane that finished earlier saw fewer shards.
      # This pass is the authoritative one: generation is over, so it sees every shard there is.
      echo "grid: final reduce over all shards"
      E5_ENGINE="$ENGINE" E9_REDUCE_ONLY=1 "$GPY" scripts/e9_tradeoff_grid.py || rc=$?
    fi
    ;;

  lamgrid)
    require_calib
    # Raw lambda grid: 5 mid x 5 high on the projection arms at rank 10, bands fixed at Zhao's
    # schedule (read off the frozen spec blob, so the (+0.3,-0.3) cell is bit-comparable to the
    # dose grid's centre). No dose calibration on this path — see the script docstring.
    #
    # 1024, not the repo's 512 default: `te`/`bn` truncate before the answer at 512 (Corrections
    # #7 err-high, and C3 moved to 1024 for the same reason).
    export LG2_BASES="${LG2_BASES:-alg1,diffpca}"
    export LG2_RANK="${LG2_RANK:-10}"
    export LG2_MID="${LG2_MID:-0,0.1,0.2,0.3,0.4}"
    export LG2_HIGH="${LG2_HIGH:-0,-0.1,-0.2,-0.3,-0.4}"
    export LG2_MAX_NEW="${LG2_MAX_NEW:-1024}"
    export LG2_NSHOT="${LG2_NSHOT:-8}"
    ENGINE="${E5_ENGINE:-vllm}"
    if [[ "$ENGINE" == "vllm" ]]; then
      require_vllm
      E5_ENGINE=vllm "$VPY" scripts/e9_lambda_grid.py || rc=$?
    else
      E5_ENGINE=hf "$PY" scripts/e9_lambda_grid.py || rc=$?
    fi
    ;;

  *)
    echo "ERROR: unknown phase '$PHASE' (want extract|calib|smoke|grid|lamgrid)" >&2; exit 2 ;;
esac

# Push artifacts to the HF results repo (the Prajna stand-in for the S3 results bucket). Explicitly
# online. Non-fatal: on an air-gapped compute node, re-run from the login node afterwards.
HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 HF_DATASETS_OFFLINE=0 "$PY" scripts/prajna/hf_sync_results.py \
  || echo "WARN: HF results sync failed (air-gapped node or missing HF_TOKEN) — run hf_sync_results.py from the login node."

# The GPU high-water mark, from the sampler armed at the top. Printed before the rc line so it is
# banked with the job log even when the phase itself failed.
if [[ -n "${GPU_SAMPLER_PID:-}" ]]; then
  kill "$GPU_SAMPLER_PID" 2>/dev/null || true
  GPU_PEAK_MIB="$(sort -rn "$GPU_PEAK_FILE" 2>/dev/null | head -1)"
  GPU_TOTAL_MIB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | sort -rn | head -1)"
  if [[ -n "$GPU_PEAK_MIB" && -n "$GPU_TOTAL_MIB" ]]; then
    echo "peak GPU memory (nvidia-smi, ${GPU_PEAK_MIB} MiB of ${GPU_TOTAL_MIB} MiB) = $(( 100 * GPU_PEAK_MIB / GPU_TOTAL_MIB ))% of card"
  fi
  rm -f "$GPU_PEAK_FILE"
fi

echo "phase $PHASE finished rc=$rc"
exit "$rc"
