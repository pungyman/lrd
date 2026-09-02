#!/bin/bash
# E8 ("language substitution" workshop paper) job for Prajna — single A100 on the dgx partition.
# Submit FROM THE REPO ROOT via scripts/prajna/submit_e8.sh, or directly:
#   sbatch scripts/prajna/e8_prajna.sbatch <extract|c3|d1|b2|d2> [huggingface/model-id] [hf|vllm]
#
# The optional 2nd argument sets the model. Pass it POSITIONALLY — this job runs --export=NONE, so
# `LRD_MODEL=... sbatch ...` is silently dropped and every job would run the prajna_env default.
#
# Phases (phase granularity IS the checkpointing — nothing resumes mid-phase except d1, which
# shards per (lang, arm, cell) and skips existing shards):
#
#   extract  build the n=7500 activation cache for $LRD_MODEL (no-op if already present).
#            Prajna has no S3 access, so the H100-era caches are re-derived here rather than
#            transferred. Deterministic given the same corpus + seed; the b2 phase asserts the
#            rebuilt basis matches the banked one where both exist (Qwen2.5-3B).
#   c3       prompt-level control (C3 / paper §6). NEEDS NO CACHE AND NO SUBSPACE — no hooks are
#            installed at all — so it can run first, or concurrently with extract on another node.
#            Runs on vLLM by default (E5_ENGINE=vllm): unhooked generation is exactly the
#            straggler-bound workload continuous batching wins on. As of 2026-08-25 this phase is
#            7 conditions x 250 problems = 16,750 generations at a 1024-token cap (the 3750-at-512
#            version took 17:54), so budget roughly 1.5-2.5 h. Every arm is unhooked, so the vLLM
#            path carries no intervention-fidelity risk. The knobs that set the run's shape live
#            in the c3 case block below, NOT in your shell -- see --export=NONE above.
#            Pass the engine as the 3rd POSITIONAL arg (`... c3 <model> hf`) — E5_ENGINE from the
#            submitting shell is dropped by --export=NONE, same trap as LRD_MODEL above.
#   d1       Zhao's 4x4 lambda grid replication (D1 / paper §8). Needs the cache.
#   b2       fidelity-locked evaluation on the frozen test half (B2 / confirms paper §5).
#            Needs the cache AND results/E8/lambda_reselect_<tag>.csv from scripts/e8_lambda_reselect.py.
#   d2       layer-permutation A/B: the released code's actual (2a+1) schedule vs matched layers
#            (D2 / paper §8). Needs the cache.
#
# NOTE sbatch spools this script, so paths derive from SLURM_SUBMIT_DIR, not $0.
#SBATCH --job-name=lrd-e8
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --gres=gpu:1
#SBATCH --partition=dgx
#SBATCH --qos=dgx
#SBATCH --time=12:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err
#SBATCH --export=NONE
set -euo pipefail

PHASE="${1:?usage: sbatch e8_prajna.sbatch <extract|c3|d1|b2|d2> [model] [hf|vllm] [think|nothink]}"
MODEL_ARG="${2:-}"
# The engine must arrive POSITIONALLY for the same reason the model does: --export=NONE drops an
# E5_ENGINE exported by the submitting shell, so an env-only knob would silently always pick the
# default. The env form still works when this script is run directly (not under sbatch).
ENGINE_ARG="${3:-}"
# 4th arg: thinking mode, POSITIONAL for the same reason the model is. --export=NONE drops an
# exported E5_ENABLE_THINKING, so `E5_ENABLE_THINKING=0 sbatch ...` is silently ignored and a
# thinking-OFF run would quietly come back thinking-ON. Only meaningful for models whose template
# honours the flag -- Qwen3. R1-distill and GLM-Z1 emit `<think>` unconditionally and ignore it.
THINK_ARG="${4:-}"
# `think` exports 1 rather than doing nothing: the flag is also what stamps the OUTPUT TAG, and
# without it both Qwen3 runs write promptctl_*_Qwen3-8B.csv and clobber each other.
case "${THINK_ARG:-}" in
  "")       ;;
  think)    export E5_ENABLE_THINKING=1 ;;
  nothink)  export E5_ENABLE_THINKING=0 ;;
  *) echo "ERROR: thinking '$THINK_ARG' unknown (want think|nothink)" >&2; exit 2 ;;
esac
case "${ENGINE_ARG:-}" in
  ""|hf|vllm) ;;
  *) echo "ERROR: engine '$ENGINE_ARG' unknown (want hf|vllm)" >&2; exit 2 ;;
esac

# --export=NONE gives a clean env, so no stale E5_*/E7_*/E8_* export from the login shell can
# leak in (the E5_TROUGH class of bug). Everything needed is re-established below.
REPO="${SLURM_SUBMIT_DIR:?SLURM_SUBMIT_DIR unset — submit with sbatch, from the repo root}"
[[ -f "$REPO/scripts/prajna/prajna_env.sh" ]] || {
  echo "ERROR: $REPO does not look like the LRD repo root — sbatch from the repo root." >&2; exit 2; }
export LRD_REPO="$REPO"
# The model MUST arrive as a positional argument, not an env var: this job runs --export=NONE, so
# an LRD_MODEL exported by the submitting shell is dropped and prajna_env.sh would silently fall
# back to its default model. Setting it here, before sourcing, makes prajna_env's ${LRD_MODEL:-...}
# pick it up (and derive LRD_TAG from it).
[[ -n "$MODEL_ARG" ]] && export LRD_MODEL="$MODEL_ARG"
# shellcheck disable=SC1091
source "$REPO/scripts/prajna/prajna_env.sh"
cd "$REPO"
PY="$REPO/.venv/bin/python"
# vLLM pins an older transformers than the main venv, so it lives in its own conda env -- and
# WHICH env depends on the model: prajna_env.sh sets LRD_VLLM_PY from LRD_TAG, because Qwen3 needs
# vLLM 0.8.5 while everything else stays on the validated 0.7.3. The rationale is there, not here.
# E8_VLLM_PY still overrides, but only if set INSIDE this script -- jobs run --export=NONE, so
# exporting it in your submitting shell does nothing.
VPY="${E8_VLLM_PY:-${E9_VLLM_PY:-$LRD_VLLM_PY}}"
[[ -x "$PY" ]] || { echo "ERROR: $PY missing — run scripts/prajna/setup_prajna.sh first." >&2; exit 1; }

echo "========================================================"
echo "SLURM JOB ${SLURM_JOB_ID:-<not-under-slurm>} | phase=$PHASE | node=$(hostname) | GPU=${CUDA_VISIBLE_DEVICES:-?}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
echo "model=$LRD_MODEL tag=$LRD_TAG n=$LRD_N_SAMPLES repo=$REPO HF_HOME=$HF_HOME"
echo "========================================================"

# Force HF offline for compute (see e7_prajna.sbatch for the full rationale: a MITM'd-but-reachable
# hub makes extract's download path raise an uncaught SSLError, whereas offline raises the
# LocalEntryNotFoundError that IS caught and falls through to extraction). The sync at the end
# explicitly re-enables online.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
"$PY" scripts/prajna/prefetch_prajna.py --check --model "$LRD_MODEL"

# Decode settings shared by every generative phase. Batch/token caps are conservative for a
# 40 GB A100 at 7B/bf16 with a 512-token cap; raise E5_EVAL_MAX_BATCH_TOKENS if nvidia-smi shows
# headroom (on MPS bigger batches backfired via swap — that does not apply here).
export E5_TASKS=mgsm
export E5_EVAL_BATCH="${E5_EVAL_BATCH:-32}"
export E5_EVAL_MAX_BATCH_TOKENS="${E5_EVAL_MAX_BATCH_TOKENS:-16384}"
export HTH_DTYPE="${HTH_DTYPE:-bf16}"     # NB: a no-op on the vLLM path (VllmRunner is bf16 anyway)
# vLLM hygiene. The context-window floor is NOT set here: e8_prompt_control.py sizes
# E5_VLLM_MAX_MODEL_LEN from the actual longest prompt across all three conditions and floors it at
# 8192, because at 4096 vLLM admits an over-long te prompt and returns zero tokens with
# finish_reason="length" — silent empties, not an error.
export VLLM_LOGGING_LEVEL="${VLLM_LOGGING_LEVEL:-WARNING}"
export TOKENIZERS_PARALLELISM=false
export VLLM_WORKER_MULTIPROC_METHOD=spawn

CACHE="$REPO/data/activations/acts_${LRD_TAG}_n${LRD_N_SAMPLES}_stratified-s0.pt"
RESELECT="$REPO/results/E8/lambda_reselect_${LRD_TAG}.csv"

require_cache() {
  [[ -s "$CACHE" ]] || { echo "ERROR: activation cache missing: $CACHE" >&2
    echo "       run the 'extract' phase for this model first." >&2; exit 3; }
  echo "using activation cache $CACHE ($(du -h "$CACHE" | cut -f1))"
}

require_vllm() {
  [[ -x "$VPY" ]] || { echo "ERROR: vLLM interpreter not found: $VPY" >&2
    echo "       set E8_VLLM_PY, or re-submit this phase on HF: '... e8_prajna.sbatch c3 <model> hf'" >&2
    exit 5; }
  "$VPY" -c 'import vllm, torch; print("vllm", vllm.__version__, "| torch", torch.__version__)'
  # C3's import surface under the vLLM env has never been exercised: validate_vllm_vs_hf.py proved
  # scoring/langdetect there, but benchmarks -> datasets.load_dataset under $VPY is only reached by
  # e9_tradeoff_grid.py, which has not run. Fail here in seconds, not an hour into the queue.
  "$VPY" -c 'import sys; sys.path.insert(0, "src"); import datasets, pandas, prompts, benchmarks, scoring, evaluate; print("c3 import surface OK")'
}

not_implemented() {
  echo "ERROR: phase '$1' has no entry point yet — $2" >&2
  echo "       (declared here so the submit chain and walltimes are settled; see" >&2
  echo "        docs/workshop_proposal_and_plan.md §4 for the spec.)" >&2
  exit 4
}

rc=0
case "$PHASE" in
  extract)
    "$PY" scripts/e5_scaleout.py --extract-only --models "$LRD_MODEL" \
          --n-samples "$LRD_N_SAMPLES" --batch-size 128 || rc=$?
    ;;

  c3)
    # No cache, no subspace, no hooks. vLLM by default; every arm is unhooked, so run_eval's
    # hooks-without-spec guard is moot and there is no intervention-fidelity risk on that path.
    #
    # THE RUN'S SHAPE IS SET HERE, NOT BY THE SUBMITTING SHELL. --export=NONE drops every PC_*
    # you export before sbatch, exactly like LRD_MODEL. Edit these five lines to change the run.
    #
    #   PC_SPLIT=all      all 250 MGSM problems, not the frozen 125. The dev/test split protects a
    #                     TUNED hyperparameter; C3 tunes nothing (fixed prompts, no search, and its
    #                     exemplars come from the `train` split), so `all` contaminates nothing --
    #                     and it is what E9 scores, which is who these numbers get compared to. The
    #                     frozen half runs ~3 points easier (clean 0.634 vs 0.604).
    #   PC_PIVOTS=en,zh   `en` was specced as the substitution target and is not it: E9 sends
    #                     output to zh at 96-100%, and the 2026-08-24 C3 run's own outputs agree --
    #                     63% of en_cot's off-target responses were Chinese (bn 85%, te 95%,
    #                     th 95%). `en` stays as the CEILING arm (clean en 0.872 vs zh 0.812); the
    #                     zh arms are the mechanism mimic.
    #   PC_NATIVE_CUE=1   adds `{p}_cot_nativecue`: pivot exemplars, NATIVE answer cue. `{p}_cot`
    #                     moves the exemplars AND the cue, and the cue is the last token before
    #                     generation -- the strongest single signal of output language. Cut this
    #                     first if the run needs trimming; it is mechanism, not headline.
    #   PC_MAX_NEW=1024   512 is not enough. At 512 the CLEAN arm truncates 0.784 of `te` and 0.384
    #                     of `bn` (mean 490 / 424 generated tokens), so both languages are
    #                     confounded before any prompt change -- en_cot's headline bn/te gains are
    #                     mostly truncation relief. Keep this equal to E9's cap so the two runs
    #                     share a decode budget.
    #   PC_LANGS=...      the full 11, INCLUDING `en`. Without it the script strips `en` from LANGS
    #                     globally (its lines 127-128), which cuts more than intended: the per-arm
    #                     `lang == p` skip already drops en_cot/en_cot_nativecue/en_question on
    #                     `en` as byte-identical to clean, so the global filter only ADDITIONALLY
    #                     removes clean/en, zh_cot/en, zh_cot_nativecue/en, zh_question/en. Three
    #                     of those four are wanted. clean/en is the English BASELINE -- without it
    #                     C3 borrows "clean en 0.872" from another run at another cap and cannot
    #                     stand on its own numbers. zh_cot/en and zh_cot_nativecue/en are the
    #                     sharpest test of the script-family split (campaign_status, c3): English
    #                     is Latin-script AND the model's strongest language, so it is the one
    #                     cell where "collapse toward the dominant pretraining language" and
    #                     "collapse toward the dominant language of the input's script" predict
    #                     different destinations. Costs 1000 generations (~3 min at 7B rates).
    #
    # 7 conditions: clean + {en,zh} x {cot, cot_nativecue, question}. Each pivot arm skips its own
    # language (there it is byte-identical to clean), so with 11 languages: clean 11*250 = 2750
    # plus six pivot arms at 10*250 = 2500 each -> 71 cells, 17,750 generations. Job 295383 did
    # 16,750 in 47 min on one A100, so budget ~50 min; the 8 h allowance is unchanged. c3 does NOT
    # shard or resume -- a walltime kill costs the whole phase.
    # Verify offline before submitting (model-free, runs anywhere, ~10 s):
    #   PC_DRYRUN=1 PC_SPLIT=all PC_PIVOTS=en,zh PC_NATIVE_CUE=1 \
    #   PC_LANGS=bn,de,en,es,fr,ja,ru,sw,te,th,zh python scripts/e8_prompt_control.py
    # Expect "total: 17750" with "clean: 2750". If clean reads 2500, PC_LANGS did not take.
    export PC_SPLIT=all
    export PC_PIVOTS=en,zh
    export PC_NATIVE_CUE=1
    # 1024 is C3's floor for NON-reasoning models only. A reasoning model must fall through to the
    # registry's 16384: clipping a `<think>` trace makes strip_reasoning return "" and the item
    # scores WRONG, not truncated. Ask the registry rather than hardcoding a model list here.
    IS_REASONING=$("$PY" -c "import sys; sys.path.insert(0, '$REPO/src'); from models import model_spec; print(int(model_spec('$LRD_MODEL').is_reasoning))")
    if [[ "$IS_REASONING" == "0" ]]; then
      export PC_MAX_NEW="${PC_MAX_NEW:-1024}"
      echo "c3: non-reasoning model -> PC_MAX_NEW=$PC_MAX_NEW"
    else
      echo "c3: reasoning model -> cap left to the registry (16384), sampling per model card"
    fi
    export PC_LANGS=bn,de,en,es,fr,ja,ru,sw,te,th,zh
    ENGINE="${ENGINE_ARG:-${E5_ENGINE:-vllm}}"
    if [[ "$ENGINE" == "vllm" ]]; then
      require_vllm
      E5_MODEL="$LRD_MODEL" E5_ENGINE=vllm "$VPY" scripts/e8_prompt_control.py || rc=$?
    else
      E5_MODEL="$LRD_MODEL" E5_ENGINE=hf "$PY" scripts/e8_prompt_control.py || rc=$?
    fi
    ;;

  d1)
    require_cache
    # Shards per (lang, arm, cell) under results/E7/<tag>/lambda_grid/ and skips existing shards,
    # so a walltime kill is resumable by resubmitting this same phase.
    E5_MODEL="$LRD_MODEL" E5_N_SAMPLES="$LRD_N_SAMPLES" \
      LG_LANGS="${LG_LANGS:-de,te,sw,bn,th,ru}" LG_N="${LG_N:-100}" \
      "$PY" scripts/e7_lambda_grid.py || rc=$?
    ;;

  b2)
    require_cache
    [[ -s "$RESELECT" ]] || { echo "ERROR: $RESELECT missing — run scripts/e8_lambda_reselect.py"\
      " (CPU, no GPU) and commit the result before submitting b2." >&2; exit 3; }
    not_implemented b2 "scripts/e8_locked_eval.py is not written yet"
    ;;

  d2)
    require_cache
    not_implemented d2 "scripts/e8_layer_permutation.py is not written yet"
    ;;

  *)
    echo "ERROR: unknown phase '$PHASE'" >&2; exit 2 ;;
esac

# Push artifacts to the HF results repo (the Prajna stand-in for the S3 results bucket). Explicitly
# online. Non-fatal: on an air-gapped compute node, re-run from the login node afterwards.
HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 HF_DATASETS_OFFLINE=0 "$PY" scripts/prajna/hf_sync_results.py \
  || echo "WARN: HF results sync failed (air-gapped node or missing HF_TOKEN) — run hf_sync_results.py from the login node."

echo "phase $PHASE finished rc=$rc"
exit "$rc"
