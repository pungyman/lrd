#!/usr/bin/env bash
# E7 end-to-end run on a SINGLE GPU, one model after another. Pulls the banked n=7500 activation
# caches from S3, sets the E7 environment, and drives scripts/e5_scaleout.py per model (or a whole
# tier), which chains P0→P1→P3→P4 (smoke_model.py G0/arch preflight — a FAIL stops that model,
# --no-smoke skips — then trough → nb06/07/08/09 → e6 operators×DiffPCA; the E6 screen/P2 is
# opt-in via --with-screen). Artifacts are model-stamped.
#
# HARDWARE-GENERIC: the eval batch is sized from the DETECTED VRAM (see §0 below), so this drives a
# 96 GB GB202, a 48 GB L40S, or a 24 GB A10G without a flag. On a MULTI-GPU box use
# scripts/run_e7_multigpu.sh instead — it runs one model per GPU under a RAM budget, and is far
# faster than this sequential loop.
#
# NOT RESUMABLE. There is no skip-if-exists logic anywhere in the chain: re-invoking RE-RUNS every
# phase for the models you pass. Only the S3 sync and the model-stamped artifact filenames are
# idempotent. Re-run a failed model BY NAME, not the whole tier.
#
# The five E7 departures are baked in here (see docs/experiments/E7_diffpca_x_operator.md +
# docs/experiments/E7_pre_execution_qna.md):
#   #1 this wrapper;  #2 full n=7500 MATH corpus (E5_N_SAMPLES);  #3 unified retuned rank sweep (nb08,
#   E7_RANK_SEARCH/E7_RANK_GRID);  #4 raw-DiffPCA crosses (e6_phase2_behavioral.py, automatic);
#   #5 dose dropped from the headline (E6_LADDER_K=1);  #6 full logging (already on).
#
# Usage:
#   scripts/run_e7_singlecard.sh --tier non-thinking              # the 7 non-reasoning models (cheap validate)
#   scripts/run_e7_singlecard.sh --tier reasoning                 # the 6 reasoning models (thinking-ON, 16384 cap)
#   scripts/run_e7_singlecard.sh --tier all                       # the whole 13-model ladder, sequentially
#   scripts/run_e7_singlecard.sh --pull-only --tier non-thinking  # stage + VERIFY caches, then exit (idempotent)
#   scripts/run_e7_singlecard.sh Qwen/Qwen2.5-7B-Instruct         # one model (flagship first run)
#   scripts/run_e7_singlecard.sh --no-pull --tier all             # skip the S3 pull (caches already local)
#   E5_TASKS=mgsm,mmlu,xwinograd scripts/run_e7_singlecard.sh --tier non-thinking   # full 3-benchmark set
# Env overrides: S3_ACTS_URI, EVAL_BATCH / EVAL_MAX_TOKENS (override the VRAM-derived defaults),
#   E5_TASKS (DEFAULT mgsm — the E7 MGSM-only mode; a comma-separated subset of mgsm,mmlu,xwinograd
#   overrides, resolved in src/benchmarks.py so it narrows nb06/nb07/nb08 AND e6_phase2 together),
#   E7_RANK_SEARCH (default coordinate), E7_RANK_GRID,
#   E7_RANK_GRID_REASONING, E5_N_DEV_GEN, E6_LADDER_K (export =4 to re-enable the dose ladder),
#   E7_SWEEP_LANGS (nb08 §6 Fig-3/Fig-4 strength+layer sweeps: comma list trims the langs,
#   "none" skips both — the ~44k-generations/model cost knob; default = all eval langs),
#   E7_RANK_INVEST / E7_RANK_INVEST_TOPK (nb08 §4a′: optuna investment at ranks whose DEV acc beats
#   r=10 on the coordinate curve — =0 disables, TOPK default 3 bounds the per-group spend),
#   E7_ESCALATE / E6_ESCALATE (boundary-triggered one-sided λ-window widening in nb08 / e6_phase2;
#   default 1 — a dose-ceiling-pinned argmax earns a wider window instead of being reported as-is).
# Tuning is PER-LANGUAGE by default (2026-07-18: each of the 11 langs gets its own λ*/bands per
#   arm); pass `--pool-dev low` (through to e5_scaleout) to pool bn/sw/te/th into one tune-group
#   instead (~-270k generations/model, shared schedule, less dev noise, group-average bias).
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
PY="$REPO/.venv/bin/python"
ACTS_DIR="$REPO/data/activations"
S3_ACTS_URI="${S3_ACTS_URI:-s3://echome-tts-project/LRD/h100-2026-07-11/activations}"
N_SAMPLES=7500

# $REPO-anchored (usage() runs after the `cd "$REPO"` above, so a relative invocation path would no
# longer resolve), and pattern-addressed rather than line-numbered so the block survives edits above it.
usage() { sed -n '/^# Usage:/,/^set -euo/p' "$REPO/scripts/run_e7_singlecard.sh" | sed '$d' >&2; exit 2; }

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
                                                          # TIER would stay empty and the wrapper would
                                                          # pull/gate the FULL 13-model cache set
                 [[ -n "$TIER" ]] || { echo "ERROR: --tier= needs a value (non-thinking|reasoning|all)" >&2; exit 2; }
                 shift ;;
    # --models feeds the wrapper's OWN model list (it drives the S3 pull + cache gate), so it must
    # NOT fall through to PASS: a bare passthrough `--models` (its value stranded in MODELS) makes
    # argparse last-occurrence-win an EMPTY --models and silently run the whole --tier all ladder.
    # Zero ids must fail LOUDLY — an empty $MODEL_LIST shell var would otherwise silently dispatch
    # the default (largest) ladder.
    --models|--models=*)
                 _nm=${#MODELS[@]}
                 if [[ "$1" == *=* && -n "${1#*=}" ]]; then MODELS+=("${1#*=}"); fi
                 shift
                 while [[ $# -gt 0 && "$1" != -* ]]; do MODELS+=("$1"); shift; done
                 [[ ${#MODELS[@]} -gt "$_nm" ]] || { echo "ERROR: --models needs at least one model id" >&2; exit 2; } ;;
    # multi-value (nargs="*") e5_scaleout flags: consume EVERY following non-flag token. argparse
    # does NOT split commas, so the old "--flag=a,b" advice fed a single bogus comma-joined value
    # (--notebooks: FileNotFoundError mid-model; --e4-models: gate silently skipped).
    --notebooks|--e4-models)
                 PASS+=("$1"); shift
                 while [[ $# -gt 0 && "$1" != -* ]]; do PASS+=("$1"); shift; done ;;
    # value-taking e5_scaleout flags: consume the following token too, so the SPACE form works.
    # Without this the value (e.g. the `0.01` of `--mde 0.01`) falls to the `*)` arm and becomes a
    # bogus model id, silently discarding --tier.
    # (list mirrors every single-value flag in e5_scaleout.py's argparse — keep in sync with
    #  run_e7_multigpu.sh's copy.)
    --n-samples|--batch-size|--eval-batch-size|--eval-max-batch-tokens|--n-dev-gen|--n-trials|--pool-dev|--search|--mde|--timeout|--s3-uri)
                 [[ $# -ge 2 ]] || { echo "ERROR: $1 needs a value" >&2; exit 2; }
                 # keep the wrapper's own n in lockstep: the S3 pull, the presence gate, and the
                 # E5_N_SAMPLES export all derive from N_SAMPLES — a diverging passthrough would pass
                 # the n7500 gate and then silently re-extract every cache at the other n.
                 if [[ "$1" == "--n-samples" ]]; then N_SAMPLES="$2"; fi
                 PASS+=("$1" "$2"); shift 2 ;;
    --n-samples=*)                                        # equals form must sync N_SAMPLES too
                 N_SAMPLES="${1#*=}"; PASS+=("$1"); shift ;;
    -*)          PASS+=("$1"); shift ;;                   # boolean / already =value flag
    *)           MODELS+=("$1"); shift ;;                 # bare HF ids -> one --models id1 id2 ...
  esac
done

[[ -x "$PY" ]] || { echo "ERROR: $PY not found — create the venv first." >&2; exit 1; }
mkdir -p "$ACTS_DIR"

if [[ ${#MODELS[@]} -gt 0 && -n "$TIER" ]]; then
  echo "ERROR: got both --tier '$TIER' and model id(s) '${MODELS[*]}'. Models would silently win and" >&2
  echo "       --tier be discarded — usually a mis-parsed flag value. Pass one or the other." >&2
  exit 2
fi

# ---- resolve the ladder tags THIS run needs, so a non-thinking run doesn't pull the reasoning
#      caches (e.g. the 81 GB 14B). A mistyped tier MUST fail loudly: the old
#      `TIERS.get(a[1], LADDER_13)` silently expanded a typo to the WHOLE 13-model ladder — a ~500 GB
#      pull, and the reasoning models dispatched to a card that may not hold them.
#      (while-read, not `mapfile`, for bash-3.2 portability. Keep the heredoc below free of lone
#       APOSTROPHES: bash 3.2 scans `< <(...)` for the closing paren without honouring the quoted
#       heredoc delimiter, so one unbalanced ' eats the `)` and the script dies at runtime with
#       "bad substitution" — which `bash -n` does NOT catch. Prose belongs out here, not in there.)
if   [[ ${#MODELS[@]} -gt 0 ]]; then TAG_SRC=("${MODELS[@]}")
elif [[ -n "$TIER" ]];         then TAG_SRC=(--tier "$TIER")
else                                TAG_SRC=(--tier all); fi
TARGET_TAGS=()
while IFS= read -r _t; do TARGET_TAGS+=("$_t"); done < <("$PY" - "${TAG_SRC[@]}" <<'PY'
import sys
sys.path.insert(0, "src")
from models import TIERS, LADDER_13
a = sys.argv[1:]
if a and a[0] == "--tier":
    if a[1] not in TIERS:
        sys.exit(f"ERROR: unknown tier {a[1]!r} — pick one of: {', '.join(sorted(TIERS))}")
    ids = list(TIERS[a[1]])
else:
    ids = a or list(LADDER_13)
for m in ids:
    print(m.split("/")[-1])
PY
)
[[ ${#TARGET_TAGS[@]} -gt 0 ]] || { echo "ERROR: could not resolve target model tags." >&2; exit 1; }
echo "== target models (${#TARGET_TAGS[@]}): ${TARGET_TAGS[*]} =="

SCALEOUT_ARGS=()
if   [[ ${#MODELS[@]} -gt 0 ]]; then SCALEOUT_ARGS+=(--models "${MODELS[@]}")   # explicit models override --tier
elif [[ -n "$TIER" ]];         then SCALEOUT_ARGS+=(--tier "$TIER")
else                                SCALEOUT_ARGS+=(--tier all); fi             # default: the whole ladder

# ---- 0) eval batch sizing from the DETECTED card -------------------------------------------------
# e5_scaleout's argparse defaults (64 / 32768) are sized for an 80-95 GB card and OOM anything
# smaller — the reason this driver used to carry a "do not use it on a 24 GB box" warning. Size from
# the actual VRAM instead. Appended BEFORE "${PASS[@]}", so an explicit --eval-batch-size /
# --eval-max-batch-tokens on the command line still wins (argparse: last occurrence wins).
# `|| true` is load-bearing: `set -o pipefail` is on, so on a box with no nvidia-smi the pipeline
# returns 127, the assignment inherits it, and `set -e` kills the driver right here — which would
# break `--pull-only` on a CPU-only staging box (the one place you WANT to run without a GPU).
# Empty -> 0 -> the conservative 16/4096 branch, which is also the right answer for an unknown card.
VRAM_MB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ' || true)"
VRAM_MB="${VRAM_MB:-0}"
# nvidia-smi error text lands on STDOUT ("No devices were found" / NVML init failures) — a
# non-numeric VRAM_MB reaches `-ge` as a variable NAME and set -u makes that a fatal shell error.
[[ "$VRAM_MB" =~ ^[0-9]+$ ]] || VRAM_MB=0
if   [[ "$VRAM_MB" -ge 80000 ]]; then _EB=64; _ET=32768   # H100 / GB202 (80-96 GB)
elif [[ "$VRAM_MB" -ge 40000 ]]; then _EB=32; _ET=16384   # L40S / A100-40 (40-48 GB)
else                                  _EB=16; _ET=4096    # A10G / L4 (24 GB) — also the safe unknown
fi
EVAL_BATCH="${EVAL_BATCH:-$_EB}"; EVAL_MAX_TOKENS="${EVAL_MAX_TOKENS:-$_ET}"
SCALEOUT_ARGS+=(--eval-batch-size "$EVAL_BATCH" --eval-max-batch-tokens "$EVAL_MAX_TOKENS")
SCALEOUT_ARGS+=(${PASS[@]+"${PASS[@]}"})                # guard empty-array expansion under `set -u`

# ---- 1) pull ONLY the caches this run needs from S3 (NOT sync_acts.py — the HF repo only has n512)
if [[ "$PULL" -eq 1 ]]; then
  command -v aws >/dev/null || { echo "ERROR: aws CLI not found; use --no-pull if caches are local." >&2; exit 1; }
  # The sidecar is `<stem>.meta.json`: acts_meta_path() is acts_cache_path().with_suffix(".meta.json"),
  # which REPLACES the .pt. An `<stem>.pt.meta.json` include matches nothing, so the pull would ship
  # tensors with no metadata and load_acts_meta() would FileNotFoundError on every model.
  # `sync`, not `cp --recursive`: cp has no skip-if-present, so re-invoking re-downloads every byte
  # and an interrupted pull restarts from zero.
  INCLUDES=()
  for _tag in "${TARGET_TAGS[@]}"; do
    INCLUDES+=(--include "acts_${_tag}_n${N_SAMPLES}_stratified-s0.pt"
               --include "acts_${_tag}_n${N_SAMPLES}_stratified-s0.meta.json")
  done
  echo "== syncing ${#TARGET_TAGS[@]} cache(s) from ${S3_ACTS_URI} -> ${ACTS_DIR} =="
  aws s3 sync "$S3_ACTS_URI/" "$ACTS_DIR/" --exclude "*" "${INCLUDES[@]}"
fi

# ---- 2) cache-presence report (a MISSING cache does NOT skip work — it re-extracts) ---------------
echo "== cache presence (n=${N_SAMPLES}) =="
"$PY" - "$ACTS_DIR" "$N_SAMPLES" "${TARGET_TAGS[@]}" <<'PY'
import sys, pathlib
acts_dir, n, tags = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3:]
missing = []
for tag in tags:
    pt = acts_dir / f"acts_{tag}_n{n}_stratified-s0.pt"
    meta = pt.with_suffix(".meta.json")          # mirrors extract.acts_meta_path (.pt -> .meta.json)
    ok = pt.exists() and meta.exists()
    size = f"{pt.stat().st_size / 1e9:6.1f} GB" if pt.exists() else "   absent"
    print(f"  [{'OK ' if ok else 'MISS'}] {tag:28s} {size}{'' if meta.exists() else '  (sidecar MISSING)'}")
    if not ok:
        missing.append(tag)
if missing:
    sys.exit(f"ERROR: {len(missing)} cache(s) incomplete: {', '.join(missing)}\n"
             f"  A missing cache does NOT skip work — the phases call load_or_extract_acts(), which\n"
             f"  falls through to a fresh EXTRACTION on a miss despite --skip-extract. Fix the pull\n"
             f"  (re-run --pull-only; sync is resumable), then re-run.")
PY

if [[ "$PULL_ONLY" -eq 1 ]]; then
  echo "== --pull-only: caches staged + verified, exiting before dispatch =="
  exit 0
fi

# ---- 3) E7 environment. Decode-hygiene vars are UNSET so per-model spec.is_reasoning resolves
#         thinking-ON + the 16384 cap (e5_scaleout re-derives them from the registry).
#         E5_REASON_MAX_NEW_TOKENS is deliberately NOT unset: e5_scaleout snapshots it as the
#         reasoning-cap speed lever (models.py §6) and re-applies it to reasoning models only —
#         unsetting it here silently ran every reasoning model at the full 16384 cap. E6_LADDER_K
#         default = 1 (dose off) is baked into e5_scaleout's env block; export it here too so a direct
#         read is unambiguous. E5_TASKS DEFAULTS to mgsm (2026-07-18 — the E7 protocol is MGSM-only;
#         every headline reads MGSM and the 3-benchmark set was a silent 2-3x cost + the historical
#         §4a crash mode): a caller's export/prefix still overrides, and src/benchmarks.py resolves
#         it once for every phase. Full set: E5_TASKS=mgsm,mmlu,xwinograd.
export E5_TASKS="${E5_TASKS:-mgsm}"
unset E5_ENABLE_THINKING E5_MAX_NEW_TOKENS 2>/dev/null || true
if [[ -n "${E5_TROUGH:-}" ]]; then
  echo "WARNING: inherited E5_TROUGH=${E5_TROUGH} — it OUTRANKS every model's fresh trough" >&2
  echo "         measurement (precedence: E5_TROUGH > E5_TROUGH_JSON) and applies ONE global layer" >&2
  echo "         index to every model. unset it unless that is deliberate." >&2
fi
export E5_N_SAMPLES="$N_SAMPLES"
export E6_LADDER_K="${E6_LADDER_K:-1}"
export E7_RANK_SEARCH="${E7_RANK_SEARCH:-coordinate}"
export MPLBACKEND=Agg
export TOKENIZERS_PARALLELISM=false

echo "== e5_scaleout: ${SCALEOUT_ARGS[*]} | n=${N_SAMPLES} | VRAM ${VRAM_MB}MB -> eval ${EVAL_BATCH}/${EVAL_MAX_TOKENS}" \
     "| E6_LADDER_K=${E6_LADDER_K} | E7_RANK_SEARCH=${E7_RANK_SEARCH} | tasks=${E5_TASKS:-all} =="
exec "$PY" scripts/e5_scaleout.py --skip-extract --n-samples "$N_SAMPLES" "${SCALEOUT_ARGS[@]}"
