#!/usr/bin/env bash
# E7 end-to-end run on a single GB202 (96 GB VRAM). Pulls the banked n=7500 activation caches from
# S3, sets the E7 environment, and drives scripts/e5_scaleout.py per model (or a whole tier), which
# chains P1→P3→P4 (trough → nb06/07/08/09 → e6 operators×DiffPCA; P0 is a manual preflight and the E6
# screen/P2 is opt-in via --with-screen). Artifacts are model-stamped and the
# run is resumable — re-invoking skips completed work.
#
# The five E7 departures are baked in here (see docs/experiments/E7_diffpca_x_operator.md +
# docs/experiments/E7_pre_execution_qna.md):
#   #1 this wrapper;  #2 full n=7500 MATH corpus (E5_N_SAMPLES);  #3 unified retuned rank sweep (nb08,
#   E7_RANK_SEARCH/E7_RANK_GRID);  #4 raw-DiffPCA crosses (e6_phase2_behavioral.py, automatic);
#   #5 dose dropped from the headline (E6_LADDER_K=1);  #6 full logging (already on).
#
# Usage:
#   scripts/run_e7_gb202.sh --tier all                 # the whole 13-model ladder, sequentially
#   scripts/run_e7_gb202.sh --tier non-thinking        # the 7 non-reasoning models first (cheap validate)
#   scripts/run_e7_gb202.sh --tier reasoning           # the 6 reasoning models (thinking-ON, 16384 cap)
#   scripts/run_e7_gb202.sh Qwen/Qwen2.5-7B-Instruct   # one model (flagship first run)
#   scripts/run_e7_gb202.sh --no-pull --tier all       # skip the S3 pull (caches already local)
# Env overrides (optional): S3_ACTS_URI, E7_RANK_SEARCH (default coordinate), E7_RANK_GRID,
#   E7_RANK_GRID_REASONING, E5_N_DEV_GEN (shrinks the per-rank dev λ-search on the reasoning tier),
#   E6_LADDER_K (export =4 to re-enable the dose ladder as a supplement).
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
PY="$REPO/.venv/bin/python"
ACTS_DIR="$REPO/data/activations"
S3_ACTS_URI="${S3_ACTS_URI:-s3://echome-tts-project/LRD/h100-2026-07-11/activations}"
N_SAMPLES=7500

PULL=1
TIER=""
MODELS=()
PASS=()                                                 # any other e5_scaleout flag, passed through
while [[ $# -gt 0 ]]; do
  case "$1" in
    --no-pull) PULL=0; shift ;;
    --tier)    TIER="$2"; shift 2 ;;
    # value-taking e5_scaleout flags: consume the following token too (so the space form works, not
    # just --flag=value). Boolean flags (--subset, --skip-extract, ...) fall through to the -* arm.
    --n-samples|--batch-size|--eval-batch-size|--eval-max-batch-tokens|--n-dev-gen|--n-trials|--pool-dev|--search|--s3-uri)
               PASS+=("$1" "$2"); shift 2 ;;
    -*)        PASS+=("$1"); shift ;;                   # boolean / already =value flag
    *)         MODELS+=("$1"); shift ;;                 # bare HF ids -> one --models id1 id2 ...
  esac
done
SCALEOUT_ARGS=()
if [[ ${#MODELS[@]} -gt 0 ]]; then
  SCALEOUT_ARGS+=(--models "${MODELS[@]}")              # explicit models override --tier
elif [[ -n "$TIER" ]]; then
  SCALEOUT_ARGS+=(--tier "$TIER")
else
  SCALEOUT_ARGS+=(--tier all)                           # default: the whole 13-model ladder
fi
SCALEOUT_ARGS+=(${PASS[@]+"${PASS[@]}"})                # guard empty-array expansion under `set -u`

[[ -x "$PY" ]] || { echo "ERROR: $PY not found — create the venv first." >&2; exit 1; }
mkdir -p "$ACTS_DIR"

# Resolve the ladder tags THIS run needs, so a non-thinking run doesn't pull the reasoning caches
# (e.g. the 81 GB 14B). MODELS override --tier; default is the whole ladder. (while-read, not
# `mapfile`, for bash-3.2 portability.)
if   [[ ${#MODELS[@]} -gt 0 ]]; then TAG_SRC=("${MODELS[@]}")
elif [[ -n "$TIER" ]];         then TAG_SRC=(--tier "$TIER")
else                                TAG_SRC=(--tier all); fi
TARGET_TAGS=()
while IFS= read -r _t; do TARGET_TAGS+=("$_t"); done < <("$PY" - "${TAG_SRC[@]}" <<'PY'
import sys
sys.path.insert(0, "src")
from models import TIERS, LADDER_13
a = sys.argv[1:]
ids = list(TIERS.get(a[1], LADDER_13)) if (a and a[0] == "--tier") else (a or list(LADDER_13))
for m in ids:
    print(m.split("/")[-1])
PY
)
[[ ${#TARGET_TAGS[@]} -gt 0 ]] || { echo "ERROR: could not resolve target model tags." >&2; exit 1; }
echo "== target models (${#TARGET_TAGS[@]}): ${TARGET_TAGS[*]} =="

# 1) Pull ONLY the caches this run needs from S3 (NOT sync_acts.py — the HF repo only has n512).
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

# 2) Cache-presence report for the target tags (a MISSING cache silently triggers GPU re-extraction).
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
    print(f"WARNING: {len(missing)} cache(s) incomplete — those models will RE-EXTRACT rather than "
          f"skip work (e6_phase01 extracts on CPU — effectively a hang): {', '.join(missing)}")
PY

# 3) E7 environment. Decode-hygiene vars are UNSET so per-model spec.is_reasoning resolves thinking-ON
#    + the 16384 cap (e5_scaleout re-derives them from the registry). E6_LADDER_K default = 1 (dose off)
#    is baked into e5_scaleout's env block; export it here too so a direct read is unambiguous.
unset E5_ENABLE_THINKING E5_MAX_NEW_TOKENS E5_REASON_MAX_NEW_TOKENS 2>/dev/null || true
export E5_N_SAMPLES="$N_SAMPLES"
export E6_LADDER_K="${E6_LADDER_K:-1}"
export E7_RANK_SEARCH="${E7_RANK_SEARCH:-coordinate}"
export MPLBACKEND=Agg
export TOKENIZERS_PARALLELISM=false

echo "== e5_scaleout: ${SCALEOUT_ARGS[*]} | n=${N_SAMPLES} | E6_LADDER_K=${E6_LADDER_K} | E7_RANK_SEARCH=${E7_RANK_SEARCH} =="
exec "$PY" scripts/e5_scaleout.py --skip-extract --n-samples "$N_SAMPLES" "${SCALEOUT_ARGS[@]}"
