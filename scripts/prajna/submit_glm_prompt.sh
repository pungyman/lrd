#!/bin/bash
# Fan one GLM prompt phase across several GPUs by splitting the language set.
#
# Per-shard seeds are shard_seed(seed, cond, lang, start) and do not depend on which other
# languages share the job, so a language-split run is seed-identical to one undivided run.
# Each split needs its own label: exclusive_run holds a non-blocking flock on the shard
# directory and the resume manifest fingerprints that split's prompt set.
#
# Reassemble with scripts/glm_merge_shards.py, then recompute agg/paired/joint through
# e8_prompt_control.py with PC_FROM_ITEMS so the statistics come from the same tail the
# single-job path uses.
#
#   DRYRUN=1 scripts/prajna/submit_glm_prompt.sh prompt 0 vllm glm-v1v
# DEPEND=<jobid> gates every split on afterok of the engine smoke, so the fan-out
# starts the instant the gate passes and aborts as a body if it fails.
#
# Partitions are ordered by decode speed, which is memory-bandwidth bound:
# dgx A100-SXM4-80GB ~2039 GB/s  >  l40 L40S ~864 GB/s  >  a40 A40 ~696 GB/s.
set -euo pipefail
PHASE="${1:-prompt}"
SEED="${2:-0}"
ENGINE="${3:-vllm}"
BASE="${4:-glm-v1v}"
CHUNK="${5:-250}"
GLM_PY="${GLM_PY:-$PWD/.venv-glm/bin/python}"
[[ -x "$GLM_PY" ]] || { echo "no interpreter at $GLM_PY"; exit 2; }
[[ -d .git ]] || { echo 'submit from the repository root'; exit 2; }

# split:languages:partition — heavy-output languages (bn, te) get the A100s, and the
# pivots ride with sw so no split is left tiny.
SPLITS=(
  "g1:de,es:l40"
  "g2:fr,ja:l40"
  "g3:ru,th:l40"
  "g4:bn:dgx"
  "g5:te:dgx"
  "g6:sw,en,zh:a40"
)
for entry in "${SPLITS[@]}"; do
  grp="${entry%%:*}"
  rest="${entry#*:}"
  langs="${rest%%:*}"
  part="${rest##*:}"
  label="${BASE}-${grp}"
  case "$part" in
    dgx) extra="--partition=dgx --qos=dgx --exclude=cn11-dgx" ;;
    l40) extra="--partition=l40 --qos=l40" ;;
    a40) extra="--partition=a40 --qos=a40" ;;
    *) echo "unknown partition $part"; exit 2 ;;
  esac
  dep=""
  [[ -n "${DEPEND:-}" ]] && dep="--dependency=afterok:${DEPEND}"
  cmd=(sbatch --parsable --job-name="lrd-glm-${PHASE}-${grp}"
       --gres=gpu:1 --time=24:00:00 --cpus-per-task=8 --mem=64G $extra $dep
       scripts/prajna/glm_campaign.sbatch "$PHASE" "$GLM_PY" "$SEED" "$ENGINE" "$label" "$langs" "$CHUNK")
  if [[ -n "${DRYRUN:-}" ]]; then
    printf '%s\n' "${cmd[*]}"
  else
    jid=$("${cmd[@]}")
    printf '%-28s %-12s %-5s langs=%-12s label=%s\n' "$jid" "lrd-glm-${PHASE}-${grp}" "$part" "$langs" "$label"
  fi
done
