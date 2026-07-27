#!/usr/bin/env bash
# Emit one MILESTONE line as each stage of a model's E5+E6 chain lands (blocking watch).
#
# Markers are EXISTENCE-based: on a re-run of an already-completed model they all fire
# immediately. Intended for a fresh chain (tail this from tmux, or run it in the background and
# relay each line).
#
#   scripts/run_milestones.sh [MODEL_TAG=Qwen2.5-7B-Instruct] [N=7500]
set -u
TAG="${1:-Qwen2.5-7B-Instruct}"
N="${2:-7500}"
cd "$(dirname "$0")/.."
w() { # w <label> <test-command...>
  local label="$1"; shift
  until "$@" >/dev/null 2>&1; do sleep 60; done
  echo "$(date -u '+%F %T') MILESTONE $label"
}
have_lines() { [ -f "$1" ] && [ "$(wc -l < "$1")" -ge "$2" ]; }

w "M1 cache extracted ($TAG n$N)" test -f "data/activations/acts_${TAG}_n${N}_stratified-s0.meta.json"
w "M2 trough measured -> results/shared/trough_${TAG}.json" test -f "results/shared/trough_${TAG}.json"
cat "results/shared/trough_${TAG}.json" 2>/dev/null
w "M3 first accuracies streaming (E5_phase1_progress_${TAG}.log)" have_lines "results/E5/${TAG}/E5_phase1_progress_${TAG}.log" 2
w "M4 nb06 clean baselines -> E5_phase1_clean_agg_${TAG}.csv" test -f "results/E5/${TAG}/E5_phase1_clean_agg_${TAG}.csv"
w "M5 nb07 alg1 replication (tuned vs paperfixed) -> E5_phase2_alg1_agg_${TAG}.csv" test -f "results/E5/${TAG}/E5_phase2_alg1_agg_${TAG}.csv"
w "M6 HEADLINE-1 diffpca paired -> E5_phase3_diffpca_paired_${TAG}.csv" test -f "results/E5/${TAG}/E5_phase3_diffpca_paired_${TAG}.csv"
w "M7 HEADLINE-2 E6 arms+shrink -> E6_phase2_paired_${TAG}.csv" test -f "results/E6/${TAG}/E6_phase2_paired_${TAG}.csv"
echo "$(date -u '+%F %T') all milestones fired for $TAG"
