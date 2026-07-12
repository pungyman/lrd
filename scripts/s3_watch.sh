#!/usr/bin/env bash
# Continuously sync the run's live artifacts to S3 so progress is readable off-box.
#
# Syncs results/ (progress logs, searchlogs, CSVs, scaleout_logs, DIGEST.md), figs/, and the
# executed notebooks (the --inplace .ipynb are the run record). data/activations/ is deliberately
# NOT synced here: the driver's --s3-uri hook owns that one-shot upload (a 33–49 GB .pt is written
# in place during extraction, so a periodic sync would ship partial files and re-check huge
# objects every pass). Never uses --delete.
#
# Run it decoupled from the driver (own tmux window) so the last logs still upload if the driver
# crashes:
#   LRD_S3_URI=s3://<bucket>/lrd/<run-id> scripts/s3_watch.sh [interval_seconds=300]
set -u
URI="${LRD_S3_URI:?set LRD_S3_URI, e.g. s3://my-bucket/lrd/h100-2026-07-11}"
INTERVAL="${1:-300}"
cd "$(dirname "$0")/.."
echo "syncing results/ figs/ notebooks/*.ipynb -> $URI every ${INTERVAL}s"
while true; do
  aws s3 sync results/   "$URI/results/"   --only-show-errors
  aws s3 sync figs/      "$URI/figs/"      --only-show-errors
  aws s3 sync notebooks/ "$URI/notebooks/" --only-show-errors --exclude '*' --include '*.ipynb'
  echo "$(date -u '+%F %T') synced -> $URI"
  sleep "$INTERVAL"
done
