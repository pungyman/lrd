#!/usr/bin/env bash
# LRD session status — run this FIRST in a new session (see CLAUDE.md).
#
# Sessions on Prajna end abruptly when the login drops, so every new session has to answer the
# same question: what is running, what finished, did it work, and what is on disk now. That is
# all DERIVED state — reconstructing it by hand costs a dozen commands and gets it subtly wrong.
# This does it in one, and it is read-only: it submits nothing and cancels nothing.
#
# State that is NOT derivable — which campaign is live, what is blocked, what was decided — lives
# in docs/experiments/campaign_status.md. Read that too; this script points at it at the end.
#
#   scripts/status.sh            # everything
#   scripts/status.sh -n 20      # look further back through slurm_logs
#
# Deliberately no `set -e`: on a half-broken box every section should still try. The shared FS is
# intermittently slow, so a section that stalls for a minute is the filesystem, not a hang.
set -uo pipefail

NLOGS=12
case "${1:-}" in
  -n) NLOGS="${2:-12}" ;;
  -h|--help) sed -n '2,18p' "$0"; exit 0 ;;
esac

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO" || exit 1

bold() { printf '\n\033[1m%s\033[0m\n' "$*"; }
dim()  { printf '\033[2m%s\033[0m\n' "$*"; }

# ---------------------------------------------------------------- where am I
bold "── WHERE ────────────────────────────────────────────────────────────"
printf '%-10s %s\n' "host"   "$(hostname)"
printf '%-10s %s\n' "repo"   "$REPO"
printf '%-10s %s\n' "branch" "$(git branch --show-current 2>/dev/null || echo '?')"
printf '%-10s %s\n' "HEAD"   "$(git log -1 --format='%h %s' 2>/dev/null | cut -c1-72)"
dirty=$(git status --porcelain 2>/dev/null | wc -l)
staged=$(git diff --cached --name-only 2>/dev/null | wc -l)
printf '%-10s %s modified/untracked, %s staged\n' "tree" "$dirty" "$staged"
[ "$dirty" -gt 0 ] && dim "           (git status --short  — uncommitted work is normal here; results/ is large)"

# ---------------------------------------------------------------- the queue
bold "── QUEUE ────────────────────────────────────────────────────────────"
if command -v squeue >/dev/null 2>&1; then
  q=$(squeue -u "$USER" -o "%.9i %.22j %.9T %.11M %.11l %.20R" 2>/dev/null)
  if [ "$(echo "$q" | wc -l)" -le 1 ]; then
    echo "  nothing queued or running"
  else
    echo "$q" | sed 's/^/  /'
  fi
else
  echo "  (no squeue on this host — not a cluster node?)"
fi

# ---------------------------------------------------------------- recent jobs
# For each recent .out: is it still in the queue, and if not, how did it end? The sbatch scripts
# all end with `phase <name> finished rc=N`, and gate scripts print `VERDICT: PASS|FAIL`, so those
# two lines carry the answer. Absent both, show the last real line — that is where it stopped.
bold "── RECENT JOBS (newest $NLOGS) ───────────────────────────────────────"
live=$(squeue -u "$USER" -h -o "%i" 2>/dev/null)
shopt -s nullglob
logs=$(ls -1t slurm_logs/*.out 2>/dev/null | head -n "$NLOGS")
if [ -z "$logs" ]; then
  echo "  no slurm_logs/*.out yet"
else
  for out in $logs; do
    base=$(basename "$out" .out)
    jid=${base##*-}
    when=$(stat -c '%y' "$out" 2>/dev/null | cut -c1-16)

    if echo "$live" | grep -qx " *$jid *" 2>/dev/null || echo "$live" | grep -qw "$jid"; then
      state="RUNNING"
    else
      state="ended"
    fi

    rc=$(grep -h 'finished rc=' "$out" 2>/dev/null | tail -1)
    verdict=$(grep -h '^VERDICT:' "$out" 2>/dev/null | tail -1)

    # Errors worth surfacing without opening the .err by hand. The HF-sync ConnectError is
    # expected on every compute node (no internet) and is filtered out as noise.
    err="${out%.out}.err"
    problem=""
    if [ -f "$err" ]; then
      grep -qi 'CANCELLED\|TIME LIMIT' "$err" 2>/dev/null && problem="killed (cancelled/walltime)"
      [ -z "$problem" ] && grep -qi 'OutOfMemoryError\|CUDA out of memory' "$err" 2>/dev/null && problem="CUDA OOM"
      [ -z "$problem" ] && grep -q 'Traceback' "$err" 2>/dev/null \
        && ! grep -q 'hf_sync_results' "$err" 2>/dev/null && problem="traceback in .err"
    fi

    printf '  %-26s %-8s %s\n' "$base" "$state" "$when"
    [ -n "$rc" ]      && printf '      %s\n' "$rc"
    [ -n "$verdict" ] && printf '      %s\n' "$verdict"
    [ -n "$problem" ] && printf '      \033[31m!! %s\033[0m  (%s)\n' "$problem" "$err"
    if [ -z "$rc" ]; then   # still going, or died without the trailer — show where it got to
      last=$(grep -v '^WARNING\|^INFO\|Capturing CUDA graph\|safetensors checkpoint' "$out" 2>/dev/null \
             | grep -v '^\s*$' | tail -1 | cut -c1-96)
      [ -n "$last" ] && printf '      last: %s\n' "$last"
    fi
  done
fi

# ---------------------------------------------------------------- artifacts
# Freshness, not inventory: how many files and how recently touched, per experiment and per model.
bold "── RESULTS ──────────────────────────────────────────────────────────"
for d in results/E*/; do
  [ -d "$d" ] || continue
  n=$(ls -1 "$d" 2>/dev/null | wc -l)
  newest=$(ls -1t "$d" 2>/dev/null | head -1)
  when=$( [ -n "$newest" ] && stat -c '%y' "$d$newest" 2>/dev/null | cut -c1-16 )
  printf '  %-12s %4s entries   %s\n' "${d%/}" "$n" "${when:-—}"
  for m in "$d"*/; do        # one level in: the per-model dirs
    [ -d "$m" ] || continue
    mn=$(ls -1 "$m" 2>/dev/null | wc -l)
    mnew=$(ls -1t "$m" 2>/dev/null | head -1)
    mwhen=$( [ -n "$mnew" ] && stat -c '%y' "$m$mnew" 2>/dev/null | cut -c1-16 )
    printf '      %-24s %4s entries   %-16s  newest: %s\n' \
           "$(basename "$m")" "$mn" "${mwhen:-—}" "${mnew:0:44}"
  done
done

# ---------------------------------------------------------------- caches
# These are frequently SYMLINKS into a sibling worktree (see CLAUDE.md) — an ordinary `ls -la`
# size of ~112 bytes is a link, not a truncated cache. Resolve and size the real file.
bold "── ACTIVATION CACHES ────────────────────────────────────────────────"
found=0
for f in data/activations/*.pt; do
  [ -e "$f" ] || continue
  found=1
  tag=$(basename "$f" | sed 's/^acts_//; s/_n7500_stratified-s0\.pt$//')
  real=$(readlink -f "$f" 2>/dev/null)
  size=$(du -Lh "$f" 2>/dev/null | cut -f1)
  if [ -L "$f" ]; then
    printf '  %-28s %6s  -> %s\n' "$tag" "${size:-?}" "${real/#$HOME/\~}"
  else
    printf '  %-28s %6s  (local)\n' "$tag" "${size:-?}"
  fi
done
[ "$found" -eq 0 ] && echo "  none in data/activations/ — extract phase not run here"
dim "  other worktrees hold more: for d in ~/shaanil/LRD-*; do ls \$d/data/activations/*.pt; done"

# ---------------------------------------------------------------- next
bold "── NEXT ─────────────────────────────────────────────────────────────"
echo "  campaign state, blockers, decisions:  docs/experiments/campaign_status.md"
echo "  orientation + known-wrong claims:     CLAUDE.md"
echo "  push artifacts to HF (login node):    .venv/bin/python scripts/prajna/hf_sync_results.py"
echo
