#!/usr/bin/env bash
# Establish the paper-only Overleaf checkout. Authentication stays in the terminal/Keychain.
# This downloads remote content; it does not copy manuscript files or push changes.
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
checkout_dir="$project_root/.overleaf-sync/project"
project_url="https://git@git.overleaf.com/6aa3b5de4ba96d4bf490a957"

if [[ "${1:-}" == "--help" ]]; then
  printf '%s\n' \
    'Usage: bash scripts/overleaf_connect.sh' \
    'When Git asks for a password, paste your Overleaf Git authentication token.' \
    'The token is saved by macOS Keychain, not in the repository or command history.' \
    'This only connects/downloads. It does not publish or overwrite the manuscript.'
  exit 0
fi

if [[ "$(uname -s)" != "Darwin" ]]; then
  printf '%s\n' 'This connection helper uses macOS Keychain and must run on the Mac.' >&2
  exit 1
fi

mkdir -p "$project_root/.overleaf-sync"
if [[ -e "$checkout_dir" ]]; then
  if [[ ! -d "$checkout_dir/.git" ]] ||
     [[ "$(git -C "$checkout_dir" remote get-url origin)" != "$project_url" ]]; then
    printf '%s\n' 'The checkout directory already exists with a different configuration; nothing changed.' >&2
    exit 1
  fi
  GIT_TERMINAL_PROMPT=1 git -C "$checkout_dir" \
    -c credential.helper= -c credential.helper=osxkeychain fetch origin
else
  GIT_TERMINAL_PROMPT=1 git -c credential.helper= -c credential.helper=osxkeychain \
    clone -- "$project_url" "$checkout_dir"
fi

printf '\n%s\n' \
  'Overleaf authentication succeeded and the paper-only checkout is ready.' \
  'Next: compare the Overleaf files with the local paper before merging or publishing.'
