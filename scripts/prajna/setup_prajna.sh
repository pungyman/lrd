#!/usr/bin/env bash
# One-time LOGIN-NODE setup for the E7 run on Prajna: build the repo venv the drivers expect
# ($REPO/.venv/bin/python), install deps, and prefetch every network artifact so the GPU jobs can
# run offline. Safe to re-run (idempotent: existing venv is reused, prefetch skips what's present).
#
# Usage (from anywhere, after cloning/scp-ing the repo onto the cluster):
#   scripts/prajna/setup_prajna.sh              # setup + prefetch
#   scripts/prajna/setup_prajna.sh --tests      # ... then run the fast (not slow) test suite
#   PYTHON_BIN=/path/to/python3.11 scripts/prajna/setup_prajna.sh   # pin the interpreter
#
# Interpreter resolution: $PYTHON_BIN, else python3.12/python3.11 on PATH, else conda
# (`conda create -p $REPO/.venv python=3.11` — only python comes from conda; every package is
# pip-installed into it, avoiding the conda-forge huggingface_hub that crashed kernels on the H100
# box). Needs internet on the login node (put proxy exports in ~/.lrd_secrets if required).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$HERE/prajna_env.sh"
REPO="$LRD_REPO"
cd "$REPO"
RUN_TESTS=0
[[ "${1:-}" == "--tests" ]] && RUN_TESTS=1

# ---- 1) venv at $REPO/.venv (the exact path run_e7_singlecard.sh hardcodes) ----------------------
PY="$REPO/.venv/bin/python"
if [[ ! -x "$PY" ]]; then
  if [[ -n "${PYTHON_BIN:-}" ]]; then
    "$PYTHON_BIN" -m venv "$REPO/.venv"
  elif command -v python3.12 >/dev/null; then
    python3.12 -m venv "$REPO/.venv"
  elif command -v python3.11 >/dev/null; then
    python3.11 -m venv "$REPO/.venv"
  elif command -v conda >/dev/null; then
    echo "== no python>=3.11 on PATH; creating .venv via conda (python only, packages via pip) =="
    conda create -y -p "$REPO/.venv" python=3.11
  else
    echo "ERROR: need python>=3.11. Either 'conda create -n tmp python=3.11' and re-run with" >&2
    echo "       PYTHON_BIN=\$(conda run -n tmp which python), or ask HPC support / use spack." >&2
    exit 1
  fi
fi
[[ -x "$PY" ]] || { echo "ERROR: $PY still missing after venv creation" >&2; exit 1; }
echo "== python: $("$PY" -V) at $PY =="

# ---- 2) deps: torch (cu126 — the pin validated on the H100/L40S runs; A100=sm80 is covered),
#         the project (editable) + notebook extras, and the nbconvert/ipykernel pair e5_scaleout's
#         headless `jupyter nbconvert` execution needs (not in pyproject — notebooks-exec only).
"$PY" -m pip install --upgrade pip -q
"$PY" -m pip install torch --index-url https://download.pytorch.org/whl/cu126
"$PY" -m pip install -e ".[notebooks]" nbconvert ipykernel pytest
"$PY" - <<'EOF'
import torch, transformers, datasets, optuna, langdetect, pandas  # noqa
print(f"import smoke ok | torch {torch.__version__} | cuda available on THIS node: "
      f"{torch.cuda.is_available()} (False is expected on the login node)")
EOF

# ---- 3) prefetch: corpus JSONs + MGSM(train,test)x11 + the model snapshot -> shared FS ----------
echo "== prefetch (HF_HOME=$HF_HOME) =="
"$PY" "$HERE/prefetch_prajna.py" --model "$LRD_MODEL"
"$PY" "$HERE/prefetch_prajna.py" --model "$LRD_MODEL" --check

# ---- 4) optional: the fast test suite (167 passed green on the pre-run audit) -------------------
if [[ "$RUN_TESTS" -eq 1 ]]; then
  "$PY" -m pytest -m "not slow"
fi

echo
echo "== setup complete. Submit the run with: scripts/prajna/submit_e7_qwen3b.sh =="
