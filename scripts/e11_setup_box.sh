#!/usr/bin/env bash
# One-time setup of a fresh CUDA box for E11 agent runs (no SLURM needed). Run from the repo root:
#
#     bash scripts/e11_setup_box.sh                 # venv, packages, data, model, checks
#     MODEL=Qwen/Qwen2.5-7B-Instruct bash scripts/e11_setup_box.sh
#
# On a shared box, put caches somewhere roomy first (HF_HOME, PIP_CACHE_DIR, UV_CACHE_DIR,
# XDG_CACHE_HOME, VLLM_CACHE_ROOT, TMPDIR): the home disk is often the full one. Run agents with
# CLAUDE_CONFIG_DIR set to keep E11's Claude login apart from the account owner's.
#
# Idempotent: rerunning skips what is already there. What it does, in order:
#   1. a venv at .venv with vLLM (which brings its own CUDA torch), this repo, and mcp;
#   2. the E11 practice / held-out splits (MGSM task, and the math task's MATH / GSM8K pools), checked byte-for-byte against the Mac's
#      (scripts/e11_splits.sha256): an arm's runs must see the same problems on every box;
#   3. the model snapshot and the MGSM few-shot exemplars into the HF cache;
#   4. that the `claude` CLI is installed and logged in (a run is a headless `claude -p`).
#   5. the scoring data (MGSM test, MSVAMP, GSM8K, IFEval, Global-MMLU) for scripts/e11_score.py.
# Then run the pre-flight: python scripts/e11_gpu_check.py --time-pass
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL=${MODEL:-Qwen/Qwen2.5-3B-Instruct}
PY=${PYTHON:-python3}

# Some boxes ship python3 without ensurepip/venv (Ubuntu without python3-venv); use uv there.
UV=$(command -v uv || true)
if [ ! -x .venv/bin/python ]; then
  if [ -n "$UV" ]; then "$UV" venv -q --python "$PY" .venv; else "$PY" -m venv .venv; fi
fi
pipi() {
  if .venv/bin/python -m pip --version >/dev/null 2>&1; then .venv/bin/python -m pip install -q "$@"
  else "${UV:?no pip in .venv and no uv on PATH}" pip install -q --python .venv/bin/python "$@"; fi
}
.venv/bin/python -c "import vllm" 2>/dev/null || pipi vllm
pipi -e . "mcp>=2.3" pytest "lm-eval[ifeval]"   # lm-eval: IFEval's checker (e11_score.py)
.venv/bin/python -c "import nltk; nltk.download('punkt_tab', quiet=True)"
.venv/bin/python -c "import vllm, torch, transformers, mcp; print('vllm', vllm.__version__, '| torch', torch.__version__, '| transformers', transformers.__version__, '| cuda', torch.cuda.is_available(), torch.cuda.device_count(), 'GPUs')"

[ -f data/e11/splits.json ] || .venv/bin/python scripts/e11_prepare_practice.py
[ -f data/e11/math/splits.json ] || .venv/bin/python scripts/e11_prepare_math.py   # the math task's pools
sha256sum -c --quiet scripts/e11_splits.sha256 \
  && echo "splits: identical to the Mac's" \
  || { echo "ERROR: data/e11 splits differ from the Mac's; do not run until this is understood"; exit 1; }

.venv/bin/python - "$MODEL" <<'PY'
import sys
sys.path.insert(0, "src")
from huggingface_hub import snapshot_download
print("model:", snapshot_download(sys.argv[1]))
from e11 import practice as P
for lang in ("bn", "sw", "th", "en"):
    assert len(P.mgsm_exemplars(lang)) == 8, lang
print("MGSM exemplars cached for bn sw th en")
sys.path.insert(0, "scripts")
import e11_score as S
for suite in S.SUITES:
    for lang in S.suite_langs(suite, ["bn", "en"], "bn", "all", frozen=True):
        S.load_suite(suite, lang, None)
print("scoring data cached:", ", ".join(S.SUITES))
PY

if ! command -v claude >/dev/null; then
  echo "WARNING: claude CLI not found. Install it, then run 'claude' once and log in to the subscription."
else
  echo "claude $(claude --version)"
  claude -p "Reply with the single word ok." --tools "" </dev/null 2>&1 | head -3 \
    || echo "WARNING: 'claude -p' failed; log in with 'claude' first"
fi
echo "setup done. Next: .venv/bin/python scripts/e11_gpu_check.py --time-pass"
