#!/usr/bin/env bash
# Build `vllm-lrd-qwen3`: the vLLM env that can load Qwen3. Login node only — this is setup work
# (download + install), never a GPU workload, so it is allowed on login2. Takes ~15 min and ~8.4 GB.
#
#   bash scripts/prajna/setup_vllm_qwen3_env.sh
#
# WHY A SECOND ENV RATHER THAN AN UPGRADE OF `vllm-lrd`
# ----------------------------------------------------
# `vllm-lrd` is vLLM 0.7.3 / transformers 4.49, and every committed number on the vLLM path was
# produced there. transformers 4.49 has no `qwen3` in CONFIG_MAPPING, so a Qwen3 job dies about a
# minute in with `KeyError: 'qwen3'` out of VllmRunner.__init__, before generating a token — that
# is jobs 301052 and 301053 on 2026-09-02, not a science failure. Upgrading in place would move
# the engine under every other model at once and invalidate the E8/E9 numbers in hand. So: a
# second env, and `prajna_env.sh` routes to it on LRD_TAG. Qwen2.5, gemma, Mistral and the
# R1-distills stay on 0.7.3 until each is separately re-gated.
#
# THE transformers PIN IS LOAD-BEARING — DO NOT RELAX IT TO `>=`
# -------------------------------------------------------------
# vLLM 0.8.5.post1 declares `transformers>=4.51.1` with no upper bound, so a plain install of it
# resolves to transformers 5.x, which *looks* fine — `import vllm` works and Qwen3 configs resolve —
# and then fails at tokenizer construction for EVERY model:
#
#   AttributeError: Qwen2Tokenizer has no attribute all_special_tokens_extended
#     vllm/transformers_utils/tokenizer.py:84 in get_cached_tokenizer
#
# transformers 5.x dropped `all_special_tokens_extended`, which vLLM 0.8.5 still calls. Measured
# here on 2026-09-02 with transformers 5.16.1. 4.51.3 is the series vLLM 0.8.5 was built against
# and is the first with Qwen3. Pin it.
#
# WHAT IS AND IS NOT VALIDATED
# ----------------------------
# CPU-side, on the login node, all of this passes (see the campaign ledger's Qwen3 c3 section):
# vLLM `get_config`, `get_tokenizer` and `ModelConfig` for Qwen3-8B; the same for Qwen2.5-7B as a
# regression check; the repo's c3 import surface; and the `enable_thinking=False` chat template
# emitting its empty <think></think> block (Correction #8's requirement).
# NOT validated: an actual forward pass. That needs a GPU, i.e. a submitted job. Gate the engine
# with scripts/validate_vllm_firsttoken.py — NOT with end-to-end pred agreement (Correction #2) —
# before trusting a number out of this env.
#
# Interventions: this env defaults to the vLLM V1 engine. src/vllm_backend.py's
# `_INNER_MODEL_PATHS` already carries V1 layouts, but V1 runs the engine core in a SEPARATE
# PROCESS by default, where an in-process forward hook cannot reach the model. For any arm with
# an InterventionSpec, set VLLM_ENABLE_V1_MULTIPROCESSING=0 (in-process V1) or VLLM_USE_V1=0
# (the V0 path 0.7.3 used). c3 is prompt-only and needs neither.
set -uo pipefail

ENV_NAME="${ENV_NAME:-vllm-lrd-qwen3}"
CONDA="${CONDA_ROOT:-$HOME/miniconda3}"
PREFIX="$CONDA/envs/$ENV_NAME"

if [ -d "$PREFIX" ]; then
  echo "ERROR: $PREFIX already exists. Remove it first, or set ENV_NAME=..." >&2
  exit 1
fi

echo "=== [1/4] create $ENV_NAME (python 3.11, matching vllm-lrd) ==="
"$CONDA/bin/conda" create -y -n "$ENV_NAME" python=3.11 || exit 1

echo "=== [2/4] vllm 0.8.5.post1 (pulls torch 2.6.0) ==="
"$PREFIX/bin/pip" install --no-input --upgrade pip || exit 1
"$PREFIX/bin/pip" install --no-input "vllm==0.8.5.post1" || exit 1

echo "=== [3/4] transformers pinned, then the repo runtime deps ==="
# Must come AFTER vllm: installing vllm would otherwise pull 5.x straight back over the pin.
"$PREFIX/bin/pip" install --no-input "transformers==4.51.3" || exit 1
# langdetect drives detlang() and therefore every fidelity number in E8, so it is pinned to the
# exact version the committed runs used; pandas/datasets/scipy for the same reason, one step
# weaker. numpy is deliberately NOT pinned back to vllm-lrd's 1.26.4 — vLLM 0.8.5 wants 2.x, and
# the scoring path is string/exact-match, not float-sensitive. Re-check that when the first Qwen3
# numbers land.
"$PREFIX/bin/pip" install --no-input \
  "langdetect==1.0.9" "datasets==5.0.0" "pandas==3.0.3" "accelerate==1.14.0" \
  "optuna==4.9.0" "scipy==1.17.1" "sentencepiece==0.2.2" "pyarrow==25.0.0" \
  "tqdm==4.69.0" "regex==2026.7.19" || exit 1

echo "=== [4/4] verify (CPU-only; no GPU is touched) ==="
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"
HF_HOME="$REPO/.hf_cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  "$PREFIX/bin/python" - <<'PY'
import sys
sys.path.insert(0, "src")
import torch, transformers, vllm
print(f"vllm {vllm.__version__} | torch {torch.__version__} | transformers {transformers.__version__}")
assert transformers.__version__.startswith("4.51"), "transformers pin lost — see the header"

from vllm.transformers_utils.config import get_config
from vllm.transformers_utils.tokenizer import get_tokenizer
for model in ("Qwen/Qwen3-8B", "Qwen/Qwen2.5-7B-Instruct"):
    c = get_config(model, trust_remote_code=False)
    t = get_tokenizer(model)
    print(f"  {model}: model_type={c.model_type} layers={c.num_hidden_layers} tok={type(t).__name__}")

import datasets, pandas, prompts, benchmarks, scoring, evaluate  # the c3 import surface
print("  c3 import surface OK")

from transformers import AutoTokenizer
t = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
msgs = [{"role": "user", "content": "2+2?"}]
kw = dict(tokenize=False, add_generation_prompt=True)
assert t.apply_chat_template(msgs, enable_thinking=True, **kw) != \
       t.apply_chat_template(msgs, enable_thinking=False, **kw), "enable_thinking is a no-op"
print("  enable_thinking honoured by the Qwen3 chat template")
print("ENV OK — but a forward pass is still ungated; run scripts/validate_vllm_firsttoken.py on a GPU.")
PY
