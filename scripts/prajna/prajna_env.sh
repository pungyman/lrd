# Prajna (IIT-B AiML HPC) run configuration for the E7 Qwen2.5-3B single-A100 run.
# Sourced by setup_prajna.sh, e7_prajna.sbatch, and submit_e7_qwen3b.sh — edit HERE, not there.
#
# Secrets (HF_TOKEN, proxy exports if Prajna needs one) live in ~/.lrd_secrets, never in git:
#   echo 'export HF_TOKEN=hf_...' > ~/.lrd_secrets && chmod 600 ~/.lrd_secrets

# HOME is used below for ~/.lrd_secrets, and under `--export=NONE` it is NOT guaranteed to be set:
# the dgx nodes populate it, cn22-a40 does not, and the callers all run `set -u`, so the job dies
# in two seconds with "HOME: unbound variable" and an EMPTY stdout log — before any sbatch has
# echoed its header, which makes it look like the script never ran. Found 2026-08-29 on job 297761,
# the first job in this repo ever submitted off the dgx partition. Recover it from the passwd
# database rather than hard-coding a path.
if [ -z "${HOME:-}" ]; then
  # `|| true` is load-bearing: the callers run `set -o pipefail`, so a missing getent would make
  # this pipeline return 127 and kill the job at the very line meant to rescue it.
  HOME="$(getent passwd "$(id -u)" 2>/dev/null | cut -d: -f6 || true)"
  [ -n "$HOME" ] || HOME="/tmp"
  export HOME
fi

export LRD_MODEL="${LRD_MODEL:-Qwen/Qwen2.5-3B-Instruct}"
export LRD_TAG="${LRD_MODEL##*/}"
export LRD_N_SAMPLES="${LRD_N_SAMPLES:-7500}"

# Repo root. When SOURCED from a normal shell, derive from this file's location; under sbatch the
# job script is spooled elsewhere, so the sbatch derives REPO from SLURM_SUBMIT_DIR instead and
# exports LRD_REPO before sourcing this file.
if [ -z "${LRD_REPO:-}" ]; then
  LRD_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
fi
export LRD_REPO

# One HF cache for model weights + hub files, shared by login-node prefetch and compute-node runs
# (both see the same parallel FS). Kept outside git but inside the repo dir so there is a single
# tree to size/clean. Point it at /scratch/... instead if the repo lives under a tight /home quota.
export HF_HOME="${HF_HOME:-$LRD_REPO/.hf_cache}"

# HF dataset repo that receives results/figs (the Prajna replacement for the S3 results bucket).
# "namespace/name", or a bare "name" -> resolved under YOUR HF namespace by hf_sync_results.py.
export LRD_HF_RESULTS_REPO="${LRD_HF_RESULTS_REPO:-LRD-E7-prajna}"

# --- which vLLM env can load this model -------------------------------------------------------
# There are two, because one vLLM cannot cover the ladder. `vllm-lrd` is vLLM 0.7.3 with
# transformers 4.49, which every arch through Qwen2.5/gemma/Mistral/R1-distill has been validated
# on -- but 4.49 has no `qwen3` in CONFIG_MAPPING, so a Qwen3 job dies in about a minute with
# `KeyError: 'qwen3'` raised out of VllmRunner.__init__ before a single token is generated (jobs
# 301052 and 301053, 2026-09-02). `vllm-lrd-qwen3` is vLLM 0.8.5.post1 / transformers >=4.51,
# the smallest step that can load Qwen3.
#
# This selection MUST live here rather than in the sbatch's caller: jobs run `--export=NONE`, so
# `E8_VLLM_PY=... sbatch ...` is silently dropped and you would get the default env back without
# any warning -- the same trap CLAUDE.md documents for LRD_MODEL. LRD_VLLM_PY is derived from
# LRD_MODEL, which the sbatches export before sourcing this file.
#
# Deliberately narrow: it keys on the model, not "newest wins", so a Qwen2.5 or gemma run keeps
# the interpreter its committed numbers were produced on. Widen the case only for a model you
# have re-gated with scripts/validate_vllm_firsttoken.py.
_LRD_VLLM_ENVS="/home/vis-comp/vaibhav.rathore/miniconda3/envs"
case "$LRD_TAG" in
  Qwen3*|*-Qwen3-*)  _lrd_vllm_env="vllm-lrd-qwen3" ;;
  *)                 _lrd_vllm_env="vllm-lrd" ;;
esac
export LRD_VLLM_PY="${LRD_VLLM_PY:-$_LRD_VLLM_ENVS/$_lrd_vllm_env/bin/python}"
unset _LRD_VLLM_ENVS _lrd_vllm_env

# Secrets + (if required on this cluster) proxy exports. Compute-node jobs run with --export=NONE,
# so anything needed at runtime MUST come from this file or ~/.lrd_secrets, not your login shell.
# NB: this MUST be an `if`, not `[ -f x ] && . x` — the latter returns 1 when the file is absent,
# and since this is the last line, `source prajna_env.sh` then returns 1, which under the callers'
# `set -e` kills them silently at the source line (the fresh-box, no-secrets-yet first run).
# shellcheck disable=SC1090
if [ -f "$HOME/.lrd_secrets" ]; then
  . "$HOME/.lrd_secrets"
fi
: # force a 0 exit status for `source` under set -e regardless of the branch above
