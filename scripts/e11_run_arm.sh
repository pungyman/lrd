#!/usr/bin/env bash
# Launch one E11 arm on a box without SLURM: one agent run per seed, each on its own GPU, detached
# (setsid + nohup), so the runs survive the SSH session ending. Run from the repo root.
#
#   scripts/e11_run_arm.sh ARM GPUS SEEDS [e11_run_agent.py args...]
#   scripts/e11_run_arm.sh 3b-bn-R 0,1,2 0,1,2 --model Qwen/Qwen2.5-3B-Instruct \
#       --panel bn:128,en:64 --target R --pass-minutes 12
#   scripts/e11_run_arm.sh 3b-bn-R 0,1,2 0,1,2 <same args> --resume     # after a usage-limit stop
#   scripts/e11_run_arm.sh --status 3b-bn-R                              # budget used / finished
#
# Run k of the arm is `--run ARM-s<seed>` on GPU number k of GPUS, under
# results/E11/<model_tag>/ARM-s<seed>/; its console log is logs/e11/ARM-s<seed>.log. The engine is
# vLLM; decoding (T 0.7, top_p 0.8, top_k 20, seed per problem), the agent (Opus 5.5, effort max,
# full budget: it cannot declare before its last pass, and is sent back if it stops early; usage
# limits are waited out) and the budgets (50 forward passes, 50 activation reads) are
# e11_run_agent.py's defaults, so an
# arm differs from another only by what is passed here. Measure --pass-minutes with
# `scripts/e11_gpu_check.py --time-pass` on this box; it is what the agent is told a pass costs.
#
# Refuses to start unless this host has a passing gpu_check report for the model (override with
# E11_SKIP_CHECK=1). Launching is the user's call (CLAUDE.md, Job control): a Claude session asks first.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-$PWD/.venv/bin/python}

if [ "${1:-}" = "--status" ]; then
  ARM=$2
  "$PY" - "$ARM" <<'PY'
import json, sys, glob, os
for d in sorted(glob.glob(f"results/E11/*/{sys.argv[1]}-s*")):
    s = json.load(open(f"{d}/state.json")) if os.path.exists(f"{d}/state.json") else {}
    meta = json.load(open(f"{d}/agent.json")) if os.path.exists(f"{d}/agent.json") else {}
    last = meta.get("launches", [{}])[-1]
    res = sorted(glob.glob(f"{d}/results/*.json"))
    acc = ""
    if res:
        r = json.load(open(res[-1]))
        if "summary" in r:     # panel protocol
            acc = f"last pass {r['lang']} acc {r['summary']['accuracy']:.3f} native {r['summary'].get('native_accuracy', float('nan')):.3f} edits {r['edits']}"
        else:                  # blog protocol: generate / teacher_forced
            acc = f"last pass {r.get('type')} {r.get('model')}" + (f" acc {r['accuracy']:.3f} n {r['generations']}" if "accuracy" in r else "") + f" edits {r.get('edits')}"
    print(f"{os.path.basename(d):16s} forward {s.get('forward_used', 0):2d}  acts {s.get('acts_used', 0):2d}  "
          f"{'FINISHED' if s.get('finished') else ('exited rc=' + str(last['rc']) if 'rc' in last else 'running')}  {acc}")
PY
  exit 0
fi

[ $# -ge 3 ] || { sed -n 2,20p "$0"; exit 2; }
ARM=$1; IFS=, read -ra GPUS <<< "$2"; IFS=, read -ra SEEDS <<< "$3"; shift 3
[ ${#GPUS[@]} -ge ${#SEEDS[@]} ] || { echo "need at least as many GPUs as seeds"; exit 2; }

MODEL=$(printf '%s\n' "$@" | awk 'f{print; exit} $0=="--model"{f=1}')
[ -n "$MODEL" ] || { echo "pass --model"; exit 2; }
TAG=${MODEL##*/}
if [ "${E11_SKIP_CHECK:-0}" != 1 ]; then
  "$PY" - "$TAG" "$(hostname)" <<'PY' || { echo "no passing gpu_check for $TAG on this host: run scripts/e11_gpu_check.py --model $MODEL first"; exit 1; }
import json, sys, glob
ok = [p for p in glob.glob(f"results/E11/{sys.argv[1]}/gpu_check/{sys.argv[2]}-*.json") if json.load(open(p)).get("ok")]
sys.exit(0 if ok else 1)
PY
fi
command -v claude >/dev/null || { echo "claude CLI not on PATH"; exit 1; }

mkdir -p logs/e11
for i in "${!SEEDS[@]}"; do
  s=${SEEDS[$i]}; g=${GPUS[$i]}; run="$ARM-s$s"; log="logs/e11/$run.log"
  CUDA_VISIBLE_DEVICES=$g setsid nohup "$PY" scripts/e11_run_agent.py --run "$run" --engine vllm \
      --seed "$s" --python "$PY" "$@" >> "$log" 2>&1 < /dev/null &
  echo "started $run on GPU $g (pid $!), log $log"
  sleep 20   # stagger the model loads
done
echo "check progress: scripts/e11_run_arm.sh --status $ARM"
