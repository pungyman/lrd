#!/usr/bin/env python
"""E5 H100 ladder driver — sweep the model ladder, extracting the n=7500 M_s cache and running
notebooks 06→07→08→09 per model, fully model-stamped.

The E5 notebooks read their model + corpus size + run profile from the environment (cell 1):
`E5_MODEL`, `E5_N_SAMPLES`, `E5_FULL`. This driver sets those per model and executes the notebooks
headless via nbconvert. Every artifact is stamped `..._<model>.csv/.png`, so runs never clobber and
a partial sweep is safe to resume. Defaults follow the agreed plan: 7B first, then the rest, at
n=7500 with the full-run profile (all eval langs, MGSM 250/lang, M-MMLU 2000/lang, finer λ grid).

Usage (run with the project venv from the repo root):
    .venv/bin/python scripts/e5_scaleout.py                       # full ladder, 7B first
    .venv/bin/python scripts/e5_scaleout.py --models Qwen/Qwen2.5-7B-Instruct
    .venv/bin/python scripts/e5_scaleout.py --extract-only        # just build the M_s caches
    .venv/bin/python scripts/e5_scaleout.py --skip-extract        # caches already present
    .venv/bin/python scripts/e5_scaleout.py --batch-size 128      # bump extraction/throughput
    .venv/bin/python scripts/e5_scaleout.py --subset              # E5_FULL off (local smoke profile)

Per-model logs land in `results/scaleout_logs/<model>.log`; the long P2/P3 loops also stream to
`results/E5_phase{1,2,3}_progress_<model>.log` (tail those for live per-language progress).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
NOTEBOOKS_DIR = REPO / "notebooks"
LOG_DIR = REPO / "results" / "scaleout_logs"

# Default ladder — 7B first (the priority operating point where DiffPCA's edge + massive
# activations are hypothesized to live), then the rest of the local model ladder (D7).
LADDER = [
    "Qwen/Qwen2.5-7B-Instruct",
    "Qwen/Qwen2.5-3B-Instruct",
    "Qwen/Qwen3-1.7B",
    "Qwen/Qwen3-4B",
    "Qwen/Qwen3-8B",
]
# Notebook execution order: P1 clean → P2 Alg1 → P3 DiffPCA head-to-head → P4 figures.
NOTEBOOKS = ["06_E5_benchmarks", "07_E5_replication", "08_E5_diffpca_headtohead", "09_E5_figures"]

# E6 Plan-B operator scripts (docs/experiments/E6_planb_operators.md), chained after the E5
# notebooks per model: P0/P1 geometry + probe frontier (cache-only), P2 behavioral head-to-head
# (clean/alg1/leace/wiener/shrink). They read the same E5_MODEL / E5_N_SAMPLES / E5_FULL env
# this driver sets; phase01 takes the model as an argument. The P3 transport ladder failed its
# 1.5B gate (G2: transports flip output language and underperform alg1 — E6_results.md) and is
# opt-in via --with-transports.
E6_SCRIPTS = ["e6_phase01_operators.py", "e6_phase2_behavioral.py"]
E6_TRANSPORT_SCRIPT = "e6_phase3_transport.py"


def _run(cmd: list[str], env: dict, log_path: Path, label: str) -> int:
    """Run a subprocess from the repo root, appending stdout+stderr to `log_path`. Returns rc."""
    with open(log_path, "a") as log:
        log.write(f"\n===== {label} @ {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n")
        log.write("$ " + " ".join(cmd) + "\n")
        log.flush()
        t0 = time.time()
        rc = subprocess.run(cmd, cwd=str(REPO), env=env, stdout=log, stderr=subprocess.STDOUT).returncode
        log.write(f"----- {label} rc={rc} in {time.time() - t0:.0f}s -----\n")
    return rc


def extract_cache(model: str, n_samples: int, batch_size: int, env: dict, log_path: Path) -> int:
    """Pre-extract the `n_samples` M_s activation cache for `model` (a discrete, logged step).

    No-op if the cache already exists (`load_or_extract_acts` returns the cached tensor). The remote
    acts repo holds only n512, so at n7500 this extracts fresh from the local parallel-MATH JSONs.
    """
    code = (
        "import sys, pathlib; root = pathlib.Path.cwd(); sys.path.insert(0, str(root / 'src'));"
        "from config import Config;"
        "from extract import load_or_extract_acts, acts_cache_path;"
        f"cfg = Config(model_name={model!r}, n_samples={n_samples});"
        "p = acts_cache_path(cfg);"
        "print('cache', p.name, 'exists' if p.exists() else 'MISSING -> extracting');"
        f"a = load_or_extract_acts(cfg, batch_size={batch_size});"
        "k = next(iter(a));"
        "print('acts', k, tuple(a[k].shape), '| langs', sorted(a))"
    )
    return _run([sys.executable, "-c", code], env, log_path, f"extract n{n_samples} {model}")


def run_notebook(nb: str, env: dict, log_path: Path, timeout: int) -> int:
    """Execute one notebook headless in place via nbconvert (outputs written back into the .ipynb)."""
    nb_path = NOTEBOOKS_DIR / f"{nb}.ipynb"
    cmd = [
        sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
        str(nb_path), f"--ExecutePreprocessor.timeout={timeout}",
        "--ExecutePreprocessor.kernel_name=python3",
    ]
    return _run(cmd, env, log_path, nb)


def run_script(script: str, script_args: list[str], env: dict, log_path: Path) -> int:
    """Run one scripts/<script> headless from the repo root (the E6 chain)."""
    cmd = [sys.executable, "-B", str(REPO / "scripts" / script), *script_args]
    return _run(cmd, env, log_path, script)


def main() -> int:
    ap = argparse.ArgumentParser(description="E5 H100 ladder driver (extract + run 06→09 per model).")
    ap.add_argument("--models", nargs="*", default=LADDER, help="HF model ids to sweep (default: 7B-first ladder).")
    ap.add_argument("--n-samples", type=int, default=7500, help="M_s construction corpus size (default 7500).")
    ap.add_argument("--batch-size", type=int, default=64, help="Extraction batch size (bump for the H100).")
    ap.add_argument("--notebooks", nargs="*", default=NOTEBOOKS, help="Notebook stems to run, in order.")
    ap.add_argument("--skip-extract", action="store_true", help="Assume the M_s caches already exist.")
    ap.add_argument("--extract-only", action="store_true", help="Only build the caches; don't run notebooks.")
    ap.add_argument("--subset", action="store_true", help="Run the local fast-subset profile (E5_FULL off).")
    ap.add_argument("--timeout", type=int, default=86400, help="Per-notebook cell timeout (seconds).")
    ap.add_argument("--no-e6", action="store_true", help="Skip the E6 Plan-B operator scripts.")
    ap.add_argument("--with-transports", action="store_true",
                    help="Also run the E6 P3 transport ladder (failed its 1.5B gate; opt-in).")
    args = ap.parse_args()

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    summary: list[tuple[str, str]] = []
    for model in args.models:
        tag = model.split("/")[-1]
        log_path = LOG_DIR / f"{tag}.log"
        env = {
            **os.environ,
            "E5_MODEL": model,
            "E5_N_SAMPLES": str(args.n_samples),
            "MPLBACKEND": "Agg",
            "TOKENIZERS_PARALLELISM": "false",
        }
        if not args.subset:
            env["E5_FULL"] = "1"
        print(f"\n=== {model}  (n={args.n_samples}, full={not args.subset}) -> {log_path} ===", flush=True)

        ok = True
        if not args.skip_extract:
            rc = extract_cache(model, args.n_samples, args.batch_size, env, log_path)
            print(f"  extract: rc={rc}", flush=True)
            ok = rc == 0
        if ok and not args.extract_only:
            for nb in args.notebooks:
                rc = run_notebook(nb, env, log_path, args.timeout)
                print(f"  {nb}: rc={rc}", flush=True)
                if rc != 0:
                    ok = False
                    break  # stop this model's chain; a failed phase invalidates the downstream ones
        if ok and not args.extract_only and not args.no_e6:
            scripts = E6_SCRIPTS + ([E6_TRANSPORT_SCRIPT] if args.with_transports else [])
            for script in scripts:
                script_args = ["--models", model] if script == "e6_phase01_operators.py" else []
                rc = run_script(script, script_args, env, log_path)
                print(f"  {script}: rc={rc}", flush=True)
                if rc != 0:
                    ok = False
                    break
        summary.append((tag, "ok" if ok else "FAILED (see log)"))

    print("\n=== summary ===")
    for tag, status in summary:
        print(f"  {tag:32s} {status}")
    return 0 if all(s == "ok" for _, s in summary) else 1


if __name__ == "__main__":
    raise SystemExit(main())
