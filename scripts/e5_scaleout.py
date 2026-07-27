#!/usr/bin/env python
"""E5 H100 ladder driver — sweep the model ladder, extracting the n=7500 M_s cache and running
notebooks 06→07→08→09 per model, fully model-stamped.

The E5 notebooks read their model + corpus size + run profile from the environment (cell 1):
`E5_MODEL`, `E5_N_SAMPLES`, `E5_FULL`. This driver sets those per model and executes the notebooks
headless via nbconvert. Every artifact is stamped `..._<model>.csv/.png`, so runs never clobber and
a partial sweep is safe to resume. Defaults follow the agreed plan: 7B first, then the rest, at
n=7500 with the full-run profile (all eval langs, MGSM 250/lang, M-MMLU 2000/lang, finer λ grid).

Per model the chain is: extract cache → P0 preflight (scripts/smoke_model.py, 8-shot: arch/hook-path
assert, template dump, clean hi-resource MGSM ≥0.4 G0 floor, EOS check — FAIL STOPS THE MODEL;
--no-smoke skips) → (default) measure the E3 ρ trough at the same n
(nb04 + scripts/extract_trough.py; band placement then seeds from the measurement via
E5_TROUGH_JSON instead of the n=512 TROUGH_LAYER dict / 0.6·depth fallback) → E4 phase-0
geometry gate for --e4-models → notebooks 06→09 → E6 scripts. With --s3-uri (or LRD_S3_URI),
each extracted cache is uploaded to S3 in the background; live results streaming is
scripts/s3_watch.sh, run separately.

Usage (run with the project venv from the repo root):
    .venv/bin/python scripts/e5_scaleout.py                       # full ladder, 7B first
    .venv/bin/python scripts/e5_scaleout.py --models Qwen/Qwen2.5-7B-Instruct
    .venv/bin/python scripts/e5_scaleout.py --extract-only        # just build the M_s caches
    .venv/bin/python scripts/e5_scaleout.py --skip-extract        # caches already present
    .venv/bin/python scripts/e5_scaleout.py --batch-size 192      # bump extraction/throughput
    .venv/bin/python scripts/e5_scaleout.py --subset              # E5_FULL off (local smoke profile)
    .venv/bin/python scripts/e5_scaleout.py --no-measure-trough   # keep dict/0.6*depth seeding

Per-model logs land in `results/scaleout_logs/<model>.log`; the long P2/P3 loops also stream to
`results/E5_phase{1,2,3}_progress_<model>.log` (tail those for live per-language progress).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
NOTEBOOKS_DIR = REPO / "notebooks"
LOG_DIR = REPO / "results" / "scaleout_logs"

sys.path.insert(0, str(REPO / "src"))
from models import LADDER_13, TIERS, MODEL_REGISTRY, ModelSpec  # noqa: E402  (path set just above)
from config import results_path  # noqa: E402

# Default ladder — the full 13-model ladder, tier-ordered: the 7 non-reasoning models first
# (tier 1: cheaper, no thinking-mode variance — the primary correctness bar), then the 6 reasoning
# models (tier 2: thinking-ON eval). Select a single tier with --tier; override with --models.
LADDER = list(LADDER_13)
# Notebook execution order: P1 clean → P2 Alg1 → P3 DiffPCA head-to-head → P4 figures.
NOTEBOOKS = ["06_E5_benchmarks", "07_E5_replication", "08_E5_diffpca_headtohead", "09_E5_figures"]

# E6 Plan-B operator scripts (docs/experiments/E6_planb_operators.md), chained after the E5
# notebooks per model: P0/P1 geometry + probe frontier (cache-only), P2 behavioral head-to-head
# (clean/alg1/leace/wiener/shrink). They read the same E5_MODEL / E5_N_SAMPLES / E5_FULL env
# this driver sets; phase01 takes the model as an argument. The P3 transport ladder failed its
# 1.5B gate (G2: transports flip output language and underperform alg1 — E6_results.md) and is
# opt-in via --with-transports.
E6_SCRIPTS = ["e6_phase2_behavioral.py"]
# The E6 P0/P1 cache screen is OPT-IN (--with-screen), not part of the default chain. Three reasons:
# (a) it is chained AFTER e6_phase2_behavioral, so its G1 "promotion" verdict cannot gate the eval it
# is supposed to promote into — the ordering makes it descriptive, not a gate; (b) NOTHING in the
# codebase reads its artifacts (E6_phase0_{anova,snr,massive,pivot}, E6_phase1_frontier) — only prose
# in docs/ cites them; (c) it hardcodes n_samples=512 (deliberately — the cheap screen), so it needs a
# DIFFERENT cache from the n=7500 the drivers pull, and that n=512 cache is not banked anywhere — a
# miss sends load_or_extract_acts(device="cpu") into a CPU re-extraction, i.e. a hang, on a run
# launched with --skip-extract. Re-enable only with the n=512 caches actually staged.
E6_SCREEN_SCRIPT = "e6_phase01_operators.py"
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
    """Execute one notebook headless via nbconvert on a PER-MODEL COPY, not the shared original.

    Copies `notebooks/<nb>.ipynb` → `results/executed_nb/<tag>/<nb>.ipynb` and runs
    `nbconvert --inplace` on the copy, so N data-parallel lanes (one model per GPU, distinct `<tag>`)
    never race the same `.ipynb` file — the one shared-mutable-state hazard under concurrency — and
    the source `notebooks/` stay pristine. Correctness is unaffected: the notebooks' write roots
    (`RESULTS_DIR`/`ACTS_DIR`) are derived from `config.py`'s own on-disk location, not cwd, and the
    copy lives under the repo tree so the notebooks' `_root` parent-traversal still resolves to REPO
    (for `sys.path`/`FIG_DIR`). `<tag>` comes from this phase's `E5_MODEL` (the trough's env04
    inherits it). Harmless for single-GPU runs — just keeps the tree clean.
    """
    tag = (env.get("E5_MODEL", "") or "default").split("/")[-1]
    exec_dir = REPO / "results" / "executed_nb" / tag
    exec_dir.mkdir(parents=True, exist_ok=True)
    nb_copy = exec_dir / f"{nb}.ipynb"
    shutil.copy2(NOTEBOOKS_DIR / f"{nb}.ipynb", nb_copy)
    cmd = [
        sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
        str(nb_copy), f"--ExecutePreprocessor.timeout={timeout}",
        "--ExecutePreprocessor.kernel_name=python3",
    ]
    return _run(cmd, env, log_path, nb)


def run_script(script: str, script_args: list[str], env: dict, log_path: Path) -> int:
    """Run one scripts/<script> headless from the repo root (the E6 chain)."""
    cmd = [sys.executable, "-B", str(REPO / "scripts" / script), *script_args]
    return _run(cmd, env, log_path, script)


def run_trough(model: str, n_samples: int, batch_size: int, env: dict, log_path: Path,
               timeout: int) -> Path | None:
    """Measure the E3 ρ trough at (model, n): nb04 headless, then extract_trough.py → JSON.

    Returns the trough JSON path, or None if either step failed — the caller then leaves
    `E5_TROUGH_JSON` unset and band seeding falls back to the TROUGH_LAYER dict / 0.6·depth
    (exactly the pre-measurement behavior, so this phase is never worth aborting a model over).
    """
    env04 = {**env, "E3_MODEL": model, "E3_N_SAMPLES": str(n_samples), "E3_BATCH": str(batch_size)}
    if run_notebook("04_E3_residuals", env04, log_path, timeout) != 0:
        return None
    if run_script("extract_trough.py", ["--model", model, "--n", str(n_samples)], env, log_path) != 0:
        return None
    return results_path(f"trough_{model.split('/')[-1]}.json")


def s3_upload_cache(model: str, n_samples: int, s3_uri: str) -> None:
    """Background-upload the freshly extracted cache (.pt + .meta.json) to S3.

    Fire-and-forget `aws s3 cp` (multipart is automatic; one retry after 30 s), so the ~10–30 min
    network transfer never stalls the GPU phases. Output goes to scaleout_logs/s3_upload_<tag>.log.
    """
    tag = model.split("/")[-1]
    files = sorted((REPO / "data" / "activations").glob(f"acts_{tag}_n{n_samples}_*"))
    if not files:
        print(f"  s3: no cache files matched acts_{tag}_n{n_samples}_* — skipping upload", flush=True)
        return
    slog_path = LOG_DIR / f"s3_upload_{tag}.log"
    base = s3_uri.rstrip("/")
    for f in files:
        dest = f"{base}/activations/{f.name}"
        cmd = (f'aws s3 cp "{f}" "{dest}" --only-show-errors || '
               f'{{ echo "retrying {f.name}"; sleep 30; aws s3 cp "{f}" "{dest}" --only-show-errors; }}')
        with open(slog_path, "a") as slog:
            slog.write(f"$ {cmd}\n")
            slog.flush()
            subprocess.Popen(["bash", "-c", cmd], stdout=slog, stderr=subprocess.STDOUT)
    print(f"  s3: uploading {len(files)} cache file(s) -> {base}/activations/ "
          f"(background; {slog_path.name})", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="E5 H100 ladder driver (extract + run 06→09 per model).")
    ap.add_argument("--models", nargs="*", default=None,
                    help="HF model ids to sweep (overrides --tier; default: the --tier ladder).")
    ap.add_argument("--tier", choices=("non-thinking", "reasoning", "all"), default="all",
                    help="Which ladder tier to run when --models is omitted: the 7 non-reasoning "
                         "models first (recommended tier-1 validation), the 6 reasoning models, or all 13.")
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
    ap.add_argument("--with-screen", action="store_true",
                    help="Also run the E6 P0/P1 cache screen (e6_phase01_operators.py). Opt-in: it "
                         "runs after the eval it would gate, nothing reads its artifacts, and it "
                         "needs an n=512 cache that is not banked (a miss = CPU re-extraction).")
    ap.add_argument("--smoke", default=True, action=argparse.BooleanOptionalAction,
                    help="Run scripts/smoke_model.py per model as the chained P0 preflight "
                         "(arch/hook-path assert, template dump, 8-shot clean hi-resource MGSM G0 "
                         "floor ≥0.4, EOS check). A FAIL stops that model's chain — a floored clean "
                         "baseline is a template/parse bug, not a result. --no-smoke restores the "
                         "old manual-preflight behavior.")
    ap.add_argument("--measure-trough", default=True, action=argparse.BooleanOptionalAction,
                    help="Measure the E3 ρ trough at --n-samples (nb04 + extract_trough.py) and "
                         "seed band placement from it via E5_TROUGH_JSON. Non-fatal on failure.")
    ap.add_argument("--e4-models", nargs="*", default=["Qwen/Qwen2.5-7B-Instruct"],
                    help="Models that also get the E4 phase-0 alg1-vs-diffpca geometry gate "
                         "(cache-only CPU). Pass with no values to disable.")
    ap.add_argument("--s3-uri", default=os.environ.get("LRD_S3_URI"),
                    help="s3://bucket/prefix — upload each extracted cache there (background). "
                         "Results/figs streaming is scripts/s3_watch.sh's job, not this flag's.")
    ap.add_argument("--eval-batch-size", type=int, default=64,
                    help="Generation batch size for every run_eval in the chain (E5_EVAL_BATCH). "
                         "Default sized for an 80–95 GB card; local default without env is 16.")
    ap.add_argument("--eval-max-batch-tokens", type=int, default=32768,
                    help="Padded-token cap per generation batch (E5_EVAL_MAX_BATCH_TOKENS); "
                         "0 = uncapped. Local default without env is 4096.")
    # --- the "one uniform treatment" surface both drivers read (Group G) -------------------------
    ap.add_argument("--search", default="optuna", choices=("coordinate", "grid", "optuna"),
                    help="Lever-2 search for BOTH drivers (E5_SEARCH + E6_SEARCH). Default optuna = "
                         "the uniform treatment (searches ablate/inject band PLACEMENT, not just λ).")
    ap.add_argument("--n-dev-gen", type=int,
                    # default from the env so an exported E5_N_DEV_GEN survives: the child env below
                    # unconditionally sets E5_N_DEV_GEN from this arg, which used to clobber the
                    # export the wrappers advertise as a knob. An explicit --n-dev-gen still wins.
                    # `or "125"`: empty export = unset (the notebooks' own convention).
                    default=int(os.environ.get("E5_N_DEV_GEN") or "125"),
                    help="MGSM dev items for tuning (E5_N_DEV_GEN). Default 125 — the dev bump that "
                         "keeps optuna from overfitting a tiny dev slice.")
    ap.add_argument("--pool-dev", default="", choices=("", "low", "lowhigh"),
                    help="Low-resource dev pooling (E5_POOL_DEV). Default '' = per-language tuning "
                         "everywhere (the E7 default since 2026-07-18 — every lang gets its own "
                         "λ*/bands); 'low' pools the 4 low-resource langs into ONE tuning group "
                         "(~-270k generations/model, group-average bias, less dev noise).")
    ap.add_argument("--n-trials", type=int, default=40,
                    help="Optuna trial budget per (arm, task, group) — E5_N_TRIALS + E6_N_TRIALS.")
    ap.add_argument("--mde", type=float, default=0.0,
                    help="Minimum detectable effect for the E6 IUT cross gate (E6_MDE). 0.0 = strict CI.")
    args = ap.parse_args()
    models = args.models if args.models else list(TIERS[args.tier])

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    summary: list[tuple[str, str]] = []
    for model in models:
        tag = model.split("/")[-1]
        spec = MODEL_REGISTRY.get(tag, ModelSpec())     # registry TRUTH (env-independent) — the decode
                                                        # hygiene below must not read a stale env spec
        log_path = LOG_DIR / f"{tag}.log"
        env = {
            **os.environ,
            "E5_MODEL": model,
            "E5_N_SAMPLES": str(args.n_samples),
            "E5_EVAL_BATCH": str(args.eval_batch_size),
            "E5_EVAL_MAX_BATCH_TOKENS": str(args.eval_max_batch_tokens),
            # the single "one treatment" surface both drivers read (Group G): uniform search + dev
            # bump + low-resource pooling + optuna budget + the E6 cross-gate MDE.
            "E5_SEARCH": args.search, "E6_SEARCH": args.search,
            "E5_N_DEV_GEN": str(args.n_dev_gen),
            "E5_POOL_DEV": args.pool_dev,
            "E5_N_TRIALS": str(args.n_trials), "E6_N_TRIALS": str(args.n_trials),
            "E6_MDE": str(args.mde),
            # E7 change #5 — the P4 headline is the best-λ RAW-accuracy verdict (LEACE/Wiener/crosses
            # vs the hard projection), NOT dose-dominance: default the matched-dose ladder OFF
            # (E6_LADDER_K=1 disables it, saving GPU; dose stays a logged column on agg/searchlog).
            # Overridable — export E6_LADDER_K=4 to re-enable the ladder as a supplement.
            "E6_LADDER_K": os.environ.get("E6_LADDER_K", "1"),
            "MPLBACKEND": "Agg",
            "TOKENIZERS_PARALLELISM": "false",
        }
        # Reasoning-tier rank-grid override: the 16384-cap sampling regime makes nb08 §4 the run's
        # largest cost, so an exported E7_RANK_GRID_REASONING replaces E7_RANK_GRID for reasoning
        # models only (non-reasoning models keep E7_RANK_GRID / the full default grid).
        if spec.is_reasoning and os.environ.get("E7_RANK_GRID_REASONING"):
            env["E7_RANK_GRID"] = os.environ["E7_RANK_GRID_REASONING"]
        # Pop before branching (same hygiene as the decode keys below): env={**os.environ,...} inherits
        # the shell, so a stale exported E5_FULL would survive --subset and silently upgrade the
        # documented smoke to the full 11-lang / 250-per-lang / N_LIK=2000 profile. Consumers test
        # `bool(os.environ.get("E5_FULL"))`, so even E5_FULL=0 reads truthy — only a pop clears it.
        env.pop("E5_FULL", None)
        if not args.subset:
            env["E5_FULL"] = "1"
        # Decode-env hygiene (Group G — a real leak): env={**os.environ,...} inherits the invoking
        # shell, so a stale E5_ENABLE_THINKING=1 would make EVERY non-reasoning child think (run_eval
        # resolves it via model_spec), and E5_MAX_NEW_TOKENS is evaluate.py's module default cap. Pop
        # all three decode keys, then set them explicitly from the model's REGISTRY spec so the
        # treatment is byte-identical to the spec default regardless of the shell. Extraction is
        # unaffected either way (extract.py hardcodes enable_thinking=False, never reads the env). A
        # user reasoning-cap speed lever (E5_REASON_MAX_NEW_TOKENS) survives the pop.
        _reason_cap = os.environ.get("E5_REASON_MAX_NEW_TOKENS")
        for _k in ("E5_ENABLE_THINKING", "E5_MAX_NEW_TOKENS", "E5_REASON_MAX_NEW_TOKENS"):
            env.pop(_k, None)
        if spec.is_reasoning:
            env["E5_ENABLE_THINKING"] = "1"
            env["E5_REASON_MAX_NEW_TOKENS"] = _reason_cap or str(spec.max_new_tokens)
        else:
            env["E5_ENABLE_THINKING"] = "0"             # byte-identical to spec default; defends the leak
        _mode = (f"reasoning cap={env.get('E5_REASON_MAX_NEW_TOKENS')}"
                 if spec.is_reasoning else "non-reasoning greedy")
        print(f"\n=== {model}  (n={args.n_samples}, full={not args.subset}, {_mode}, "
              f"search={args.search}, pool_dev={args.pool_dev or 'off'}) -> {log_path} ===", flush=True)

        ok = True
        if not args.skip_extract:
            rc = extract_cache(model, args.n_samples, args.batch_size, env, log_path)
            print(f"  extract: rc={rc}", flush=True)
            ok = rc == 0
            if ok and args.s3_uri:
                s3_upload_cache(model, args.n_samples, args.s3_uri)
        if ok and not args.extract_only and args.smoke:
            # P0 preflight (G0 gate). 8-shot to match the eval protocol (zero-shot legitimately
            # dips below the 0.4 floor on small models). rc!=0 = arch assert or a floored clean
            # baseline — a template/parse bug that would invalidate every downstream delta, so it
            # STOPS this model (the E7 §4 G0 rule), it does not merely warn.
            rc = run_script("smoke_model.py", ["--model", model, "--n-shot", "8"], env, log_path)
            print(f"  smoke_model (P0: arch/template/G0 floor/EOS): rc={rc}", flush=True)
            if rc != 0:
                ok = False
        if ok and not args.extract_only and args.measure_trough:
            # Non-fatal by design: a failed measurement degrades band *seeding* to the previous,
            # scientifically-valid dict/0.6·depth behavior; aborting would forfeit the GPU phases.
            tj = run_trough(model, args.n_samples, args.batch_size, env, log_path, args.timeout)
            if tj is not None and tj.exists():
                env["E5_TROUGH_JSON"] = str(tj)      # picked up by nb07/08 + every E6 script
                meta = json.loads(tj.read_text())
                print(f"  trough: layer {meta['trough_layer']} (rho={meta['rho_min']:.4f}, "
                      f"n={meta['n']}) [measured]", flush=True)
            else:
                print("  trough: MEASUREMENT FAILED -> falling back to TROUGH_LAYER dict / "
                      "0.6*depth seeding (see log)", flush=True)
        if ok and not args.extract_only and model in args.e4_models:
            rc = run_script("e4_phase0_geometry.py",
                            ["--model", model, "--n", str(args.n_samples)], env, log_path)
            print(f"  e4_phase0_geometry: rc={rc}", flush=True)   # non-fatal: a gate, not a dependency
        if ok and not args.extract_only:
            for nb in args.notebooks:
                rc = run_notebook(nb, env, log_path, args.timeout)
                print(f"  {nb}: rc={rc}", flush=True)
                if rc != 0:
                    ok = False
                    break  # stop this model's chain; a failed phase invalidates the downstream ones
        if ok and not args.extract_only and not args.no_e6:
            scripts = (E6_SCRIPTS
                       + ([E6_SCREEN_SCRIPT] if args.with_screen else [])
                       + ([E6_TRANSPORT_SCRIPT] if args.with_transports else []))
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
