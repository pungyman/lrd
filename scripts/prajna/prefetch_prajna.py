#!/usr/bin/env python
"""Prefetch (login node) / verify (compute node) every network artifact the E7 run needs.

Prajna compute nodes may have no (or proxy-only) internet, so the sbatch jobs are designed to run
fully offline: everything network-fetched must already be on the shared FS before the GPU starts.
That is exactly four things for an MGSM-only E7 run:

  1. the parallel-MATH corpus JSONs   -> data/parallel_multilingual_math/<lang>.json (11 langs)
     (local-first in corpus._resolve_parallel_file; downloaded from cfg.data_repo and COPIED into
      DATA_DIR here so the run never consults the hub for them again)
  2. the MGSM dataset, train+test, 11 langs -> data/benchmarks/ (the exact cache_dir the loaders use)
  3. the model snapshot (weights+tokenizer) -> $HF_HOME hub cache
  4. nothing else: langdetect is pure-Python, optuna/pandas are pip deps, and the n=7500 activation
     cache is EXTRACTED on the box (the S3 bank is unreachable from Prajna).

Default mode downloads whatever is missing (run on the login node, HF_TOKEN in env for private
repos). `--check` verifies everything is present using offline mode only and downloads nothing —
the sbatch preflight, so a half-prefetched tree fails in seconds instead of mid-run.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

MGSM_LANGS = ("bn", "de", "en", "es", "fr", "ja", "ru", "sw", "te", "th", "zh")


def _bootstrap_env() -> None:
    """Make a bare `prefetch_prajna.py` invocation behave like one launched after sourcing
    prajna_env.sh — so the recovery command documented in the handoff Just Works from any shell.

    Mirrors prajna_env.sh: default HF_HOME to $REPO/.hf_cache (else the model snapshot lands in
    ~/.cache/huggingface, invisible to the jobs — the exact stall the operator would hit), and pull
    HF_TOKEN / proxy exports out of ~/.lrd_secrets (needed for the private corpus + gated models).
    Called before any huggingface_hub import, which reads HF_HOME at import time.
    """
    os.environ.setdefault("HF_HOME", str(REPO / ".hf_cache"))
    secrets = Path.home() / ".lrd_secrets"
    if not secrets.exists():
        return
    for raw in secrets.read_text().splitlines():
        line = raw.strip()
        if line.startswith("export "):
            line = line[len("export "):]
        if "=" not in line or line.startswith("#"):
            continue
        key, _, val = line.partition("=")
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        # only lift the keys the run actually needs; never blindly exec the file
        if key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HF_HOME",
                   "HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "NO_PROXY"):
            os.environ.setdefault(key, val)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default=os.environ.get("LRD_MODEL", "Qwen/Qwen2.5-3B-Instruct"))
    ap.add_argument("--check", action="store_true",
                    help="verify-only, fully offline: fail (rc=1) listing anything missing.")
    args = ap.parse_args()

    _bootstrap_env()

    # E7 is MGSM-only. The prefetch stages MGSM (+ corpus + model); it does NOT stage Global-MMLU /
    # XWinograd. If a run sets E5_TASKS to anything beyond mgsm, an OFFLINE compute node would sail
    # through this preflight and then crash hours in when nb06 tries to download those datasets — so
    # refuse here, loudly, in seconds. (Extend this script to the other benchmarks if you truly need
    # the 3-task set on an offline box.)
    e5_tasks = os.environ.get("E5_TASKS", "").strip()
    if e5_tasks:
        want = {t.strip() for t in e5_tasks.split(",") if t.strip()}
        if want - {"mgsm"}:
            print(f"ERROR: E5_TASKS={e5_tasks!r} includes non-MGSM task(s) {sorted(want - {'mgsm'})}, "
                  "which the Prajna prefetch does not stage. E7 is MGSM-only — unset E5_TASKS (or set "
                  "it to 'mgsm'), or extend scripts/prajna/prefetch_prajna.py to those datasets.",
                  file=sys.stderr)
            return 1

    if args.check:
        # Force offline BEFORE the hub/datasets imports read the env, so a check can never
        # silently succeed by downloading.
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["HF_DATASETS_OFFLINE"] = "1"

    from config import DATA_DIR, Config  # noqa: E402

    cfg = Config(model_name=args.model)
    missing: list[str] = []

    # -- 1. parallel-MATH corpus JSONs ------------------------------------------------------------
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for lang in cfg.langs:
        dst = DATA_DIR / f"{lang}.json"
        if dst.exists():
            continue
        if args.check:
            missing.append(f"corpus {dst.relative_to(REPO)}")
            continue
        from corpus import _resolve_parallel_file
        src = _resolve_parallel_file(lang, cfg)          # downloads to the hub cache on a miss
        if src != dst:
            shutil.copy2(src, dst)                       # pin local-first for offline runs
        print(f"  corpus {lang}.json -> {dst.relative_to(REPO)}")

    # -- 2. MGSM train (8-shot exemplars) + test, all 11 langs ------------------------------------
    for lang in MGSM_LANGS:
        for split in ("train", "test"):
            try:
                from benchmarks import _load_hf_split
                ds = _load_hf_split("mgsm", lang, split)
                n = len(ds)
            except Exception as e:
                if args.check:
                    missing.append(f"mgsm {lang}/{split} ({type(e).__name__})")
                    continue
                raise
            if not args.check:
                print(f"  mgsm {lang}/{split}: {n} rows")

    # -- 3. model snapshot ------------------------------------------------------------------------
    from huggingface_hub import snapshot_download
    try:
        p = snapshot_download(args.model, local_files_only=args.check)
        print(f"  model {args.model}: {p}")
        # snapshot_download(local_files_only=True) returns the snapshot dir without re-listing the
        # remote, so an INTERRUPTED download (some safetensors shards missing) still "passes". Verify
        # per-shard: every file named in model.safetensors.index.json's weight_map must exist, else
        # from_pretrained dies after the queue wait. Cheap and only matters in --check.
        if args.check:
            import json as _json
            snap = Path(p)
            idx = snap / "model.safetensors.index.json"
            shards = set()
            if idx.exists():
                shards = set((_json.loads(idx.read_text()).get("weight_map") or {}).values())
            elif not any(snap.glob("*.safetensors")) and not any(snap.glob("*.bin")):
                missing.append(f"model {args.model}: no weight files in snapshot")
            for shard in sorted(shards):
                if not (snap / shard).exists():
                    missing.append(f"model shard {shard} (snapshot incomplete — re-run prefetch)")
    except Exception as e:
        if args.check:
            missing.append(f"model snapshot {args.model} ({type(e).__name__})")
        else:
            raise

    if missing:
        print("\nPREFETCH INCOMPLETE — run scripts/prajna/prefetch_prajna.py (no --check) on the "
              "login node first:", file=sys.stderr)
        for m in missing:
            print(f"  MISSING {m}", file=sys.stderr)
        return 1
    print("prefetch ok: corpus + MGSM(train,test)x11 + model snapshot all local.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
