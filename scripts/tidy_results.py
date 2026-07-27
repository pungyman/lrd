#!/usr/bin/env python3
"""Sweep loose files at the root of results/ into results/<experiment>/<model_tag>/.

The scripts under scripts/ and src/evaluate.py route their writes through
`config.results_path()`, so they land in the right bucket already. The notebooks
still build paths as `RESULTS_DIR / name` and drop their outputs at the root —
run this after a notebook session to file them.

  python scripts/tidy_results.py            # show what would move
  python scripts/tidy_results.py --apply    # move it (git mv when tracked)

Only the root is swept: the frozen run bundles (archive_pilot_*, partial_*) and
the already-routed buckets are left alone.
"""
from __future__ import annotations
import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import RESULTS_DIR, experiment_of, model_tag_of, results_path, MODEL_TAGS  # noqa: E402

KEEP_AT_ROOT = {"DIGEST.md", "README.md", ".DS_Store"}


def known_tags() -> tuple[str, ...]:
    """MODEL_TAGS plus any model dir already present, so a tag only has to be
    seen once (routed by an explicit writer) to become inferable here."""
    seen = {d.name for exp in RESULTS_DIR.iterdir() if exp.is_dir()
            for d in exp.iterdir() if d.is_dir()}
    return tuple(sorted(seen | set(MODEL_TAGS), key=len, reverse=True))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true", help="perform the moves")
    args = ap.parse_args()

    tags = known_tags()
    moves, skipped = [], []
    for f in sorted(RESULTS_DIR.iterdir()):
        if f.is_dir() or f.name in KEEP_AT_ROOT:
            continue
        tag = model_tag_of(f.name, tags)
        if tag is None and experiment_of(f.name) is None:
            skipped.append(f.name)
            continue
        dest = results_path(f.name, tag, mkdir=args.apply)
        if dest != f:
            moves.append((f, dest))

    for src, dest in moves:
        print(f"{src.name}  ->  {dest.relative_to(RESULTS_DIR)}")
    for name in skipped:
        print(f"SKIP (no experiment or model tag): {name}")
    if not moves:
        print("nothing to move.")
        return 0
    if not args.apply:
        print(f"\n{len(moves)} file(s) would move; re-run with --apply")
        return 0

    tracked = set(subprocess.run(
        ["git", "ls-files", "-z", str(RESULTS_DIR)],
        capture_output=True, text=True, cwd=RESULTS_DIR.parent,
    ).stdout.split("\0"))
    for src, dest in moves:
        rel = str(src.relative_to(RESULTS_DIR.parent))
        if rel in tracked:
            subprocess.run(["git", "mv", rel, str(dest.relative_to(RESULTS_DIR.parent))],
                           check=True, cwd=RESULTS_DIR.parent)
        else:
            src.rename(dest)
    print(f"\nmoved {len(moves)} file(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
