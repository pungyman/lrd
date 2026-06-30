#!/usr/bin/env python
"""Push/pull cached activation tensors to/from the shared Hugging Face dataset repo."""

from __future__ import annotations

import argparse
import pathlib
import sys


ROOT = next(
    p
    for p in [pathlib.Path.cwd(), *pathlib.Path.cwd().parents]
    if (p / "src" / "config.py").exists()
)
sys.path.insert(0, str(ROOT / "src"))

from config import ACTS_DIR, Config  # noqa: E402
from extract import _download_acts_from_hf, acts_cache_path, acts_meta_path, upload_acts  # noqa: E402


def _parser() -> argparse.ArgumentParser:
    defaults = Config()
    p = argparse.ArgumentParser(
        description="Sync cached activation tensors with the Hugging Face activation dataset repo."
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    def add_common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--model", default=defaults.model_name, help="HF model id used in the cache name")
        sp.add_argument("--n", type=int, default=defaults.n_samples, help="number of sampled problems")
        sp.add_argument("--sample", default=defaults.sample, choices=("stratified", "first"))
        sp.add_argument("--seed", type=int, default=defaults.seed)
        sp.add_argument("--repo", default=defaults.acts_repo, help="HF dataset repo id")
        sp.add_argument("--revision", default=defaults.acts_revision, help="HF repo revision for pull")
        sp.add_argument("--cache-dir", type=pathlib.Path, default=ACTS_DIR, help="local activation cache dir")

    pull = sub.add_parser("pull", help="download a cached activation tensor + sidecar")
    add_common(pull)

    push = sub.add_parser("push", help="upload a cached activation tensor + sidecar")
    add_common(push)
    vis = push.add_mutually_exclusive_group()
    vis.add_argument("--private", dest="private", action="store_true", default=True)
    vis.add_argument("--public", dest="private", action="store_false")

    return p


def _cfg(args: argparse.Namespace) -> Config:
    return Config(
        model_name=args.model,
        n_samples=args.n,
        sample=args.sample,
        seed=args.seed,
        acts_repo=args.repo,
        acts_revision=args.revision,
    )


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    cfg = _cfg(args)
    cache_dir = pathlib.Path(args.cache_dir)
    path = acts_cache_path(cfg, cache_dir)
    meta_path = acts_meta_path(cfg, cache_dir)

    if args.cmd == "pull":
        downloaded = _download_acts_from_hf(cfg, cache_dir, repo_id=args.repo)
        if downloaded is None:
            print(f"not found on {args.repo}: {path.name} + {meta_path.name}", file=sys.stderr)
            return 1
        print(f"downloaded {downloaded}")
        print(f"downloaded {meta_path}")
        return 0

    upload_acts(cfg, cache_dir=cache_dir, repo_id=args.repo, private=args.private)
    print(f"uploaded {path} -> {args.repo}/{path.name}")
    print(f"uploaded {meta_path} -> {args.repo}/{meta_path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
