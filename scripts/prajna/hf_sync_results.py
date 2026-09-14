#!/usr/bin/env python
"""Upload the model-stamped E7 artifacts to a Hugging Face dataset repo (Prajna has no S3 access).

Idempotent and cheap to re-run: one `upload_folder` commit per invocation, repo-relative paths
preserved, so mid-run syncs and the final sync all land in the same place (the repo history is the
version trail). Reads LRD_HF_RESULTS_REPO ("namespace/name", or bare "name" -> your namespace) and
HF_TOKEN from the environment (scripts/prajna/prajna_env.sh sources ~/.lrd_secrets).

  .venv/bin/python scripts/prajna/hf_sync_results.py                # results/figs/logs/paper figs for LRD_TAG
  .venv/bin/python scripts/prajna/hf_sync_results.py --acts         # ... plus the ~23 GB acts cache
  .venv/bin/python scripts/prajna/hf_sync_results.py --tag <tag>    # a different model's artifacts
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", default=os.environ.get("LRD_TAG")
                    or os.environ.get("LRD_MODEL", "Qwen/Qwen2.5-3B-Instruct").split("/")[-1])
    ap.add_argument("--repo", default=os.environ.get("LRD_HF_RESULTS_REPO", "LRD-E7-prajna"))
    ap.add_argument("--acts", action="store_true",
                    help="also upload the n=7500 activation cache (.pt + .meta.json — large; do "
                         "this once so the extraction is banked like the S3 caches were).")
    ap.add_argument("--n-samples", default=os.environ.get("LRD_N_SAMPLES", "7500"))
    # The folder sync ignores "*.pt" and --acts only knows the one canonical MATH cache, so
    # every other tensor the campaign produces (the MGSM activation cache, the thinking-boundary
    # captures) would silently never be banked. Name them here; they upload at their
    # REPO-RELATIVE path so the layout is reconstructable, unlike the repo-root acts convention.
    ap.add_argument("--extra-pt", nargs="*", default=[],
                    help="additional files to upload verbatim at their repo-relative paths")
    args = ap.parse_args()

    if not (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")):
        print("ERROR: HF_TOKEN not set (put `export HF_TOKEN=hf_...` in ~/.lrd_secrets).",
              file=sys.stderr)
        return 1

    from huggingface_hub import HfApi
    api = HfApi()
    repo_id = args.repo if "/" in args.repo else f"{api.whoami()['name']}/{args.repo}"
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=True, exist_ok=True)

    tag = args.tag
    # `*` matches across `/` here (huggingface_hub filters with fnmatch, not shell globbing), so a
    # single `results/*{tag}*` reaches results/E10/<tag>/logs/... as well as the flat older files.
    #
    # Paper figures are stamped with a SHORTENED tag in places -- E8 wrote
    # fig_dose_response_Qwen2.5-7B.pdf for what everything else calls Qwen2.5-7B-Instruct -- so the
    # figure patterns are emitted once per alias. The shortened alias is a superset of the long one
    # for the same model, which is harmless; it cannot reach a different model.
    tag_aliases = list(dict.fromkeys([tag, tag.removesuffix("-Instruct")]))
    patterns = [
        f"results/*{tag}*",                  # phase CSVs, trough JSON, progress sidecars
        f"results/executed_nb/{tag}/**",     # the executed per-model notebook copies (provenance)
        f"results/scaleout_logs/{tag}.log",  # the per-model driver log
    ]
    for alias in tag_aliases:
        patterns += [f"figs/*{alias}*", f"paper/workshop/figures/*{alias}*"]
    # The cross-model panels (fig_rho_cross_model_*, fig_frontier, fig_joint, fig_tradeoff*) carry no
    # tag because they plot every model at once, so no per-tag sync would ever pick them up and the
    # dataset repo would hold the model-specific figures and silently miss the summary ones. They are
    # a few hundred kB and upload_folder skips them when unchanged, so re-sending them on every sync
    # costs nothing and keeps the repo a complete figure set rather than an almost-complete one.
    patterns += ["paper/workshop/figures/*/fig_rho_cross_model_*",
                 "paper/workshop/figures/*/fig_frontier.*",
                 "paper/workshop/figures/*/fig_joint.*",
                 "paper/workshop/figures/*/fig_tradeoff.*",
                 "paper/workshop/figures/*/fig_tradeoff_low.*"]
    # Deliberately NOT `fig_tradeoff*`: that also swallows fig_tradeoff_grid_Qwen2.5-7B, which is
    # model-specific and belongs to its own tag's sync, not to every model's.
    print(f"uploading {tag} artifacts -> {repo_id}")
    api.upload_folder(
        folder_path=str(REPO),
        repo_id=repo_id,
        repo_type="dataset",
        allow_patterns=patterns,
        # never let the scanner wander into the big trees
        ignore_patterns=[".hf_cache/**", ".venv/**", ".venv-*/**", "data/**", "*.pt",
                         "*.tmp", "**/run.lock", "**/__pycache__/**"],
        commit_message=f"sync {tag} artifacts",
    )

    # Always bank the KB-sized activation meta.json (the exact stratified problem indices + labels the
    # whole run was fit on — the provenance the E7 ledger's construction row cites). It lives under
    # data/activations/ which the folder sync excludes, so upload it explicitly, at the REPO-ROOT path
    # (extract._download_acts_from_hf's convention). Cheap insurance against a /scratch purge losing
    # the run's problem selection even when nobody remembers the manual --acts step.
    stem = f"acts_{tag}_n{args.n_samples}_stratified-s0"
    meta = REPO / "data" / "activations" / f"{stem}.meta.json"
    if meta.exists():
        print(f"  provenance: {meta.name} -> repo root")
        api.upload_file(path_or_fileobj=str(meta), path_in_repo=meta.name,
                        repo_id=repo_id, repo_type="dataset")
    else:
        print(f"  provenance: {meta.name} not found yet (extract not run?) — skipping", file=sys.stderr)

    if args.acts:
        # Bank the full cache via the CANONICAL banker (extract.upload_acts): it writes both the .pt
        # and the .meta.json at the REPO ROOT (filename=path.name), the exact layout
        # extract._download_acts_from_hf reads — so pointing cfg.acts_repo at this dataset later would
        # re-download this cache instead of silently re-extracting a non-identical one. (A subdir
        # upload would be invisible to that loader.)
        sys.path.insert(0, str(REPO / "src"))
        from config import Config
        from extract import acts_cache_path, upload_acts
        # LRD_MODEL must not silently override an explicit --tag. `prajna_env.sh` exports a
        # DEFAULT model, so a login-node shell that sourced it will happily point --acts at a
        # different model's cache than the one --tag names, and bank tens of GB of the wrong
        # artifact without a word. Observed: `--tag GLM-Z1-9B-0414` began uploading
        # acts_Qwen2.5-3B-Instruct_n7500 (24.3 GB). Fail loud on a mismatch instead.
        env_model = os.environ.get("LRD_MODEL")
        if env_model and env_model.split("/")[-1] != tag:
            print(f"  acts: REFUSING to bank — LRD_MODEL={env_model} resolves to tag "
                  f"'{env_model.split('/')[-1]}' but --tag is '{tag}'. Set LRD_MODEL to the "
                  f"matching model (or unset it) so the cache path matches the tag.",
                  file=sys.stderr)
            return 1
        cfg = Config(model_name=(env_model or f"Qwen/{tag}"),
                     n_samples=int(args.n_samples))
        pt = acts_cache_path(cfg)
        if pt.exists():
            print(f"  acts: banking {pt.name} ({pt.stat().st_size / 1e9:.1f} GB) + sidecar at repo root ...")
            upload_acts(cfg, repo_id=repo_id, private=True)
        else:
            print(f"  acts: {pt.name} not found — skipping", file=sys.stderr)

    failed = []
    for name in args.extra_pt:
        path = (REPO / name).resolve()
        try:
            rel = path.relative_to(REPO.resolve())
        except ValueError:
            print(f"  extra: {name} is outside the repository — refusing", file=sys.stderr)
            failed.append(name)
            continue
        if not path.exists():
            print(f"  extra: {rel} not found — skipping", file=sys.stderr)
            failed.append(name)
            continue
        print(f"  extra: {rel} ({path.stat().st_size / 1e9:.2f} GB) -> {rel}")
        api.upload_file(path_or_fileobj=str(path), path_in_repo=str(rel),
                        repo_id=repo_id, repo_type="dataset")

    print(f"done: https://huggingface.co/datasets/{repo_id}")
    if failed:
        print(f"WARN: {len(failed)} requested extra file(s) were not uploaded: "
              f"{', '.join(failed)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
