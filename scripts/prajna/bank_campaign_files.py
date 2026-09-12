#!/usr/bin/env python3
"""Bank explicit campaign files and verify remote sizes and available LFS hashes.

Run on the login node after sourcing prajna_env.sh. Paths remain repo-relative.
The dataset must already exist and be private. Never scans credentials or environments.
"""
import argparse
import hashlib
import json
from pathlib import Path

from huggingface_hub import HfApi


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--repo', default='MO-AI-Research/LRD-E7-prajna')
    ap.add_argument('--report', type=Path, required=True)
    ap.add_argument('files', nargs='+', type=Path)
    args = ap.parse_args()
    root = Path(__file__).resolve().parents[2]
    api = HfApi()
    assert api.repo_info(args.repo, repo_type='dataset').private, 'Dataset must be private'
    records = []
    for path in args.files:
        path = path.absolute()
        name = path.relative_to(root).as_posix()
        if not name.startswith(('results/', 'data/activations/', 'slurm_logs/')) or not path.is_file():
            raise ValueError(f'Not a campaign artifact: {name}')
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                digest.update(block)
        api.upload_file(repo_id=args.repo, repo_type='dataset', path_or_fileobj=str(path),
                        path_in_repo=name, commit_message=f'bank campaign artifact {name}')
        records.append(dict(path=name, bytes=path.stat().st_size, sha256=digest.hexdigest()))
    info = api.repo_info(args.repo, repo_type='dataset', files_metadata=True)
    remote = {f.rfilename: f for f in info.siblings}
    for record in records:
        entry = remote[record['path']]
        assert entry.size == record['bytes'], record['path']
        if entry.lfs:
            assert entry.lfs.sha256 == record['sha256'], record['path']
        record['verified'] = 'size+LFS-SHA256' if entry.lfs else 'size'
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(dict(repo=args.repo, private=info.private,
        revision=info.sha, files=records), indent=2) + '\n')
    print(f'Verified {len(records)} files at {args.repo}@{info.sha}; report={args.report}')


if __name__ == '__main__':
    main()
