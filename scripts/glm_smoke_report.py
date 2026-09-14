#!/usr/bin/env python3
"""Summarize actual smoke responses for operator review; no accuracy threshold."""
import argparse
import json
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--items', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--boundary', type=Path)
    # The campaign runs one smoke per engine under its own label, so the reviewer has to
    # be told which engine it is looking at rather than assuming the first one.
    ap.add_argument('--engine', default='hf', choices=('hf', 'vllm'))
    args = ap.parse_args()
    if args.boundary is None:
        args.boundary = args.out.with_name(args.out.name.replace('-review', '-boundary'))
    data = pd.read_csv(args.items, keep_default_na=False)
    assert len(data) == 102, f'Expected 102 smoke responses, found {len(data)}'
    assert not data.duplicated(['id', 'lang', 'cond']).any()
    assert data.n_new_tokens.gt(0).all(), 'Zero-token generations'
    assert data.output.str.len().gt(0).all(), 'Empty saved generations'
    assert set(data.engine) == {args.engine}, (
        f'Expected a {args.engine} smoke, found engines {sorted(set(data.engine))}')
    counts = data.groupby(['lang', 'cond']).size()
    assert counts.eq(2).all() and len(counts) == 51
    data['closed_think'] = data.output.str.contains('</think>', regex=False)
    data['trunc'] = data.truncated.astype(str).str.lower().map({'true': True, 'false': False})
    assert data.trunc.notna().all()
    assert data.closed_think.any() and not data.trunc.all(), 'No usable completed reasoning'
    args.out.mkdir(parents=True, exist_ok=True)
    cells = data.groupby(['lang', 'cond']).agg(n=('id', 'size'),
        accuracy=('correct', 'mean'), mean_tokens=('n_new_tokens', 'mean'),
        max_tokens=('n_new_tokens', 'max'), truncated=('trunc', 'mean'),
        completed_think=('closed_think', 'mean')).reset_index()
    cells.to_csv(args.out / 'cells.csv', index=False)
    samples = []
    for (_, _), group in data.groupby(['lang', 'cond']):
        for row in group.itertuples():
            samples.append(dict(lang=row.lang, condition=row.cond, id=str(row.id),
                correct=bool(row.correct), prediction=str(row.pred), gold=str(row.gold),
                output_lang=row.output_lang, reasoning_lang=row.reasoning_lang,
                tokens=int(row.n_new_tokens), truncated=bool(row.trunc),
                trace_start=row.output[:600], final_text=row.output.split('</think>')[-1][-1200:]))
    report = dict(rows=len(data), cells=len(cells), closed_think=int(data.closed_think.sum()),
        truncations=int(data.trunc.sum()), total_generated_tokens=int(data.n_new_tokens.sum()),
        mean_generated_tokens=float(data.n_new_tokens.mean()),
        empty_predictions=int(data.pred.astype(str).eq('').sum()),
        unidentified_output_languages=int(data.output_lang.eq('?').sum()),
        note='Structural checks passed. Review samples and memory/context logs before full runs; '
             'this small sample imposes no accuracy threshold.', samples=samples)
    import torch
    tensors = torch.load(args.boundary / 'activations.pt', map_location='cpu', weights_only=True)
    assert set(tensors) == set(data.lang)
    for lang, pair in tensors.items():
        for position in ('before', 'after'):
            assert pair[position].shape == (2, 40, 4096), (lang, position)
            assert torch.isfinite(pair[position]).all(), (lang, position)
    boundary = pd.read_csv(args.boundary / 'boundary.csv')
    assert len(boundary) == 440
    report['boundary'] = dict(languages=len(tensors), items_per_language=2, layers=40,
        width=4096, mean_cosine=float(boundary.cosine.mean()),
        mean_relative_change=float(boundary.relative_change.mean()),
        interpretation='Descriptive positional sensitivity only; not a causal mechanism test.')
    (args.out / 'review.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps({k:v for k,v in report.items() if k != 'samples'}, indent=2))


if __name__ == '__main__':
    main()
