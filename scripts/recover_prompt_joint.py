#!/usr/bin/env python3
"""Validate recovered item-level prompt outputs against published aggregates, then derive joint.

No generation. Never infer joint accuracy from marginals. Writes to a separate recovery
folder and leaves the paper's canonical files untouched. Accepts CSV or gzipped CSV.
"""
import argparse
from pathlib import Path
import pandas as pd


def validate_and_summarize(items, reference=None, expected_n=250):
    required = {'model', 'id', 'lang', 'cond', 'correct', 'output_lang'}
    if required - set(items):
        raise ValueError(f'Missing columns: {sorted(required - set(items))}')
    if items.empty or items.model.nunique() != 1:
        raise ValueError('Expected one nonempty model run')
    items = items.copy()
    labels = items.correct.astype(str).str.lower().map({'true': True, 'false': False, '1': True, '0': False})
    if labels.isna().any():
        raise ValueError('Invalid correctness values')
    items['correct'] = labels
    keys = ['model', 'lang', 'cond', 'id']
    if items.duplicated(keys).any():
        raise ValueError('Duplicate response keys; do not combine reruns or seeds')
    if 'run_seed' in items and items.run_seed.nunique() != 1:
        raise ValueError('Mixed run seeds')
    clean = items[items.cond == 'clean']
    if clean.empty:
        raise ValueError('Missing clean baseline')
    for (lang, cond), g in items.groupby(['lang', 'cond']):
        if len(g) != expected_n:
            raise ValueError(f'{lang}/{cond}: expected {expected_n}, found {len(g)}')
        if set(g.id) != set(clean.loc[clean.lang == lang, 'id']):
            raise ValueError(f'{lang}/{cond}: item IDs do not pair with clean')
    items['fidelity_strict'] = items.output_lang.eq(items.lang)
    items['joint'] = items.correct & items.fidelity_strict
    result = items.groupby(['model', 'lang', 'cond']).agg(n=('id', 'size'),
        accuracy=('correct', 'mean'), fidelity_strict=('fidelity_strict', 'mean'),
        joint=('joint', 'mean')).reset_index()
    if reference is not None:
        # Match both marginal scores, not just accuracy; a detector/protocol mismatch matters.
        detectable = items[~items.output_lang.isin(['?', '', 'nan'])]
        fidelity = detectable.groupby(['lang', 'cond']).fidelity_strict.mean()
        compare = result.merge(reference[['lang', 'cond', 'acc', 'response_fidelity']],
                               on=['lang', 'cond'], how='outer', validate='one_to_one', indicator=True)
        if (compare['_merge'] != 'both').any():
            raise ValueError('Recovered coverage differs from reference aggregates')
        for row in compare.itertuples():
            f = fidelity.get((row.lang, row.cond), float('nan'))
            if pd.isna(row.acc) or abs(row.accuracy - row.acc) > 1e-8 or not (
                (pd.isna(f) and pd.isna(row.response_fidelity)) or abs(f-row.response_fidelity) <= 1e-8):
                raise ValueError(f'{row.lang}/{row.cond}: recovered marginals disagree with reference')
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--items', type=Path, required=True)
    ap.add_argument('--reference', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--expected-n', type=int, default=250)
    args = ap.parse_args()
    result = validate_and_summarize(pd.read_csv(args.items, keep_default_na=False),
                                   pd.read_csv(args.reference), args.expected_n)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x') as f:
        result.to_csv(f, index=False)
    print(f'Validated {len(result)} cells against both saved marginals; wrote {args.out}')


if __name__ == '__main__':
    main()
