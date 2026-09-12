#!/usr/bin/env python3
"""Audit historical Qwen3 recovery without regenerating or relabeling responses."""
import hashlib
import json
from pathlib import Path

import pandas as pd


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    root = Path(__file__).resolve().parents[1]
    reports, summaries = {}, []
    for mode, job in [('think', 301968), ('nothink', 302596)]:
        tag = f'Qwen3-8B_{mode}'
        raw = root / f'results/E8/promptctl_items_{tag}.csv'
        ref = root / f'results/E8/promptctl_agg_{tag}.csv'
        joint = root / f'results/E8/recovered/{tag}_joint.csv'
        data = pd.read_csv(raw, keep_default_na=False)
        result = pd.read_csv(joint)
        assert len(data) == 17750 and len(result) == 71
        assert set(data.engine) == {'vllm'}
        reports[mode] = dict(historical_job=job, rows=len(data), cells=len(result),
            files={str(p.relative_to(root)): dict(bytes=p.stat().st_size, sha256=sha256(p))
                   for p in [raw, ref, joint]},
            engine=sorted(data.engine.unique()), caps=sorted(map(int, data.max_new_tokens.unique())),
            empty_saved_outputs=int(data.output.str.len().eq(0).sum()),
            zero_token_generations=int(data.n_new_tokens.eq(0).sum()),
            complete_think_markers=int(data.output.str.contains('</think>', regex=False).sum()),
            trace_column_present='reasoning_trace' in data,
            run_seed_column_present='run_seed' in data,
            generation_seed_column_present='generation_seed' in data,
            note='Original saved outputs and language labels retained unchanged. Historical '
                 'thinking traces stripped by the original saving protocol cannot be reconstructed '
                 'from these response files; no fresh generations are mixed into this recovery.')
        for pool, frame in [('all_available', result),
                            ('non_en_zh_9', result[~result.lang.isin(['en', 'zh'])])]:
            summary = frame.groupby('cond')[['accuracy', 'fidelity_strict', 'joint']].mean().reset_index()
            summary['mode'], summary['pool'] = mode, pool
            summaries.append(summary)
        reports[mode]['truncation_by_cell'] = data.assign(
            trunc=data.truncated.astype(str).str.lower().map({'true': 1, 'false': 0})
        ).groupby(['lang', 'cond']).trunc.mean().reset_index().to_dict('records')
    out = root / 'results/E8/recovered'
    (out / 'Qwen3-8B_recovery_provenance.json').write_text(json.dumps(reports, indent=2) + '\n')
    pd.concat(summaries).to_csv(out / 'Qwen3-8B_recovered_macro.csv', index=False)
    print(pd.concat(summaries).query('pool == "non_en_zh_9"').to_string(index=False))


if __name__ == '__main__':
    main()
