"""Offline campaign checks: fake benchmark, tokenizer and evaluator; no weights or GPU."""
import importlib.util
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from prompt_checkpoint import ensure_manifest, shard_seed


def module(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class CampaignTests(unittest.TestCase):
    def test_manifest(self):
        with tempfile.TemporaryDirectory() as d:
            ensure_manifest(d, {'seed': 0})
            ensure_manifest(d, {'seed': 0})
            with self.assertRaises(ValueError):
                ensure_manifest(d, {'seed': 1})
        self.assertEqual(shard_seed(0, 'clean', 'bn', 0), shard_seed(0, 'clean', 'bn', 0))
        self.assertNotEqual(shard_seed(0, 'clean', 'bn', 0), shard_seed(1, 'clean', 'bn', 0))

    def test_prompt_construction_and_resume(self):
        env = dict(E5_MODEL='zai-org/GLM-Z1-9B-0414', PC_LANGS='bn,en,zh',
                   PC_SPLIT='all', PC_PIVOTS='en,zh', PC_REQUIRE_NATIVE='1',
                   PC_NATIVE_CUE='1', PC_CHUNK_SIZE='2', PC_RUN_LABEL='test', PC_SEED='0')
        with patch.dict(os.environ, env):
            m = module('prompt_control', 'scripts/e8_prompt_control.py')
        fake = [{'question': f'question {i}', 'answer': f'solution {i}', 'answer_number': str(i)}
                for i in range(3)]
        m._load_hf_split = lambda *args: fake
        conds = m.build_items()
        self.assertEqual(len(conds['clean']), 9)
        self.assertEqual(len(conds['en_cot']), 6)
        self.assertEqual(len(conds), 9)
        self.assertTrue(conds['en_cot_target'][0].prompt.startswith(
            'Give your final answer and its explanation in Bengali.'))
        self.assertTrue(conds['en_cot_target'][0].prompt.endswith(conds['en_cot'][0].prompt))
        class Tok:
            chat_template = 'test'
            init_kwargs = {'_commit_hash': 'test-revision'}
            def get_vocab(self):
                return {'a': 1}
        m.load_model_and_tokenizer = lambda *args: (None, Tok())
        calls = []
        def evaluate(model, tok, batch, **kw):
            calls.append(kw['gen'].seed)
            return pd.DataFrame([dict(model=m.TAG, id=it.meta['id'], lang=it.lang,
                 cond=kw['cond'], correct=True, output_lang=it.lang, output='answer', engine='hf')
                 for it in batch])
        m.run_eval = evaluate
        m.finalize = lambda frame: None
        with tempfile.TemporaryDirectory() as d:
            m.OUT = Path(d)
            original_eval = m.run_eval
            def interrupted(*args, **kwargs):
                if len(calls) == 2:
                    raise RuntimeError("simulated walltime interruption")
                return original_eval(*args, **kwargs)
            m.run_eval = interrupted
            with self.assertRaises(RuntimeError):
                m.main()
            self.assertEqual(len(list((m.OUT / 'promptctl_shards' / m.OUT_TAG).glob('*.csv.gz'))), 2)
            m.run_eval = original_eval
            m.main()
            first = (m.OUT / f'promptctl_items_{m.OUT_TAG}.csv').read_bytes()
            n_calls = len(calls)
            m.main()
            self.assertEqual(len(calls), n_calls)
            self.assertEqual(first, (m.OUT / f'promptctl_items_{m.OUT_TAG}.csv').read_bytes())
            m.MAX_NEW += 1
            with self.assertRaises(ValueError):
                m.main()

    def test_legacy_prompt_defaults(self):
        env = dict(E5_MODEL='Qwen/Qwen2.5-7B-Instruct', PC_LANGS='bn,en,zh',
                   PC_SPLIT='all', PC_PIVOTS='en,zh', PC_REQUIRE_NATIVE='0',
                   PC_NATIVE_CUE='1', PC_CHUNK_SIZE='0', PC_RUN_LABEL='', PC_SEED='0')
        with patch.dict(os.environ, env):
            m = module('legacy_prompt', 'scripts/e8_prompt_control.py')
        m._load_hf_split = lambda *args: [dict(question='q', answer='a', answer_number='1')]
        self.assertEqual(m.OUT_TAG, 'Qwen2.5-7B-Instruct')
        self.assertEqual(m.CHUNK, 0)
        self.assertEqual(set(m.build_items()), {'clean', 'en_cot', 'zh_cot',
            'en_question', 'zh_question', 'en_cot_nativecue', 'zh_cot_nativecue'})

    def test_recovery(self):
        m = module('recovery', 'scripts/recover_prompt_joint.py')
        rows = [dict(model='Qwen3', id=str(i), lang='bn', cond=c, correct=v, output_lang=l)
                for c in ['clean','en_cot'] for i,v,l in [(0,'True','bn'), (1,'False','bn'), (2,'True','en')]]
        frame = pd.DataFrame(rows)
        result = m.validate_and_summarize(frame, expected_n=3)
        self.assertEqual(result.joint.tolist(), [1/3, 1/3])
        ref = result.rename(columns={'accuracy': 'acc', 'fidelity_strict': 'response_fidelity'})
        m.validate_and_summarize(frame, ref, expected_n=3)
        with self.assertRaises(ValueError):
            m.validate_and_summarize(pd.concat([frame, frame.iloc[:1]]), expected_n=3)
        ref.loc[0, 'acc'] = 0
        with self.assertRaises(ValueError):
            m.validate_and_summarize(frame, ref, expected_n=3)

    def test_boundary(self):
        m = module('boundary', 'scripts/glm_boundary_check.py')
        class Tok:
            def __call__(self, text):
                return {'input_ids': list(text.encode())}
        index, ids = m.boundary_index(Tok(), 'question<think>\n')
        self.assertEqual(index, len('question')-1)
        with self.assertRaises(ValueError):
            m.boundary_index(Tok(), 'question without prefix')


if __name__ == '__main__':
    unittest.main()

class LanguageSplitTests(unittest.TestCase):
    """The prompt phase is fanned across GPUs by splitting PC_LANGS. That is only legitimate
    if a split job builds exactly the items the undivided run would have built for those
    languages, and seeds them identically."""

    @staticmethod
    def _build(langs):
        env = dict(E5_MODEL='zai-org/GLM-Z1-9B-0414', PC_LANGS=langs,
                   PC_SPLIT='all', PC_PIVOTS='en,zh', PC_REQUIRE_NATIVE='1',
                   PC_NATIVE_CUE='1', PC_CHUNK_SIZE='2', PC_RUN_LABEL='test', PC_SEED='0')
        with patch.dict(os.environ, env):
            m = module('prompt_control', 'scripts/e8_prompt_control.py')
        fake = [{'question': f'question {i}', 'answer': f'solution {i}',
                 'answer_number': str(i)} for i in range(3)]
        m._load_hf_split = lambda *args: fake
        return m.build_items()

    def test_split_matches_the_undivided_run(self):
        whole = self._build('bn,en,zh')
        part = self._build('bn')
        self.assertEqual(set(part), set(whole))
        for cond, items in part.items():
            expected = [it for it in whole[cond] if it.lang == 'bn']
            self.assertEqual([it.meta['id'] for it in items],
                             [it.meta['id'] for it in expected], cond)
            self.assertEqual([it.prompt for it in items],
                             [it.prompt for it in expected], cond)
            self.assertEqual([it.gold for it in items],
                             [it.gold for it in expected], cond)

    def test_shard_seed_ignores_co_scheduled_languages(self):
        # shard_seed keys on (seed, cond, lang, start) only, so which other languages happen
        # to share the job cannot perturb a shard's sampling.
        for cond in ('clean', 'en_cot', 'zh_cot_target'):
            self.assertEqual(shard_seed(0, cond, 'bn', 0), shard_seed(0, cond, 'bn', 0))
            self.assertNotEqual(shard_seed(0, cond, 'bn', 0), shard_seed(0, cond, 'te', 0))
            self.assertNotEqual(shard_seed(0, cond, 'bn', 0), shard_seed(0, cond, 'bn', 25))


class MergeShardsTests(unittest.TestCase):
    COLUMNS = ('model', 'task', 'lang', 'id', 'pred', 'gold', 'correct', 'output_script',
               'output_lang', 'reasoning_lang', 'n_new_tokens', 'truncated',
               'max_new_tokens', 'output', 'cond', 'engine', 'run_seed', 'generation_seed')

    def _frame(self, lang, *, seed=0, engine='vllm', n=2, cond='clean'):
        return pd.DataFrame([{**{c: '' for c in self.COLUMNS}, 'model': 'GLM-Z1-9B-0414',
                              'task': 'mgsm', 'lang': lang, 'id': f'mgsm-{lang}-{i}',
                              'cond': cond, 'engine': engine, 'run_seed': seed,
                              'generation_seed': 7, 'correct': True, 'n_new_tokens': 10,
                              'truncated': False, 'max_new_tokens': 16384, 'output': 'x'}
                             for i in range(n)])

    def _run(self, frames, tmp, **kw):
        merge = module('merge_shards', 'scripts/glm_merge_shards.py')
        paths = []
        for i, f in enumerate(frames):
            q = Path(tmp) / f'split{i}.csv'
            f.to_csv(q, index=False)
            paths.append(str(q))
        argv = ['merge', '--items', *paths, '--out', str(Path(tmp) / 'merged.csv'),
                '--expected-n', str(kw.get('expected_n', 2))]
        if 'expected_total' in kw:
            argv += ['--expected-total', str(kw['expected_total'])]
        with patch.object(sys, 'argv', argv):
            return merge.main()

    def test_merges_disjoint_languages(self):
        with tempfile.TemporaryDirectory() as d:
            rc = self._run([self._frame('bn'), self._frame('te')], d, expected_total=4)
            self.assertEqual(rc, 0)
            out = pd.read_csv(Path(d) / 'merged.csv')
            self.assertEqual(len(out), 4)
            self.assertEqual(sorted(out.lang.unique()), ['bn', 'te'])

    def test_refuses_mixed_seeds_and_engines(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(self._run([self._frame('bn'), self._frame('te', seed=1)], d), 1)
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(self._run([self._frame('bn'), self._frame('te', engine='hf')], d), 1)

    def test_refuses_overlapping_splits_and_short_cells(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(self._run([self._frame('bn'), self._frame('bn')], d), 1)
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(self._run([self._frame('bn', n=1), self._frame('te')], d), 1)

class ProbeMergeTests(unittest.TestCase):
    """The E10 probe is split across concurrent jobs by layer. That is only legitimate if the
    merge reproduces what an undivided run would have written: `acc` is per-layer and unaffected,
    but `acc_floor` is rewritten at the end of a run to the MEAN of every measured floor, and
    `acc_over_floor` derives from it."""

    @staticmethod
    def _rows(layer, floor, measured):
        out = [dict(layer=layer, subspace='clean', rank=0, lam=0.0, probe_kind='retrained',
                    acc=0.9, acc_floor=floor, floor_measured=measured)]
        for sub in ('alg1', 'diffpca'):
            for kind, acc in (('frozen', 0.5), ('retrained', 0.8)):
                out.append(dict(layer=layer, subspace=sub, rank=10, lam=1.0, probe_kind=kind,
                                acc=acc, acc_floor=floor, floor_measured=measured))
        return out

    def _run(self, shards, tmp, expect=None):
        merge = module('merge_probe', 'scripts/glm_merge_probe.py')
        paths = []
        for i, rows in enumerate(shards):
            q = Path(tmp) / f'shard{i}.csv'
            pd.DataFrame(rows).to_csv(q, index=False)
            paths.append(str(q))
        argv = ['merge', '--shards', *paths, '--out', str(Path(tmp) / 'probe.csv')]
        if expect:
            argv += ['--expect-floor-layers', expect]
        with patch.object(sys, 'argv', argv):
            rc = merge.main()
        out = Path(tmp) / 'probe.csv'
        return rc, (pd.read_csv(out) if out.exists() else None)

    def test_keeps_frozen_and_retrained_rows(self):
        # Keying without probe_kind would silently halve the table and destroy the contrast.
        with tempfile.TemporaryDirectory() as d:
            rc, out = self._run([self._rows(0, 0.1, True), self._rows(1, 0.1, False)], d)
            self.assertEqual(rc, 0)
            arms = out[out.subspace != 'clean']
            self.assertEqual(sorted(arms.probe_kind.unique()), ['frozen', 'retrained'])
            self.assertEqual(len(arms), 8)

    def test_floor_reconciled_to_mean_of_union(self):
        # Two shards each measured one floor; inherited rows must end up at the mean of BOTH,
        # which is what a single run computes at its end -- not at either shard's partial mean.
        with tempfile.TemporaryDirectory() as d:
            shard_a = self._rows(0, 0.10, True) + self._rows(1, 0.10, False)
            shard_b = self._rows(39, 0.20, True) + self._rows(38, 0.20, False)
            rc, out = self._run([shard_a, shard_b], d, expect='0,39')
            self.assertEqual(rc, 0)
            inherited = out[~out.floor_measured.astype(bool)]
            for value in inherited.acc_floor:
                self.assertAlmostEqual(value, 0.15, places=6)
            measured = out[out.floor_measured.astype(bool)]
            self.assertEqual(sorted(set(measured.layer)), [0, 39])
            row = out[(out.layer == 1) & (out.subspace == 'alg1')
                      & (out.probe_kind == 'frozen')].iloc[0]
            self.assertAlmostEqual(row.acc_over_floor, 0.5 - 0.15, places=6)

    def test_rejects_wrong_floor_coverage(self):
        with tempfile.TemporaryDirectory() as d:
            rc, _ = self._run([self._rows(0, 0.1, True)], d, expect='0,20,39')
            self.assertEqual(rc, 1)

    def test_rejects_disagreeing_overlap(self):
        with tempfile.TemporaryDirectory() as d:
            a = self._rows(20, 0.1, True)
            b = [dict(r, acc=r['acc'] + 0.5) for r in self._rows(20, 0.1, True)]
            rc, _ = self._run([a, b], d)
            self.assertEqual(rc, 1)

