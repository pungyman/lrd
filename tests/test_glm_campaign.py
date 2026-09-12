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
