#!/usr/bin/env python3
"""Record and validate the isolated GLM runtime before submitting GPU work."""
import hashlib
from importlib.metadata import distributions, version
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))


def main():
    import accelerate
    import datasets
    import langdetect
    import matplotlib
    import optuna
    import pandas
    import scipy
    import sentencepiece
    import sklearn
    import torch
    import transformers
    from transformers import AutoConfig, AutoTokenizer, GenerationConfig
    from packaging.version import Version
    from corpus import build_chat_inputs

    assert Version(transformers.__version__) >= Version('4.51.3')
    folder = ROOT / 'results/GLM/GLM-Z1-9B-0414/environment'
    revision = (folder / 'model_revision.txt').read_text().strip()
    model_id = 'zai-org/GLM-Z1-9B-0414'
    cfg = AutoConfig.from_pretrained(model_id, revision=revision, local_files_only=True)
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision, local_files_only=True)
    gen = GenerationConfig.from_pretrained(model_id, revision=revision, local_files_only=True)
    assert cfg.num_hidden_layers == 40 and cfg.hidden_size == 4096
    assert cfg._commit_hash == revision
    prompt = build_chat_inputs(tok, ['What is 2 + 3?'])[0]
    assert prompt.rstrip().endswith('<think>'), repr(prompt)
    packages = sorted({f'{d.metadata["Name"]}=={d.version}' for d in distributions()})
    (folder / 'pip-freeze.txt').write_text('\n'.join(packages) + '\n')
    report = dict(python=sys.version, interpreter=sys.executable, model=model_id,
        revision=revision, torch=torch.__version__, transformers=transformers.__version__,
        config=cfg.to_dict(), generation_defaults=gen.to_dict(),
        tokenizer_class=type(tok).__name__, chat_template=tok.chat_template,
        tokenizer_vocab_sha256=hashlib.sha256(json.dumps(tok.get_vocab(), sort_keys=True).encode()).hexdigest(),
        sample_rendered_prompt=prompt,
        effective_sampling=dict(do_sample=True, temperature=0.6, top_p=0.95,
                                top_k=gen.top_k, max_new_tokens=16384),
        packages={p:version(p) for p in ['accelerate', 'datasets', 'pandas', 'scipy',
            'scikit-learn', 'sentencepiece', 'langdetect', 'optuna', 'matplotlib']})
    (folder / 'validated_environment.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k:report[k] for k in ['interpreter', 'revision', 'torch',
        'transformers', 'tokenizer_class', 'effective_sampling', 'packages']}, indent=2))


if __name__ == '__main__':
    main()
