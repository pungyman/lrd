#!/usr/bin/env python3
"""Paired boundary diagnostic, not a second full E3 run. No generations or activation edits.

Capture all block outputs before and after the forced thinking prefix on the same MGSM
problems. Save tensors, exact token boundaries, and per-layer cosine/relative changes.
These describe sensitivity to capture position, not language erasure or reasoning performance.
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import torch
import pandas as pd
from benchmarks import load_benchmark
from config import Config, get_device
from corpus import build_chat_inputs
from extract import load_model_and_tokenizer


def boundary_index(tokenizer, text):
    marker = text.rfind('<think>')
    if marker < 0 or text[marker + len('<think>'):].strip():
        raise ValueError('Expected terminal forced <think> prefix; inspect actual template')
    before = tokenizer(text[:marker])['input_ids']
    after = tokenizer(text)['input_ids']
    if not before or after[:len(before)] != before or len(after) <= len(before):
        raise ValueError('Boundary is not an exact token prefix; cannot compare positions safely')
    return len(before) - 1, after


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--n', type=int, default=64)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    if args.n < 1:
        ap.error('--n must be positive')
    args.out.mkdir(parents=True, exist_ok=False)
    cfg = Config(model_name='zai-org/GLM-Z1-9B-0414')
    device = get_device()
    model, tok = load_model_and_tokenizer(cfg, device)
    if model.config.num_hidden_layers != 40 or model.config.hidden_size != 4096:
        raise ValueError('Unexpected GLM architecture')
    tensors, records, metadata = {}, [], []
    model.eval()
    for lang in cfg.langs:
        items = load_benchmark('mgsm', lang, 'test', cfg=cfg, n=args.n, seed=cfg.seed, n_shot=0)
        pre, post = [], []
        for item in items:
            text = build_chat_inputs(tok, [item.prompt])[0]
            index, ids = boundary_index(tok, text)
            with torch.inference_mode():
                hs = model(input_ids=torch.tensor([ids], device=device),
                           output_hidden_states=True, use_cache=False).hidden_states[1:]
                pre.append(torch.stack([h[0, index].float().cpu() for h in hs]))
                post.append(torch.stack([h[0, -1].float().cpu() for h in hs]))
            metadata.append(dict(lang=lang, id=item.meta['id'], before_index=index,
                                 after_index=len(ids)-1, token_ids=ids,
                                 rendered_prompt=text))
        a, b = torch.stack(pre), torch.stack(post)
        tensors[lang] = dict(before=a, after=b)
        cosine = torch.nn.functional.cosine_similarity(a, b, dim=-1).mean(0)
        relative = ((b-a).norm(dim=-1) / a.norm(dim=-1).clamp_min(1e-12)).mean(0)
        for layer in range(a.shape[1]):
            records.append(dict(lang=lang, layer=layer, n=len(items),
                                cosine=float(cosine[layer]), relative_change=float(relative[layer])))
    torch.save(tensors, args.out / 'activations.pt')
    pd.DataFrame(records).to_csv(args.out / 'boundary.csv', index=False)
    (args.out / 'provenance.json').write_text(json.dumps(dict(model=cfg.model_name,
        revision=getattr(model.config, '_commit_hash', None), seed=cfg.seed,
        template=tok.chat_template, items=metadata), indent=2))


if __name__ == '__main__':
    main()
