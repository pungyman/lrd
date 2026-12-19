"""Where does a declared E11 edit act: while the model reads the question, or while it writes?

    python scripts/e11_locus.py run results/E11/Qwen2.5-3B-Instruct/3b-te-N-b100-opus-s0 [--n 250]
    python scripts/e11_locus.py report results/E11/Qwen2.5-3B-Instruct/3b-te-N-b100-opus-s0

Two tests on the target language's held-out and MGSM problems, all arms on the same items, in one
HF bf16 model whose edited tensors are swapped in and out between the prompt and the answer:

  base       unedited throughout
  full       edited throughout (the declared state, as scored)
  prefill    edited while it reads the prompt (incl. the logits of the first answer token), then
             unedited while it writes the rest of the answer
  decode     unedited prompt pass, edited answer tokens
  base_en    unedited, the answer forced to start in English (EN_PREFIX after the assistant tag)
  full_en    edited, the same forced English start

If `prefill` keeps most of `full`'s gain over `base`, the edit works on reading; if `decode` does,
it works on writing. If `full_en` beats `base_en` by about as much as `full` beats `base`, the gain
does not depend on answering in the question's language (accuracy, not native accuracy, there).

This is an analysis harness, not the scored read-out: HF sampling with one batch seed per arm, and
a lower token cap (default 2048 vs the eval's 4096), so absolute numbers differ a little from
`e11_score.py`; compare arms with each other, paired by item. Writes <run>/locus/<arm>.jsonl.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

ARMS = ("base", "full", "prefill", "decode", "base_en", "full_en")
EN_PREFIX = "Let me solve this step by step in English.\n\n"
PREFILL_CHUNK = 1024


def load_items(lang: str, n: int | None) -> list[dict]:
    from e11_score import load_suite
    return load_suite("heldout", lang, n) + load_suite("mgsm", lang, n)


class Swapper:
    """Holds the touched tensors in both states on the GPU and copies one set into the model."""

    def __init__(self, hf, model_dir: str, run_dir: Path, ids: list[str]):
        import torch
        from e11.edits import BaseWeights, EditStore
        store = EditStore(BaseWeights(model_dir), run_dir)
        params = dict(hf.named_parameters())
        self.params, self.orig, self.edit = {}, {}, {}
        for name in sorted(store.touched(ids)):
            p = params[name]
            self.params[name] = p
            self.orig[name] = p.detach().clone()
            self.edit[name] = torch.from_numpy(store.current(name, ids)).to(torch.bfloat16).to(p.device)
            assert self.edit[name].shape == p.shape, name
        self.n_changed = sum(int((self.edit[k] != self.orig[k]).sum()) for k in self.params)

    def use(self, edited: bool) -> None:
        import torch
        with torch.no_grad():
            for k, p in self.params.items():
                p.copy_(self.edit[k] if edited else self.orig[k])


def sample(logits, temperature: float, top_p: float, top_k: int):
    import torch
    logits = logits.float() / temperature
    v, ix = torch.topk(logits, top_k, dim=-1)
    probs = torch.softmax(v, dim=-1)
    keep = (probs.cumsum(-1) - probs) < top_p
    probs = torch.where(keep, probs, torch.zeros_like(probs))
    probs = probs / probs.sum(-1, keepdim=True)
    return ix.gather(-1, torch.multinomial(probs, 1)).squeeze(-1)


def generate(hf, tok, texts: list[str], swap: Swapper, pre: bool, dec: bool, *, max_tokens: int,
             dec_cfg: dict, seed: int) -> list[list[int]]:
    """Left-padded batch; the prompt pass with edited weights iff `pre`, answer steps iff `dec`."""
    import torch
    from e11.backends import hf_text_model
    body = hf_text_model(hf)
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
    ids, mask = enc.input_ids, enc.attention_mask
    pos = (mask.cumsum(-1) - 1).clamp(min=0)
    stop = {tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")}
    stop_t = torch.tensor(sorted(stop), device="cuda")
    from transformers import StaticCache
    torch.manual_seed(seed)
    B, L = ids.shape
    # A preallocated cache and mask: a growing DynamicCache copies the whole ~5k-token cache on every
    # step (torch.cat), which made this 10x slower than the weights alone and ran 7B out of memory.
    past = StaticCache(config=hf.config, max_cache_len=L + max_tokens)
    full_mask = torch.zeros(B, L + max_tokens, dtype=mask.dtype, device="cuda")
    full_mask[:, :L] = mask
    toks = torch.zeros(B, max_tokens, dtype=torch.long, device="cuda")
    done = torch.zeros(B, dtype=torch.bool, device="cuda")
    lens = torch.full((B,), max_tokens, dtype=torch.long, device="cuda")
    with torch.inference_mode():
        swap.use(pre)
        for c0 in range(0, L, PREFILL_CHUNK):    # chunked prefill: bounds the MLP's transient memory
            c1 = min(L, c0 + PREFILL_CHUNK)
            o = body(input_ids=ids[:, c0:c1], attention_mask=full_mask[:, :c1], position_ids=pos[:, c0:c1],
                     past_key_values=past, use_cache=True)
        logits = hf.lm_head(o.last_hidden_state[:, -1])
        swap.use(dec)
        last = pos[:, -1]
        for t in range(max_tokens):
            nxt = sample(logits, dec_cfg["temperature"], dec_cfg["top_p"], dec_cfg["top_k"])
            toks[:, t] = nxt
            hit = torch.isin(nxt, stop_t) & ~done
            lens = torch.where(hit, torch.full_like(lens, t), lens)
            done |= hit
            if t % 32 == 31 and bool(done.all()):
                break
            full_mask[:, L + t] = 1
            last = last + 1
            o = body(input_ids=nxt[:, None], attention_mask=full_mask[:, :L + t + 1], position_ids=last[:, None],
                     past_key_values=past, use_cache=True)
            logits = hf.lm_head(o.last_hidden_state[:, -1])
    toks, lens = toks.tolist(), lens.tolist()
    return [toks[i][:lens[i]] for i in range(B)]


def cmd_run_vllm(a) -> None:
    """The same arms on vLLM, by its prefix cache: each chunk of prompts is first run for one token
    under the prompt-pass weights, which leaves their KV blocks cached; the weights are then swapped
    in place WITHOUT clearing the cache and the answers generated, so the prompt KV comes from the
    first set and every answer token from the second. Every arm, base and full included, goes
    through the same two steps, so cached-vs-recomputed numerics (E11_status: job 361) are common to
    all arms. vLLM caches whole 16-token blocks and always recomputes the last prompt token, so the
    final 1-16 prompt tokens (the chat template's assistant header, at most the question's last few
    tokens) run under the answer weights; each request's `num_cached_tokens` is recorded and checked.
    A chunk is sized so that every request's prompt and longest answer fit in the KV cache at once:
    no preemption, which would recompute a prompt under the wrong weights."""
    import torch
    from vllm import SamplingParams
    from e11 import practice as P
    from e11.backends import VllmBackend, chat_wrap, resolve_model_dir
    from e11.edits import BaseWeights, EditStore
    from e11.scoring import score_item
    from e11_score import item_seed
    run_dir = Path(a.run_dir).resolve()
    cfg = json.loads((run_dir / "config.json").read_text())
    ids = json.loads((run_dir / "final.json").read_text())["edits"]
    lang = [l for l in cfg["panel"] if l != "en"][0]
    model_dir = resolve_model_dir(cfg["model"])
    store = EditStore(BaseWeights(model_dir), run_dir)
    names = sorted(store.touched(ids))
    W = {False: {n: store.base[n] for n in names}, True: {n: store.current(n, ids) for n in names}}
    items = load_items(lang, a.n)
    ex = P.mgsm_exemplars(lang)
    be = VllmBackend(model_dir, max_model_len=8192, gpu_memory_utilization=a.gpu_mem, hf_activations=False)
    tok, llm = be.tok, be.llm
    wrapped = chat_wrap(tok, [P.build_prompt(it["question"], lang, ex) for it in items])
    plen = [len(tok(t).input_ids) for t in wrapped]
    cc = llm.llm_engine.vllm_config.cache_config
    capacity = cc.num_gpu_blocks * cc.block_size
    per = max(plen) + len(tok(EN_PREFIX).input_ids) + a.max_tokens + 2 * cc.block_size
    K = max(1, int(0.9 * capacity) // per)
    print(f"{run_dir.name}: edits {ids}, {len(names)} tensors; KV capacity {capacity} tokens, "
          f"longest prompt {max(plen)}, chunk {K}", flush=True)

    def load(edited: bool) -> None:          # in place, and deliberately no prefix-cache reset
        be._inner.load_weights([(n, torch.from_numpy(np.ascontiguousarray(v)).to(torch.bfloat16))
                                for n, v in W[edited].items()])

    out_dir = run_dir / "locus"
    out_dir.mkdir(exist_ok=True)
    flags = {"base": (0, 0, ""), "full": (1, 1, ""), "prefill": (1, 0, ""), "decode": (0, 1, ""),
             "base_en": (0, 0, EN_PREFIX), "full_en": (1, 1, EN_PREFIX)}
    jobs = [(it, s) for s in range(a.seeds) for it in items]
    for arm in a.arms.split(","):
        f = out_dir / f"{arm}.jsonl"
        if f.exists() and not a.force:
            print(f"{arm}: exists, skipping", flush=True)
            continue
        pre, dec, prefix = flags[arm]
        rows, t0 = [], time.time()
        for c0 in range(0, len(jobs), K):
            chunk = jobs[c0:c0 + K]
            texts = [wrapped[items.index(it)] + prefix for it, _ in chunk]
            llm.reset_prefix_cache()
            load(bool(pre))
            llm.generate(texts, SamplingParams(max_tokens=1, temperature=0.0), use_tqdm=False)
            load(bool(dec))
            sps = [SamplingParams(max_tokens=a.max_tokens, temperature=cfg["temperature"], top_p=cfg["top_p"],
                                  top_k=cfg["top_k"], seed=item_seed(s, it["id"])) for it, s in chunk]
            outs = llm.generate(texts, sps, use_tqdm=False)
            for (it, s), o in zip(chunk, outs):
                g = list(o.outputs[0].token_ids)
                text = prefix + o.outputs[0].text
                r = score_item(text, g, lang=lang, gold=it["answer"], max_tokens=a.max_tokens, question=it["question"])
                rows.append({"id": f"{it['id']}#s{s}", "arm": arm, **r, "n_tokens": len(g),
                             "prompt_tokens": len(o.prompt_token_ids), "cached": o.num_cached_tokens, "text": text})
            print(f"  {arm} {len(rows)}/{len(jobs)}  {time.time() - t0:.0f}s", flush=True)
        miss = [r for r in rows if (r["cached"] or 0) < r["prompt_tokens"] - cc.block_size]
        f.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        n = len(rows)
        print(f"{arm}: acc {sum(r['correct'] for r in rows) / n:.3f} native {sum(r['native_correct'] for r in rows) / n:.3f}"
              f" in {lang} {sum(r['out_lang'] == lang for r in rows) / n:.2f} en {sum(r['out_lang'] == 'en' for r in rows) / n:.2f}"
              f" trunc {sum(r['truncated'] for r in rows) / n:.3f}  cache misses {len(miss)}  ({time.time() - t0:.0f}s)", flush=True)
        if miss:
            raise SystemExit(f"{arm}: {len(miss)} prompts were not served from the cache; the arm is invalid")
    llm.reset_prefix_cache()
    load(False)


def cmd_run(a) -> None:
    import torch
    from transformers import AutoTokenizer
    from e11 import practice as P
    from e11.backends import chat_wrap, load_hf, resolve_model_dir
    from e11.scoring import score_item
    run_dir = Path(a.run_dir).resolve()
    cfg = json.loads((run_dir / "config.json").read_text())
    ids = json.loads((run_dir / "final.json").read_text())["edits"]
    lang = [l for l in cfg["panel"] if l != "en"][0]
    model_dir = resolve_model_dir(cfg["model"])
    tok = AutoTokenizer.from_pretrained(model_dir)
    tok.padding_side = "left"
    hf = load_hf(model_dir, json.loads((Path(model_dir) / "config.json").read_text()))
    swap = Swapper(hf, model_dir, run_dir, ids)
    print(f"{run_dir.name}: edits {ids}, {len(swap.params)} tensors, {swap.n_changed} bf16 entries change", flush=True)
    items = load_items(lang, a.n)
    ex = P.mgsm_exemplars(lang)
    wrapped = chat_wrap(tok, [P.build_prompt(it["question"], lang, ex) for it in items])
    order = np.argsort([len(tok(t).input_ids) for t in wrapped])      # similar lengths per batch
    out_dir = run_dir / "locus"
    out_dir.mkdir(exist_ok=True)
    flags = {"base": (0, 0, ""), "full": (1, 1, ""), "prefill": (1, 0, ""), "decode": (0, 1, ""),
             "base_en": (0, 0, EN_PREFIX), "full_en": (1, 1, EN_PREFIX)}
    for arm in a.arms.split(","):
        f = out_dir / f"{arm}.jsonl"
        if f.exists() and not a.force:
            print(f"{arm}: exists, skipping", flush=True)
            continue
        pre, dec, prefix = flags[arm]
        rows, t0 = [], time.time()
        for b0 in range(0, len(items), a.batch):
            idx = order[b0:b0 + a.batch]
            gens = generate(hf, tok, [wrapped[i] + prefix for i in idx], swap, bool(pre), bool(dec),
                            max_tokens=a.max_tokens, dec_cfg=cfg, seed=a.seed + b0)
            for i, g in zip(idx, gens):
                it = items[i]
                text = prefix + tok.decode(g, skip_special_tokens=True)
                r = score_item(text, g, lang=lang, gold=it["answer"], max_tokens=a.max_tokens, question=it["question"])
                rows.append({"id": it["id"], "arm": arm, **r, "n_tokens": len(g), "text": text})
            print(f"  {arm} {min(b0 + a.batch, len(items))}/{len(items)}  {time.time() - t0:.0f}s", flush=True)
        f.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        n = len(rows)
        print(f"{arm}: acc {sum(r['correct'] for r in rows) / n:.3f} native {sum(r['native_correct'] for r in rows) / n:.3f}"
              f" out_lang={lang} {sum(r['out_lang'] == lang for r in rows) / n:.2f} en {sum(r['out_lang'] == 'en' for r in rows) / n:.2f}"
              f" trunc {sum(r['truncated'] for r in rows) / n:.3f}  ({time.time() - t0:.0f}s)", flush=True)
    swap.use(False)


def cmd_report(a) -> None:
    from e11_score import mcnemar_p
    d = Path(a.run_dir) / "locus"
    R = {arm: {r["id"]: r for r in map(json.loads, (d / f"{arm}.jsonl").read_text().splitlines())}
         for arm in ARMS if (d / f"{arm}.jsonl").exists()}
    print(f"{Path(a.run_dir).name}")
    print("| arm | n | accuracy | native | answers in target lang | in English | truncated |")
    print("|---|---|---|---|---|---|---|")
    for arm, rs in R.items():
        v = list(rs.values()); n = len(v)
        tl = sum(r["out_lang"] not in ("en", "?") for r in v) / n
        print(f"| {arm} | {n} | {sum(r['correct'] for r in v) / n:.3f} | {sum(r['native_correct'] for r in v) / n:.3f}"
              f" | {tl:.2f} | {sum(r['out_lang'] == 'en' for r in v) / n:.2f} | {sum(r['truncated'] for r in v) / n:.3f} |")
    print("\nPaired against the unedited arm on the same items (gained/lost, McNemar exact):")
    for arm, ref, metric in [("full", "base", "native_correct"), ("prefill", "base", "native_correct"),
                             ("decode", "base", "native_correct"), ("full_en", "base_en", "correct"),
                             ("full", "base", "correct")]:
        if arm not in R or ref not in R:
            continue
        k = [i for i in R[arm] if i in R[ref]]
        g = sum(R[arm][i][metric] and not R[ref][i][metric] for i in k)
        l = sum(R[ref][i][metric] and not R[arm][i][metric] for i in k)
        print(f"  {arm:8s} vs {ref:8s} {metric:15s} {100 * (g - l) / len(k):+5.1f} pts ± {100 * (g + l) ** .5 / len(k):.1f}"
              f"  ({g}/{l}, p {mcnemar_p(g, l):.2g})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("run_dir")
    r.add_argument("--n", type=int, default=None, help="items per suite (default all: 250 held-out + 250 MGSM)")
    r.add_argument("--arms", default=",".join(ARMS))
    r.add_argument("--batch", type=int, default=32)
    r.add_argument("--max-tokens", type=int, default=2048)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--force", action="store_true")
    r.add_argument("--engine", choices=("vllm", "hf"), default="vllm")
    r.add_argument("--seeds", type=int, default=3, help="vllm: sampling seeds per item, as the scored read-out")
    r.add_argument("--gpu-mem", type=float, default=0.65)
    p = sub.add_parser("report")
    p.add_argument("run_dir")
    a = ap.parse_args()
    if a.cmd == "report":
        cmd_report(a)
    else:
        cmd_run_vllm(a) if a.engine == "vllm" else cmd_run(a)


if __name__ == "__main__":
    main()
