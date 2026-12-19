"""E12 LoRA, step 2: train a read or a write adapter on the model's own solutions.

    python scripts/e12_lora_train.py --model Qwen/Qwen2.5-3B-Instruct --lang te --adapter read --seed 0
    python scripts/e12_lora_train.py --model ... --lang te --adapter write --seed 0 \
        --base-adapter results/E12/Qwen2.5-3B-Instruct/te/read-r16-s0/adapter.pt

Design: docs/experiments/E12_reading_vs_reasoning.md, *Method 3*. Needs `e12_lora_data.py` first.

- **read**: on for the whole prompt. Input is the harness's native prompt for the question; the
  target is the model's own correct English solution to the English version of the same problem.
  Alone, it serves Target R (answers come out in English).
- **write**: on for the chat template's closing tokens and every answer token. Trained on top of
  a read adapter that is loaded and **frozen**; the target is the model's own correct solution in
  the question's language (or its checked fallback translation, unless `--no-fallback`). Read plus
  write serves Target N.

For both, one example in five is English question -> own English solution, so English is not
disturbed (there is no language detector; harm is measured on the off-target panel afterwards).
Which solution a question trains on is fixed by the data, not by `--seed`: every seed sees the
same examples and differs only in initialisation, order and dropout.

Recipe (fixed in the design): rank 16, alpha 32, dropout 0.05, every layer, all seven projections;
cross-entropy on the solution tokens; AdamW, no weight decay, peak lr 1e-4 after a 10% warm-up,
cosine to a tenth; 8 examples per update; gradient clipping 1.0; 5 epochs. Ten checkpoints, one
every half epoch, each scored by loss on the `check` questions; the lowest is kept as adapter.pt.
Then the kept adapter generates on the `check` questions (accuracy, language, repetition), because
a low loss does not rule out an adapter that loops when it writes. `--gen-check all` does that at
every checkpoint: the pilot's test of whether lowest loss is also most accurate.

Writes results/E12/<model_tag>/<lang>/<adapter>-r<rank>-s<seed>[-<tag>]/: config.json, log.jsonl,
adapter.pt, summary.json.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
import zlib
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from e11 import practice as P  # noqa: E402
from e11.backends import chat_wrap, resolve_model_dir  # noqa: E402
from e11.scoring import score_item, summarise  # noqa: E402
from e12 import lora  # noqa: E402


def pick(cands: list[dict], qid: str) -> dict:
    """A fixed pseudo-random one of the kept solutions: not the shortest (that would teach terseness),
    and the same for every training seed."""
    return cands[zlib.crc32(f"e12:pick:{qid}".encode()) % len(cands)]


def build_examples(rows: list[dict], split: str, adapter: str, lang: str, tok, ex_lang, ex_en, eos_id: int,
                   fallback: bool, en_ratio: float, n_train: int | None) -> tuple[list[dict], dict]:
    """[{id, kind: 'x'|'en', prompt_ids, target_ids}], plus counts. `x` = the question in its own
    language -> the adapter's target; `en` = English question -> own English solution."""
    rows = [r for r in rows if r["split"] == split]
    if split == "train" and n_train is not None:
        rows = rows[:n_train]
    xs, counts = [], {"questions": len(rows), "no target": 0, "fallback": 0}
    for r in rows:
        if adapter == "read":
            cands = r["en"]
        else:
            cands = r["native"] or ([r["native_fallback"]] if fallback and r.get("native_fallback") else [])
            counts["fallback"] += bool(not r["native"] and cands)
        if not cands:
            counts["no target"] += 1
            continue
        xs.append({"id": r["id"], "kind": "x", "prompt": P.build_prompt(r["question"], lang, ex_lang),
                   "target_ids": pick(cands, r["id"])["ids"]})
    ens = []
    if split == "train" and en_ratio > 0:
        have_en = [r for r in rows if r["en"]]
        have_en.sort(key=lambda r: zlib.crc32(f"e12:en:{r['id']}".encode()))
        for r in have_en[: round(len(xs) * en_ratio / (1 - en_ratio))]:
            ens.append({"id": r["id"], "kind": "en", "prompt": P.build_prompt(r["question_en"], "en", ex_en),
                        "target_ids": pick(r["en"], r["id"])["ids"]})
    exs = xs + ens
    for e, text in zip(exs, chat_wrap(tok, [e["prompt"] for e in exs])):
        e["prompt_ids"] = tok(text, add_special_tokens=False).input_ids
        e["target_ids"] = list(e["target_ids"]) + [eos_id]
        del e["prompt"]
    counts.update({"x examples": len(xs), "en examples": len(ens)})
    return exs, counts


def batch_loss(model, exs: list[dict], gates: dict, n_suffix: int, pad_id: int, device, dtype) -> torch.Tensor:
    """Mean over examples of the mean cross-entropy on that example's solution tokens. The LM head
    runs on the solution positions only: a 6k-token Telugu prompt times a 150k vocabulary is 2 GB."""
    seqs = [e["prompt_ids"] + e["target_ids"] for e in exs]
    Pl, Ll = [len(e["prompt_ids"]) for e in exs], [len(s) for s in seqs]
    T = max(Ll)
    ids = torch.full((len(seqs), T), pad_id, dtype=torch.long, device=device)
    att = torch.zeros((len(seqs), T), dtype=torch.long, device=device)
    for b, s in enumerate(seqs):
        ids[b, :len(s)] = torch.tensor(s, device=device)
        att[b, :len(s)] = 1
    read, write = lora.train_masks(Pl, Ll, T, n_suffix, device, dtype)
    if "read" in gates:
        gates["read"].mask = read
    if "write" in gates:
        gates["write"].mask = write
    h = model.model(input_ids=ids, attention_mask=att).last_hidden_state
    total = 0.0
    for b in range(len(seqs)):
        logits = model.lm_head(h[b, Pl[b] - 1:Ll[b] - 1]).float()
        total = total + F.cross_entropy(logits, ids[b, Pl[b]:Ll[b]])
    # The gates are left set on purpose: gradient checkpointing re-runs each block during backward,
    # and a block recomputed with its adapters gated off is a different graph (torch raises).
    return total / len(seqs)


@torch.no_grad()
def check_loss(model, exs, gates, n_suffix, pad_id, device, dtype) -> float:
    model.eval()
    tot = sum(float(batch_loss(model, [e], gates, n_suffix, pad_id, device, dtype)) for e in exs)
    model.train()
    return tot / max(1, len(exs))


@torch.no_grad()
def gen_check(model, tok, rows, lang, ex_lang, gates, adapter, n_suffix, eos_ids, pad_id, dec, max_new, batch, n) -> dict:
    """Generate on the check questions with the adapters gated as at test time and score as the eval does."""
    model.eval()
    rows = [r for r in rows if r["split"] == "check"][:n]
    texts = chat_wrap(tok, [P.build_prompt(r["question"], lang, ex_lang) for r in rows])
    pids = [tok(t, add_special_tokens=False).input_ids for t in texts]
    order = sorted(range(len(rows)), key=lambda i: len(pids[i]))
    out: dict[int, list[int]] = {}
    for s in range(0, len(order), batch):
        idx = order[s:s + batch]
        gens = lora.generate(model, [pids[i] for i in idx], read=gates.get("read"), write=gates.get("write"),
                             read_on="read" in gates, write_on=adapter == "write", n_suffix=n_suffix,
                             max_new_tokens=max_new, eos_ids=eos_ids, pad_id=pad_id,
                             seeds=[zlib.crc32(f"e12:check:{rows[i]['id']}".encode()) & 0x7FFFFFFF for i in idx], **dec)
        out.update(dict(zip(idx, gens)))
    scored = []
    for i, r in enumerate(rows):
        text = tok.decode(out[i], skip_special_tokens=True)
        scored.append({"id": r["id"], "lang": lang, "text": text,
                       **score_item(text, out[i], lang=lang, gold=r["answer"], max_tokens=max_new, question=r["question"])})
    model.train()
    s = summarise(scored)
    return {"n": s["n"], "accuracy": s["accuracy"], "native_accuracy": s["native_accuracy"], "in_lang": s["fidelity"],
            "truncated": sum(x["truncated"] for x in scored) / max(1, len(scored)),
            "loop": sum(x["loop"] for x in scored) / max(1, len(scored)), "mean_tokens": s["mean_tokens"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--lang", required=True)
    ap.add_argument("--adapter", required=True, choices=["read", "write"])
    ap.add_argument("--base-adapter", default=None, help="write: the trained read adapter (adapter.pt) to stack on")
    ap.add_argument("--solutions", default=None, help="default results/E12/<tag>/<lang>/solutions.jsonl")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=32.0)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=float, default=5.0)
    ap.add_argument("--batch", type=int, default=8, help="examples per update")
    ap.add_argument("--micro", type=int, default=1, help="examples per forward pass (memory)")
    ap.add_argument("--checkpoints", type=int, default=10)
    ap.add_argument("--en-ratio", type=float, default=0.2)
    ap.add_argument("--n-train", type=int, default=None, help="use only the first N panel questions (data curve)")
    ap.add_argument("--max-len", type=int, default=8192, help="skip examples longer than this many tokens")
    ap.add_argument("--no-fallback", action="store_true")
    ap.add_argument("--gen-check", choices=["best", "all", "none"], default="best")
    ap.add_argument("--keep-all", action="store_true",
                    help="save every checkpoint as ckpt-<update>.pt, to be scored afterwards on the fast path (pilot)")
    ap.add_argument("--gen-n", type=int, default=128)
    ap.add_argument("--gen-batch", type=int, default=16)
    ap.add_argument("--gen-max-tokens", type=int, default=1024)
    ap.add_argument("--tag", default="", help="suffix for the output dir (pilot arms)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--no-grad-checkpointing", action="store_true")
    ap.add_argument("--gpu-mem", type=float, default=None,
                    help="cap this process at a fraction of the card (when the card is shared)")
    a = ap.parse_args()
    if a.adapter == "write" and not a.base_adapter:
        raise SystemExit("a write adapter is trained on top of a read adapter: pass --base-adapter")

    tag = a.model.split("/")[-1]
    base = ROOT / "results" / "E12" / tag / a.lang
    out = base / (f"{a.adapter}-r{a.rank}-s{a.seed}" + (f"-{a.tag}" if a.tag else ""))
    if (out / "summary.json").exists():
        raise SystemExit(f"{out} is already finished; remove it or use --tag")
    out.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in Path(a.solutions or base / "solutions.jsonl").read_text().splitlines() if l.strip()]

    device = a.device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    if device == "cuda" and a.gpu_mem:
        torch.cuda.set_per_process_memory_fraction(a.gpu_mem)
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    model_dir = resolve_model_dir(a.model)
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=dtype).to(device)
    model.config.use_cache = False
    eos_id = tok.convert_tokens_to_ids("<|im_end|>")
    eos_ids = {t for t in (eos_id, tok.eos_token_id) if t is not None}
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else eos_id
    n_suffix = lora.suffix_len(tok)
    gc = json.loads((Path(model_dir) / "generation_config.json").read_text())
    dec = {"temperature": gc.get("temperature", 0.7), "top_p": gc.get("top_p", 0.8), "top_k": gc.get("top_k", 20)}

    gates: dict[str, lora.Gate] = {}
    if a.adapter == "write":
        ck = torch.load(a.base_adapter, map_location="cpu")
        bc = ck["config"]
        if bc["adapter"] != "read" or bc["model"] != a.model or bc["lang"] != a.lang:
            raise SystemExit(f"--base-adapter is {bc['adapter']} / {bc['model']} / {bc['lang']}, not this cell's read adapter")
        gates["read"] = lora.inject(model, "read", r=bc["rank"], alpha=bc["alpha"], dropout=0.0)
        lora.load_state(model, "read", ck["state"])
        lora.set_trainable(model, "read", False)
    gates[a.adapter] = lora.inject(model, a.adapter, r=a.rank, alpha=a.alpha, dropout=a.dropout, seed=a.seed)
    params = lora.parameters(model, a.adapter)
    if not a.no_grad_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()

    ex_lang, ex_en = P.mgsm_exemplars(a.lang), P.mgsm_exemplars("en")
    kw = dict(adapter=a.adapter, lang=a.lang, tok=tok, ex_lang=ex_lang, ex_en=ex_en, eos_id=eos_id,
              fallback=not a.no_fallback)
    train, c_train = build_examples(rows, "train", en_ratio=a.en_ratio, n_train=a.n_train, **kw)
    check, c_check = build_examples(rows, "check", en_ratio=0.0, n_train=None, **kw)
    too_long = [e for e in train + check if len(e["prompt_ids"]) + len(e["target_ids"]) > a.max_len]
    train = [e for e in train if e not in too_long]
    check = [e for e in check if e not in too_long]
    if not train or not check:
        raise SystemExit(f"nothing to train or check on: train {c_train}, check {c_check}")
    lens = sorted(len(e["prompt_ids"]) + len(e["target_ids"]) for e in train)
    updates_per_epoch = math.ceil(len(train) / a.batch)
    total = max(1, round(updates_per_epoch * a.epochs))
    warm = max(1, round(0.1 * total))
    marks = sorted({max(1, round(total * k / a.checkpoints)) for k in range(1, a.checkpoints + 1)})
    cfg = {**vars(a), "out": str(out), "device": device, "dtype": str(dtype), "n_suffix": n_suffix, "decoding": dec,
           "params": lora.n_params(model, a.adapter), "train": c_train, "check": c_check,
           "dropped_too_long": len(too_long), "tokens_median": lens[len(lens) // 2], "tokens_max": lens[-1],
           "updates": total, "checkpoint_updates": marks}
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    print(f"[{a.adapter}] {tag} {a.lang} seed {a.seed}: {cfg['params'] / 1e6:.1f}M parameters, {len(train)} training "
          f"examples ({c_train}), {len(check)} check, tokens median {cfg['tokens_median']} max {cfg['tokens_max']}, "
          f"{total} updates, device {device}", flush=True)

    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)

    def lr_at(step: int) -> float:
        if step < warm:
            return a.lr * (step + 1) / warm
        t = (step - warm) / max(1, total - warm)
        return a.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, t))))

    log = open(out / "log.jsonl", "a")
    best = {"loss": float("inf")}
    history = []
    order: list[dict] = []
    t0, run_loss, run_n = time.time(), 0.0, 0
    for step in range(total):
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        opt.zero_grad(set_to_none=True)
        got = 0
        while got < a.batch:
            if not order:
                order = train[:]
                random.shuffle(order)
            micro = [order.pop() for _ in range(min(a.micro, a.batch - got, len(order)))]
            loss = batch_loss(model, micro, gates, n_suffix, pad_id, device, dtype)
            (loss * len(micro) / a.batch).backward()
            run_loss += float(loss.detach()) * len(micro)
            run_n += len(micro)
            got += len(micro)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if step + 1 in marks:
            rec = {"update": step + 1, "epoch": round((step + 1) / updates_per_epoch, 2), "train_loss": run_loss / run_n,
                   "check_loss": check_loss(model, check, gates, n_suffix, pad_id, device, dtype),
                   "minutes": round((time.time() - t0) / 60, 1)}
            if device == "cuda":
                rec["peak_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 1)
            run_loss, run_n = 0.0, 0
            if a.gen_check == "all":
                rec["gen"] = gen_check(model, tok, rows, a.lang, ex_lang, gates, a.adapter, n_suffix, eos_ids, pad_id,
                                       dec, a.gen_max_tokens, a.gen_batch, a.gen_n)
            ck = {"config": {"adapter": a.adapter, "model": a.model, "lang": a.lang, "rank": a.rank, "alpha": a.alpha,
                             "seed": a.seed, "update": step + 1, "base_adapter": a.base_adapter},
                  "state": lora.state(model, a.adapter)}
            if a.keep_all:
                torch.save(ck, out / f"ckpt-{step + 1:04d}.pt")
            if rec["check_loss"] < best["loss"]:
                best = {"loss": rec["check_loss"], "update": step + 1}
                torch.save(ck, out / "adapter.pt")
            history.append(rec)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(json.dumps(rec), flush=True)

    summary = {"best_update": best["update"], "best_check_loss": best["loss"], "history": history,
               "minutes": round((time.time() - t0) / 60, 1)}
    if a.gen_check != "none":
        lora.load_state(model, a.adapter, torch.load(out / "adapter.pt", map_location="cpu")["state"])
        summary["gen_best"] = gen_check(model, tok, rows, a.lang, ex_lang, gates, a.adapter, n_suffix, eos_ids, pad_id,
                                        dec, a.gen_max_tokens, a.gen_batch, a.gen_n)
        print(f"kept update {best['update']} (check loss {best['loss']:.4f}); generating on check: {summary['gen_best']}", flush=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
