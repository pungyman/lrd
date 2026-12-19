"""E12 LoRA, step 3: score trained adapters on the fast path (vLLM with position-gated adapters).

    # the kept read adapter of one cell, on the held-out problems and MGSM, three seeds
    python scripts/e12_lora_score.py --adapters results/E12/Qwen2.5-3B-Instruct/te/read-r16-s0/adapter.pt \
        --sets heldout,mgsm --seeds 0,1,2 --base

    # every checkpoint of a pilot run, on the check questions (which checkpoint generates best?)
    python scripts/e12_lora_score.py --adapters results/E12/.../read-r16-s0-lr1e-4/ckpt-*.pt --sets check

One engine, any number of adapter files of the same model and language. The file says what it is:
a **read** file is scored as the read arm; a **write** file names the read adapter it was trained
on (`base_adapter`), which is loaded with it, and is scored as read plus write (`both`); pass
`--arms` to add the others (`read`, `write` alone). `--base` also scores the model with no adapter,
once, with the same items and seeds, so every comparison is paired.

Items, prompts, sampling, seeds and scoring are `e11_score.score_generation`'s, unchanged: the
held-out 250 and MGSM-250 under the harness's native prompt, the model's own sampling settings,
and a per-item seed that depends only on the eval seed and the problem id. A shard written here is
therefore comparable row by row with the frozen-model and agent-run shards of E11. `check` is the
128 practice questions the trainer used to pick a checkpoint, from the cell's solutions.jsonl.

The gating is `src/e12/vllm_lora.py`; do not trust a number from here on a model for which
`scripts/e12_validate_vllm_lora.py` has not passed.

Writes <adapter dir>/scores/<file stem>/<arm>/<set>_s<seed>.json.gz (base: results/E12/<tag>/<lang>/
base/<set>_s<seed>.json.gz) and appends one line per shard to results/E12/<tag>/<lang>/scores.jsonl.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from e11.backends import Timer, make_backend, resolve_model_dir  # noqa: E402
from e12 import lora  # noqa: E402

_spec = importlib.util.spec_from_file_location("e11_score", ROOT / "scripts" / "e11_score.py")
S = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S)

ARMS = {"read": (True, False), "write": (False, True), "both": (True, True)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--adapters", nargs="+", required=True, help="adapter.pt / ckpt-*.pt files, one model and language")
    ap.add_argument("--sets", default="heldout,mgsm", help="comma-separated: check, heldout, mgsm")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--arms", default=None, help="comma-separated, overrides the default (read file: read; write file: both)")
    ap.add_argument("--base", action="store_true", help="also score the model with no adapter")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--gpu-mem", type=float, default=0.5)
    ap.add_argument("--max-model-len", type=int, default=None)
    ap.add_argument("--n", type=int, default=None, help="cap items per set: smoke tests only")
    a = ap.parse_args()

    files = [Path(f) for f in a.adapters]
    cks = {f: torch.load(f, map_location="cpu") for f in files}
    cells = {(c["config"]["model"], c["config"]["lang"]) for c in cks.values()}
    if len(cells) != 1:
        raise SystemExit(f"the adapters span several cells {sorted(cells)}; score one model and language per call")
    model, lang = next(iter(cells))
    cell_dir = ROOT / "results" / "E12" / model.split("/")[-1] / lang
    model_dir = resolve_model_dir(model)
    gc = json.loads((Path(model_dir) / "generation_config.json").read_text())
    dec = {"temperature": gc.get("temperature", 0.7), "top_p": gc.get("top_p", 0.8), "top_k": gc.get("top_k", 20),
           "max_tokens": a.max_tokens}
    seeds = [int(s) for s in a.seeds.split(",")]

    items = {}
    for st in a.sets.split(","):
        if st == "check":
            rows = [json.loads(l) for l in (cell_dir / "solutions.jsonl").read_text().splitlines() if l.strip()]
            items[st] = [{"id": r["id"], "question": r["question"], "answer": r["answer"]} for r in rows if r["split"] == "check"]
        else:
            items[st] = S.load_suite(st, lang, None)
        items[st] = items[st][: a.n]

    need = a.max_model_len or (10240 if lang == "te" else 8192) + (a.max_tokens - 4096 if a.max_tokens > 4096 else 0)
    be = make_backend("vllm", model_dir, max_model_len=need, gpu_memory_utilization=a.gpu_mem, hf_activations=False)
    from e12.vllm_lora import VllmAdapters
    ad = VllmAdapters(be.llm, n_suffix=lora.suffix_len(be.tok))
    log = open(cell_dir / "scores.jsonl", "a")

    def score(out_dir: Path, label: str, arm: str, extra: dict):
        for st, its in items.items():
            for seed in seeds:
                path = out_dir / f"{st}_s{seed}.json.gz"
                if path.exists():
                    summ = S.read_shard(path)["summary"]
                else:
                    with Timer() as t:
                        rows, summ = S.score_generation(be, st, lang, its, seed, dec)
                    S._write(path, rows, summ, {"model": model, "lang": lang, "suite": st, "seed": seed, "arm": arm,
                                                "decoding": dec, "engine": "vllm", "minutes": round(t.s / 60, 1), **extra})
                    rec = {"adapter": label, "arm": arm, "set": st, "seed": seed, "n": summ["n"], "accuracy": summ["accuracy"],
                           "native_accuracy": summ["native_accuracy"], "in_lang": summ["fidelity"],
                           "mean_tokens": summ["mean_tokens"]}
                    log.write(json.dumps(rec) + "\n")        # once per shard: a rerun that finds it only prints
                    log.flush()
                print(f"{label:44s} {arm:5s} {st:8s} s{seed}  acc {summ['accuracy']:.3f}  native {summ['native_accuracy']:.3f}  "
                      f"in-{lang} {summ['fidelity']:.3f}  tokens {summ['mean_tokens']:.0f}", flush=True)

    if a.base:
        score(cell_dir / "base", "(no adapter)", "base", {})

    for f in files:
        cfg = cks[f]["config"]
        kind = cfg["adapter"]
        if kind == "write":
            if not cfg.get("base_adapter"):
                raise SystemExit(f"{f}: a write adapter with no record of the read adapter it was trained on")
            rd = torch.load(cfg["base_adapter"], map_location="cpu")
            ad.load("read", rd["state"], kind="read", alpha=rd["config"]["alpha"], on=False)
        ad.load(kind, cks[f]["state"], kind=kind, alpha=cfg["alpha"], on=False)
        arms = a.arms.split(",") if a.arms else (["read"] if kind == "read" else ["both"])
        fr = f.resolve()
        label = f"{fr.parent.relative_to(cell_dir)}/{fr.stem}" if fr.is_relative_to(cell_dir) else str(f)
        for arm in arms:
            r, w = ARMS[arm]
            if (r and "read" not in ad.adapters) or (w and "write" not in ad.adapters):
                raise SystemExit(f"{f}: arm {arm!r} needs an adapter this file does not bring")
            ad.set_arm(**{k: v for k, v in (("read", r), ("write", w)) if k in ad.adapters})
            score(f.parent / "scores" / f.stem / arm, label, arm,
                  {"adapter": str(f), "update": cfg.get("update"), "base_adapter": cfg.get("base_adapter")})
        for name in list(ad.adapters):
            ad.unload(name)


if __name__ == "__main__":
    main()
