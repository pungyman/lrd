"""E11 control: can a prompt alone get what an agent's weight edit got? (E11 doc, *Baselines*.)

    python scripts/e11_prompt_baseline.py --run results/E11/Qwen2.5-3B-Instruct/3b-bn-R-s0
    python scripts/e11_prompt_baseline.py --run ... --variants native,instruct_en --sets panel   # a subset

The unedited model, same sampling as the agent (the run's temperature / top_p / top_k / token cap),
scored exactly as `forward` scores (`e11.scoring.score_item` in the question's language), under
three prompts:

- `native`        the harness's own prompt: 8 MGSM worked examples in the question's language, the
                  question, the localized answer cue. Reproducing the run's unedited panel score
                  checks that this script and the harness agree.
- `instruct_en`   the same, plus one English line after the question: "Reason step by step in
                  English, then give the final answer." The cheapest possible "answer in English".
- `exemplars_en`  the 8 worked examples shown in English (questions and solutions), then the
                  question in its own language and the English answer cue: cross-lingual prompting.

on three sets:

- `panel`    the run's own fixed practice panel in its target language, with the harness's
             per-problem seeds, so the numbers sit next to what the agent saw (its unedited pass
             and its declared edit's pass are printed alongside);
- `heldout`  the 250-problem held-out split in that language, at each eval seed;
- `mgsm`     MGSM test in that language, at each eval seed. Same seeds as `e11_score.py`, so
             these compare item for item with the frozen reference and with scored runs.

Results go to `results/E11/<model_tag>/prompt_baselines/<variant>/<set>[_s<seed>].json.gz`
(existing shards are kept, not recomputed), plus a printed table.
"""
from __future__ import annotations

import argparse
import json
import sys
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from e11 import practice as P  # noqa: E402
from e11.backends import Timer, chat_wrap, make_backend, resolve_model_dir  # noqa: E402
from e11.scoring import score_item, summarise  # noqa: E402
from prompts import build_mgsm_prompt  # noqa: E402

import e11_score as S  # noqa: E402

INSTRUCTION_EN = "Reason step by step in English, then give the final answer."
VARIANTS = ("native", "instruct_en", "exemplars_en")


def make_prompt(variant: str, question: str, lang: str, ex_lang: list[dict], ex_en: list[dict]) -> str:
    if variant == "native":
        return P.build_prompt(question, lang, ex_lang)
    if variant == "instruct_en":
        return build_mgsm_prompt({"question": f"{question.strip()}\n{INSTRUCTION_EN}", "lang": lang},
                                 ex_lang, n_shot=len(ex_lang), instr_lang=lang)
    if variant == "exemplars_en":
        return build_mgsm_prompt({"question": question, "lang": "en"}, ex_en, n_shot=len(ex_en), instr_lang="en")
    raise ValueError(variant)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", required=True, help="the agent run to compare with (its panel, decoding, target)")
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--sets", default="panel,heldout,mgsm")
    ap.add_argument("--seeds", default="0,1,2", help="eval seeds for heldout / mgsm")
    ap.add_argument("--engine", choices=["vllm", "mlx"], default="vllm")
    ap.add_argument("--gpu-mem", type=float, default=0.85)
    ap.add_argument("--n", type=int, default=None, help="cap per set: smoke tests only")
    a = ap.parse_args()

    run = Path(a.run).resolve()
    cfg = json.loads((run / "config.json").read_text())
    lang = list(cfg["panel"])[0]
    dec = {k: cfg.get(k, d) for k, d in (("temperature", 0.0), ("top_p", 1.0), ("top_k", 0), ("max_tokens", 4096))}
    tag = cfg["model"].split("/")[-1]
    out_root = ROOT / "results" / "E11" / tag / "prompt_baselines"
    ex_lang, ex_en = P.mgsm_exemplars(lang), P.mgsm_exemplars("en")

    # (set, seed) -> [(id, question, answer, sampling seed)]
    cells: dict[tuple[str, int | None], list[tuple]] = {}
    for st in a.sets.split(","):
        if st == "panel":
            ids = json.loads((run / "panel.json").read_text())["ids"][lang]
            by_id = {p["id"]: p for p in P.load("practice", lang)}
            items = [by_id[i] for i in ids][: a.n]
            # the harness's per-problem seed (Harness.item_seeds), so the native variant reproduces the run
            cells[("panel", None)] = [(p["id"], p["question"], p["answer"],
                                       zlib.crc32(f"{cfg['seed']}:{p['id']}".encode()) & 0x7FFFFFFF) for p in items]
        else:
            items = S.load_suite(st, lang, a.n)
            for sd in (int(x) for x in a.seeds.split(",")):
                cells[(st, sd)] = [(it["id"], it["question"], it["answer"], S.item_seed(sd, it["id"])) for it in items]

    todo = []
    for v in a.variants.split(","):
        for (st, sd), items in cells.items():
            path = out_root / v / (f"{st}.json.gz" if sd is None else f"{st}_s{sd}.json.gz")
            if not path.exists():
                todo.append((v, st, sd, items, path))
    model_dir = resolve_model_dir(cfg["model"])
    if todo:
        kw = {}
        if a.engine == "vllm":
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(model_dir)
            longest = max(len(tok(p).input_ids) for v, st, sd, items, _ in todo
                          for p in chat_wrap(tok, [make_prompt(v, q, lang, ex_lang, ex_en) for _, q, _, _ in items]))
            need = longest + dec["max_tokens"] + 64
            kw = {"max_model_len": max(8192, -(-need // 1024) * 1024), "gpu_memory_utilization": a.gpu_mem,
                  "hf_activations": False}
        be = make_backend(a.engine, model_dir, **kw)
        for v, st, sd, items, path in todo:
            prompts = [make_prompt(v, q, lang, ex_lang, ex_en) for _, q, _, _ in items]
            with Timer() as t:
                gens = be.generate(prompts, max_tokens=dec["max_tokens"], temperature=dec["temperature"],
                                   top_p=dec["top_p"], top_k=dec["top_k"], seeds=[s for *_, s in items])
            rows = []
            for (pid, q, gold, _), g in zip(items, gens):
                r = score_item(g["text"], g["token_ids"], lang=lang, gold=gold, max_tokens=dec["max_tokens"],
                               question=q)
                rows.append({"id": pid, "lang": lang, **r, "text": g["text"]})
            summ = summarise(rows)
            S._write(path, rows, summ, {"suite": st, "lang": lang, "seed": sd, "variant": v,
                                        "seconds": round(t.s, 1), "decoding": dec, "run": run.name})
            print(f"{v:13s} {st:8s} s{sd if sd is not None else '-'}  acc {summ['accuracy']:.3f}  "
                  f"native {summ['native_accuracy']:.3f}  in-{lang} {summ['fidelity']:.3f}  "
                  f"tokens {summ['mean_tokens']:.0f}  {t.s / 60:.1f} min", flush=True)

    # table: one row per (variant, set), seeds pooled
    print(f"\nUnedited {tag}, {lang}, sampled as in {run.name}. accuracy = correct in any language; "
          f"native = correct and in {lang}; in-{lang} = share of answers written in {lang}.\n")
    print(f"| prompt | set | n | accuracy | native | in-{lang} | mean tokens |\n|---|---|---|---|---|---|---|")
    for v in a.variants.split(","):
        for st in a.sets.split(","):
            rows = []
            for p in sorted((out_root / v).glob(f"{st}*.json.gz")):
                rows += S.read_shard(p)["rows"]
            if rows:
                s = summarise(rows)
                print(f"| {v} | {st} | {s['n']} | {s['accuracy']:.3f} | {s['native_accuracy']:.3f} | "
                      f"{s['fidelity']:.3f} | {s['mean_tokens']:.0f} |")
    if "panel" in a.sets.split(","):
        final = json.loads((run / "final.json").read_text()) if (run / "final.json").exists() else {}
        res = [json.loads(p.read_text()) for p in sorted((run / "results").glob("*.json"))]
        base = next((r for r in res if r["lang"] == lang and not r["edits"]), None)
        decl = next((r for r in reversed(res) if r["lang"] == lang and r["edits"] == final.get("edits")), None)
        for name, r in (("agent run, unedited pass", base), (f"agent run, declared edit {final.get('edits')}", decl)):
            if r:
                s = r["summary"]
                print(f"| {name} | panel | {s['n']} | {s['accuracy']:.3f} | {s.get('native_accuracy', float('nan')):.3f} | "
                      f"{s['fidelity']:.3f} | {s['mean_tokens']:.0f} |")


if __name__ == "__main__":
    main()
