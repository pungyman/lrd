"""Re-score stored E11 completions with the current answer extractor (`e11.scoring.SCORER`).

    python scripts/e11_rescore.py 'results/E11/Qwen2.5-3B-Instruct/*/eval' 'results/E11/Qwen2.5-3B-Instruct/prompt_baselines'

Rewrites each math shard (`*.json.gz` under the given directories; MMLU and IFEval are skipped,
they do not use it) from the completion text it already holds: no generation is rerun, so this is
a new reading of the same outputs, not a second roll. Every row keeps its previous verdict as
`pred_prev` / `correct_prev` / `native_correct_prev` / `scorer_prev`, and the shard's meta records
the re-score. Shards already at the current scorer are left alone.

The agent's own pass logs (`<run>/results/*.json`) are NOT touched: they are the record of what
the agent was shown. Read them with the scorer recorded in them.
"""
import glob
import gzip
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import e11_score as S  # noqa: E402
from e11 import practice as P  # noqa: E402
from e11.scoring import SCORER, extract_answer, summarise  # noqa: E402
from scoring import is_correct  # noqa: E402


def questions() -> dict:
    Q = {}
    for lang in sorted(set(P.LANG_CODES.values()) - {"te"}):
        for split in ("practice", "heldout"):
            try:
                for p in P.load(split, lang):
                    Q[(lang, p["id"])] = p["question"]
            except FileNotFoundError:
                pass
    for lang in S.MGSM_LANGS:
        for it in S.load_suite("mgsm", lang, None):
            Q[(lang, it["id"])] = it["question"]
    for lang in S.MSVAMP_FILES:
        f = S.EVAL_DIR / f"msvamp_test_{S.MSVAMP_FILES[lang]}.json"
        if f.exists():
            for i, l in enumerate(x for x in f.read_text().splitlines() if x.strip()):
                Q[(lang, f"msvamp-{lang}-{i}")] = json.loads(l)["m_query"]
    for it in S.load_suite("gsm8k", "en", None):
        Q[("en", it["id"])] = it["question"]
    return Q


def main():
    dirs = [d for g in sys.argv[1:] for d in sorted(glob.glob(g))]
    shards = [p for d in dirs for p in sorted(glob.glob(f"{d}/**/*.json.gz", recursive=True))
              if "/mmlu/" not in p and "/ifeval/" not in p]
    Q = questions()
    done = flips = rows_n = 0
    for p in shards:
        d = S.read_shard(Path(p))
        if d["rows"] and d["rows"][0].get("scorer") == SCORER:
            continue
        for r in d["rows"]:
            q = Q.get((r["lang"], r["id"]))
            if q is None:
                sys.exit(f"{p}: no question text for {r['lang']} {r['id']}; refusing a partial re-score")
            pred, how = extract_answer(r["text"], r["lang"], q)
            ok = bool(is_correct(pred, r["gold"]))
            r.update(pred_prev=r["pred"], correct_prev=r["correct"],
                     native_correct_prev=r.get("native_correct"), scorer_prev=r.get("scorer", "shared-v1"))
            flips += ok != r["correct"]
            r.update(pred=pred, correct=ok, native_correct=ok and r["out_lang"] == r["lang"], how=how,
                     scorer=SCORER)
            rows_n += 1
        meta = dict(d["meta"], rescored={"scorer": SCORER, "t": time.time()})
        tmp = p + ".part"
        with gzip.open(tmp, "wt", encoding="utf-8") as f:
            json.dump({"summary": summarise(d["rows"]), "meta": meta, "rows": d["rows"]}, f, ensure_ascii=False)
        os.replace(tmp, p)
        done += 1
    print(f"re-scored {done} shards ({rows_n} rows, {flips} verdicts changed) with {SCORER}; "
          f"{len(shards) - done} already current")


if __name__ == "__main__":
    main()
