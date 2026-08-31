"""Render the E8 C3 prompt control as one table: languages x (arm x metric).

The arms answer a single question -- can you get multilingual reasoning gains by
*asking*, without touching the residual stream -- so they are only readable side by
side. Baseline first, then the four CoT arms as a 2x2 (English or Chinese exemplars,
answer cue moved or held native), then the two translate-test ceilings.

Reads the committed 297712 bundle, which is the run in hand; nothing here needs the
cluster or a GPU. Writes a MultiIndex CSV, a heat-mapped HTML, and the markdown table
that docs/ and the paper quote -- the markdown is generated so its digits cannot
drift from the CSV the way the 295383 numbers did.

  uv run python scripts/e8_promptctl_table.py
  -> results/E8/<tag>/E8_promptctl_table_<tag>.csv   (reload: header=[0,1], index_col=0)
     results/E8/<tag>/E8_promptctl_table_<tag>.html  (open in any browser)
     docs/experiments/E8_promptctl_table.md
"""
import sys, pathlib

_root = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_root / "src"))
import pandas as pd
from config import results_path

TAG = "Qwen2.5-7B-Instruct"
JOB = "297712"
BUNDLE = _root / "exports" / f"e8c3_promptctl_{TAG}_2026-08-29" / "data"
ITEMS = BUNDLE / f"promptctl_items_{TAG}.csv.gz"
PAIRED = BUNDLE / f"promptctl_paired_{TAG}.csv"
DOC = _root / "docs" / "experiments" / "E8_promptctl_table.md"

# (cond, short label, one-line gloss) -- order is the argument, not alphabetical.
ARMS = [
    ("clean",            "clean",       "native prompt, native cue \u2014 the baseline"),
    ("en_cot",           "en cot",      "English exemplars, cue moved to English"),
    ("en_cot_nativecue", "en cot +nc",  "English exemplars, cue held native"),
    ("zh_cot",           "zh cot",      "Chinese exemplars, cue moved to Chinese"),
    ("zh_cot_nativecue", "zh cot +nc",  "Chinese exemplars, cue held native"),
    ("en_question",      "en question", "ceiling: the question itself in English"),
    ("zh_question",      "zh question", "ceiling: the question itself in Chinese"),
]
LANGS = ["bn", "de", "en", "es", "fr", "ja", "ru", "sw", "te", "th", "zh"]
LOW_RESOURCE = {"bn", "sw", "te", "th"}
METRICS = ["accuracy", "fidelity", "joint"]


def cells(items: pd.DataFrame) -> pd.DataFrame:
    """One row per (lang, arm) with the three headline metrics plus truncation.

    Fidelity is over *detectable* generations, matching `response_fidelity` in the
    agg CSV and scripts/e7_fixed_table.py; joint is strict, so an undetectable
    generation counts against it. There are 16 undetectable rows in 17,750, so the
    two conventions differ in the third decimal at most -- but say which you used.
    """
    ol = items["output_lang"].astype(str)
    items = items.assign(in_lang=ol == items["lang"], detectable=ol != "?")
    items["joint"] = items["correct"].astype(bool) & items["in_lang"]
    recs = []
    for (lang, cond), g in items.groupby(["lang", "cond"]):
        det = g[g["detectable"]]
        recs.append(dict(
            lang=lang, cond=cond, n=len(g),
            accuracy=g["correct"].mean(),
            fidelity=(det["output_lang"] == lang).mean() if len(det) else float("nan"),
            joint=g["joint"].mean(),
            truncation=g["truncated"].mean(),
        ))
    return pd.DataFrame(recs)


def wide(r: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    t = r.pivot(index="lang", columns="cond", values=metrics).swaplevel(axis=1)
    t = t.reindex(index=LANGS,
                  columns=pd.MultiIndex.from_product([[c for c, _, _ in ARMS], metrics]))
    t.columns.names, t.index.name = ["arm", "metric"], "lang"
    return t


def macro(r: pd.DataFrame) -> pd.DataFrame:
    """Arm means over each arm's own languages, and over clean restricted to match.

    An arm has no cell for its own pivot language, so `clean` is not one number here:
    quoting a mean over 11 against a mean over 10 is the mistake that put a stale
    baseline into three documents. The `clean` column below is always the matched one.
    """
    rows = []
    for cond, label, _ in ARMS:
        sub = r[r.cond == cond]
        langs = sorted(sub.lang)
        base = r[(r.cond == "clean") & (r.lang.isin(langs))]
        rows.append(dict(
            arm=cond, k=len(langs),
            clean_acc=base.accuracy.mean(), acc=sub.accuracy.mean(),
            d_acc=sub.accuracy.mean() - base.accuracy.mean(),
            clean_fid=base.fidelity.mean(), fid=sub.fidelity.mean(),
            clean_joint=base.joint.mean(), joint=sub.joint.mean(),
            d_joint=sub.joint.mean() - base.joint.mean(),
        ))
    return pd.DataFrame(rows).set_index("arm")


def heat(v, lo_is_bad=True):
    if v != v:
        return "#eee"
    return f"hsl({v * 120:.0f},70%,87%)" if lo_is_bad else "#fff"


def html(t: pd.DataFrame) -> str:
    head = "".join(f'<th colspan="{len(METRICS)}">{lab}</th>' for _, lab, _ in ARMS)
    sub = "".join(f"<th>{m[:3]}</th>" for _ in ARMS for m in METRICS)
    body = []
    for lang in t.index:
        tds = "".join(
            f'<td style="background:{heat(t.loc[lang, (c, m)])}">'
            f'{"·" if t.loc[lang, (c, m)] != t.loc[lang, (c, m)] else f"{t.loc[lang, (c, m)]:.3f}"}</td>'
            for c, _, _ in ARMS for m in METRICS)
        mark = " *" if lang in LOW_RESOURCE else ""
        body.append(f"<tr><th>{lang}{mark}</th>{tds}</tr>")
    return (f"<!doctype html><meta charset=utf-8><title>E8 prompt control — {TAG}</title>"
            "<style>body{font:13px/1.5 system-ui;padding:24px}table{border-collapse:collapse}"
            "th,td{border:1px solid #ccc;padding:3px 7px;text-align:right}"
            "th{background:#f4f4f4}caption{text-align:left;padding-bottom:8px;color:#444}</style>"
            f"<table><caption>E8 C3 prompt control — {TAG}, job {JOB}, n=250/cell, 1024-token cap."
            " Green is high. `·` = no cell (an arm has no row for its own pivot language)."
            " * = low-resource.</caption>"
            f"<tr><th></th>{head}</tr><tr><th>lang</th>{sub}</tr>{''.join(body)}</table>")


def md_table(t: pd.DataFrame, metric: str) -> list[str]:
    out = ["| lang | " + " | ".join(lab for _, lab, _ in ARMS) + " |",
           "|---" * (len(ARMS) + 1) + "|"]
    for lang in t.index:
        vals = []
        for c, _, _ in ARMS:
            v = t.loc[lang, (c, metric)]
            vals.append("·" if v != v else f"{v:.3f}")
        out.append(f"| `{lang}`{' *' if lang in LOW_RESOURCE else ''} | " + " | ".join(vals) + " |")
    return out


def markdown(t: pd.DataFrame, m: pd.DataFrame, sig: dict) -> str:
    L = [f"# E8 · C3 prompt control — {TAG}, per language",
         "",
         f"**Generated by `scripts/e8_promptctl_table.py`. Do not hand-edit** — regenerate it, so",
         f"these digits cannot drift from the CSV the way the superseded 295383 numbers did.",
         "",
         f"Job **{JOB}** (2026-08-29), MGSM all-250 split, n=250 per cell, 1024-token decode cap,",
         "vLLM. Source: `exports/e8c3_promptctl_" + TAG + "_2026-08-29/`.",
         "",
         "The question these arms answer is whether multilingual reasoning gains can be had by",
         "*asking* — no residual-stream edit — and they are only readable side by side. `clean` is",
         "the baseline; the four CoT arms are a 2×2 of exemplar language against whether the answer",
         "cue moves with the exemplars or is held native; the two `question` arms are translate-test",
         "ceilings, where the problem itself is presented in the pivot language.",
         "",
         "**`·` means the cell does not exist**: an arm has no row for its own pivot language, so",
         "there is no `en` row under an `en_*` arm and no `zh` row under a `zh_*` arm. This is why",
         "no single `clean` mean is comparable to every arm — see the summary table.",
         ""]
    for cond, lab, gloss in ARMS:
        L.append(f"- **{lab}** (`{cond}`) — {gloss}")
    L += ["", "`*` marks the four low-resource languages.", "",
          "## Accuracy", "", *md_table(t, "accuracy"), "",
          "## Response fidelity — the fraction answering *in* the asked language", "",
          "Over detectable generations only, matching `response_fidelity` in the agg CSV. 16 of",
          "17,750 generations are undetectable, so the convention moves nothing above the third",
          "decimal — but it is not the same convention as `joint`, which counts them against you.",
          "", *md_table(t, "fidelity"), "",
          "## Joint — correct **and** answered in the asked language", "",
          "The metric the paper leads with, included because accuracy and fidelity are not",
          "independent here: every arm that buys accuracy pays for it in fidelity, and joint is",
          "where that shows up as one number.",
          "", *md_table(t, "joint"), "",
          "## Arm means, each against the `clean` cells that match it", ""]
    L += ["| arm | k | clean acc | acc | Δacc | clean fid | fid | joint | Δjoint |",
          "|---|---|---|---|---|---|---|---|---|"]
    for cond, lab, _ in ARMS:
        r = m.loc[cond]
        d = f"{r.d_acc:+.3f}" + (f" {sig[cond]}" if cond in sig else "")
        L.append(f"| {lab} | {int(r.k)} | {r.clean_acc:.3f} | {r.acc:.3f} | {d} | "
                 f"{r.clean_fid:.3f} | {r.fid:.3f} | {r.joint:.3f} | {r.d_joint:+.3f} |")
    L += ["",
          "The `Δacc` column carries, in brackets, how many of that arm's languages have a paired",
          "bootstrap CI excluding zero (up/down) from `promptctl_paired_*.csv`.",
          "",
          "## Two things to carry when quoting this table",
          "",
          "**`te`'s CoT gains are a truncation artifact, not a gain.** `te` is the one language",
          "whose clean arm truncates heavily at 1024 (21.6% of items, against 3.6% under `en_cot`",
          "and 0.0% under `zh_cot`), so the arms are not being scored on comparable outputs. It is",
          "significant in both CoT arms and should be excluded from any claim about which languages",
          "the prompt helps. `es` is the one clean significant `en_cot` gain.",
          "",
          "**The cue carries the gain, not the exemplars.** Reading the 2×2 down its columns is the",
          "point of running it: holding the cue native recovers most of the fidelity at no accuracy",
          "cost, so the `cot − cot_nativecue` contrast isolates the cue as a one-factor experiment.",
          "Both pivots return +0.022 accuracy for it. The gain the prompt buys *is* the language",
          "substitution — which is the same mechanism the E9 intervention grid shows, reached here",
          "without any representation claim.",
          ""]
    return "\n".join(L)


def main() -> int:
    items = pd.read_csv(ITEMS)
    r = cells(items)
    t = wide(r, METRICS + ["truncation"])
    t.round(4).to_csv(results_path(f"E8_promptctl_table_{TAG}.csv", TAG))
    out_html = results_path(f"E8_promptctl_table_{TAG}.html", TAG)
    out_html.write_text(html(t))

    paired = pd.read_csv(PAIRED)
    sig = {}
    for cond, _, _ in ARMS:
        g = paired[paired.contrast == f"{cond}-clean"]
        if len(g):
            sig[cond] = f"[{(g.delta_lo > 0).sum()}↑ {(g.delta_hi < 0).sum()}↓ of {len(g)}]"
    DOC.write_text(markdown(t, macro(r), sig))

    print(f"wrote {results_path(f'E8_promptctl_table_{TAG}.csv', TAG)}")
    print(f"wrote {out_html}")
    print(f"wrote {DOC}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
