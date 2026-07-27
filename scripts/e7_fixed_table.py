"""Render the E7 fixed head-to-head as a MultiIndex table: languages x (condition x metric).
Writes a CSV (MultiIndex header) + a self-contained heat-mapped HTML. Read-only, no GPU.

  uv run python scripts/e7_fixed_table.py
  -> results/E7_fixedhth_table_<tag>.csv   (reload: pd.read_csv(p, header=[0,1], index_col=0))
     results/E7_fixedhth_table_<tag>.html  (open in any browser)
"""
import sys, pathlib
_root = pathlib.Path("/Users/shaanilpunglia/Projects/LRD"); sys.path.insert(0, str(_root / "src"))
import pandas as pd
from config import results_glob, results_path

TAG = "Qwen2.5-3B-Instruct"
CONDS = [("clean", "no intervention"), ("alg1_paperfixed", "Zhao subspace (Alg1)"),
         ("diffpca_paperfixed", "DiffPCA")]
METRICS = ["accuracy", "fidelity", "joint"]

files = [f for f in results_glob(f"E5_E7_fixedhth_b*_{TAG}.csv") if "_agg_" not in f.name]
df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True).drop_duplicates(
    subset=["model", "task", "lang", "id", "cond"], keep="last")
ol = df["output_lang"].astype(str)
df["in_lang"] = ol == df["lang"]; df["joint"] = df["correct"] & df["in_lang"]

recs = []
for (lang, cond), g in df.groupby(["lang", "cond"]):
    det = g[g["output_lang"].astype(str) != "?"]
    recs.append(dict(lang=lang, cond=cond,
        accuracy=round(g["correct"].mean(), 3),
        fidelity=round((det["output_lang"] == lang).mean(), 3) if len(det) else float("nan"),
        joint=round(g["joint"].mean(), 3)))
r = pd.DataFrame(recs)
t = r.pivot(index="lang", columns="cond", values=METRICS).swaplevel(axis=1)
t = t.reindex(columns=pd.MultiIndex.from_product([[c for c, _ in CONDS], METRICS]))
t = t.rename(columns=dict(CONDS), level=0)
order = r[r.cond == "clean"].set_index("lang")["accuracy"].sort_values(ascending=False).index
t = t.reindex(order); t.columns.names = ["condition", "metric"]; t.index.name = "lang"
t.to_csv(results_path(f"E7_fixedhth_table_{TAG}.csv", TAG))

def color(v):
    return "#eee" if v != v else f"hsl({v*120:.0f},70%,87%)"   # 0 red -> 1 green
disp = [c for _, c in CONDS]
head1 = "".join(f'<th colspan="3" class="grp">{c}</th>' for c in disp)
head2 = "".join("<th>acc</th><th>fid</th><th>joint</th>" for _ in disp)
body = ""
for lang in t.index:
    tds = "".join(
        (lambda v: f'<td style="background:{color(v)}">{"—" if v != v else f"{v:.3f}"}</td>')(t.loc[lang, (c, m)])
        for c in disp for m in METRICS)
    body += f'<tr><th class="lang">{lang}</th>{tds}</tr>\n'

html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>E7 fixed head-to-head — {TAG}</title>
<style>
 body{{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;margin:2rem;color:#1a1a1a}}
 h1{{font-size:1.15rem;margin:0 0 .2rem}}
 .sub{{color:#666;font-size:.85rem;margin-bottom:1.1rem}}
 table{{border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:.86rem;box-shadow:0 1px 3px rgba(0,0,0,.12)}}
 th,td{{border:1px solid #d0d0d0;padding:.32rem .55rem;text-align:center}}
 th.lang{{text-align:left;font-weight:600;background:#f4f4f4}}
 th.grp{{background:#2c2c2c;color:#fff;font-weight:600}}
 thead tr:nth-child(2) th{{background:#ededed;font-weight:600;color:#444}}
 tbody tr:hover td{{outline:2px solid #555;outline-offset:-2px}}
 .note{{color:#555;font-size:.8rem;margin-top:1rem;max-width:62rem;line-height:1.45}}
 code{{background:#f0f0f0;padding:0 .2rem;border-radius:3px}}
</style></head><body>
<h1>E7 local fixed-λ head-to-head — Alg1 vs DiffPCA · {TAG}</h1>
<div class="sub">MGSM, n=250/lang · untuned fixed Zhao schedule (rank 10) · cells heat-mapped by value 0 <span style="background:hsl(0,70%,87%);padding:0 .3rem">red</span> → 1 <span style="background:hsl(120,70%,87%);padding:0 .3rem">green</span></div>
<table><thead>
 <tr><th rowspan="2" class="lang">lang</th>{head1}</tr>
 <tr>{head2}</tr>
</thead><tbody>
{body}</tbody></table>
<div class="note"><b>acc</b> = numeric answer correct (language-agnostic, MGSM scorer) · <b>fid</b> = fraction of
answers emitted in the target language · <b>joint</b> = correct <i>and</i> in-language. Under <i>no
intervention</i>, fidelity is ~1 by construction so joint ≈ acc — that block is the baseline. Rows sorted by
clean accuracy. Only <b>en</b>/<b>zh</b> keep fidelity under intervention; <b>ja</b> is the sole case where
Alg1 holds (0.94) but DiffPCA collapses (0.22, → Chinese). DiffPCA never beats Alg1 on accuracy, and under
joint neither beats no-intervention on any language.</div>
</body></html>"""
results_path(f"E7_fixedhth_table_{TAG}.html", TAG).write_text(html)
print("wrote", f"E7_fixedhth_table_{TAG}.csv", "+", f"E7_fixedhth_table_{TAG}.html")
