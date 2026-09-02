# E8-C3 prompt control — DeepSeek-R1-Distill-Qwen-7B, all 250 MGSM problems, 11 languages, en + zh pivots

Everything needed to read this experiment off the cluster. No repo, no model, no GPU: the
CSVs and a `pandas`-only script that prints the headline tables. Exported 2026-09-02 from
SLURM job **301051**, repo `shaanil` @ `048023b`.

**This is the second model to run C3.** The first is
`../e8c3_promptctl_Qwen2.5-7B-Instruct_2026-08-29/` (job 297712). The two agree on the
finding and disagree on the mechanism's details — see "How this differs from the Qwen2.5-7B
bundle" below, and do **not** put the two on a shared axis: they were decoded differently.

## What the run is

C3 asks the deflationary question the paper has to answer: *how much of the ablation's
accuracy gain do you get by simply asking the model to reason in another language?* No
intervention anywhere — no hooks, no subspace, no activation cache. Seven arms on one L40S
via vLLM, 8-shot, `PC_SPLIT=all` (all 250 problems, not the frozen test half — C3 tunes
nothing, so there is no hyperparameter to protect).

This model is a **reasoning** model, so the registry decodes it at `max_new_tokens=16384`
with sampling per the model card (`temperature=0.6`, `top_p=0.95`) rather than the 1024-token
greedy decode the Qwen2.5-7B run used. Both of those differences matter downstream; both are
recorded in `provenance/`.

| arm | question | exemplars | answer cue |
|---|---|---|---|
| `clean` | native | native | native |
| `{p}_cot` | native | pivot | pivot |
| `{p}_cot_nativecue` | native | pivot | **native** |
| `{p}_question` | **pivot translation** | pivot | pivot |

for pivots `p ∈ {en, zh}`. Languages: all 11 (`bn de en es fr ja ru sw te th zh`). Each pivot
arm skips its own language, where it would be byte-identical to `clean`: so `clean` is
11×250 and the six pivot arms are 10×250 each — **71 cells, 17,750 generations**, all present.

## Headline

| arm | langs | acc | response fid | reasoning fid | off-target |
|---|---|---|---|---|---|
| `clean` | 11 | 0.548 | 0.983 | 0.955 | 0.039 |
| `en_cot` | 10 | 0.532 | 0.779 | 0.797 | 0.232 |
| `en_cot_nativecue` | 10 | 0.536 | 0.817 | 0.835 | 0.197 |
| `en_question` | 10 | 0.822 | 0.000 | 0.000 | 1.000 |
| `zh_cot` | 10 | 0.548 | 0.620 | 0.545 | 0.390 |
| `zh_cot_nativecue` | 10 | 0.547 | 0.789 | 0.761 | 0.226 |
| `zh_question` | 10 | 0.781 | 0.000 | 0.000 | 1.000 |

`clean` covers 11 languages and the pivot arms 10, so **do not subtract this table's `clean` row
from a pivot row** — against the `clean` cells that actually match them, the four CoT arms move
accuracy by +0.009, +0.013, +0.022, +0.022 and fidelity by −0.17, −0.20, −0.19, −0.36. None of
those accuracy numbers clears this run's noise floor (item 1). That gap is the whole result, and
it now replicates on a reasoning model: what a prompt buys is language substitution, not
reasoning.

## Files

```
data/promptctl_agg_<tag>.csv       71 rows — per (lang, arm) acc, response_fidelity,
                                   reasoning_fidelity, undetectable_rate, truncation_rate,
                                   + bootstrap CIs
data/promptctl_paired_<tag>.csv    per pivot arm minus clean, paired on item id, with CI;
                                   which contrast is in the `contrast` column
data/promptctl_items_<tag>.csv.gz  17,750 rows — the per-item record: pred, gold, correct,
                                   output_script, output_lang, reasoning_lang, n_new_tokens,
                                   truncated, the full `output` text, cond, engine
analysis/quicklook.py              prints the tables, the output-language breakdown, the
                                   script split, and the replicate noise floor
provenance/e8_prompt_control.py    the generating script, as run
provenance/e8_prajna.sbatch        the launcher (arms, env, walltime)
provenance/e8-c3-dsr1-301051.{out,err}  the job's own log
MANIFEST.txt                       sha256 of every data file
```

The per-item CSV is gzipped (22 MB → 4.5 MB) and is `.gitignore`d in the repo, so this
bundle is the only copy off the cluster. `pandas.read_csv` reads the `.gz` directly.

**On provenance completeness:** `hf_sync_results.py` uploads `results/scaleout_logs/<tag>.log`
but not `slurm_logs/`, so the job's own `.out`/`.err` had to be copied across by hand. They are
included here. Any future bundle needs the same manual step.

## Read it

```bash
pip install pandas          # the only dependency
python analysis/quicklook.py            # accuracy / fidelity / truncation / paired deltas
python analysis/quicklook.py --items    # + destinations, script split, replicate noise floor
```

## Seven things to know before you interpret it

1. **The decode-noise floor here is ~0.02, not ~0.004.** This run samples; the Qwen2.5-7B run
   was greedy. The two `{p}_question` arms are the same pivot prompts run ten times under ten
   `lang` labels that never reach the prompt, so their spread is a free noise estimate: accuracy
   SD 0.0097 (`en_question`) and 0.0088 (`zh_question`), with **10.8%** and **6.8%** of problems
   not unanimous across the ten replicates — against 2.0% on the greedy Qwen2.5-7B run. Nothing
   smaller than roughly two SD is a real effect on this engine, which puts the entire `en_cot`
   mean delta (+0.009) inside the noise.
2. **`{p}_question` fidelity is 0.0 by construction.** That arm hands the model the pivot
   translation of the problem, so answering in the pivot is correct behaviour, not drift. Its
   accuracy is the translate-everything upper bound (`sw` +0.760, `te` +0.600 against clean);
   its fidelity number carries no information, and its `joint` is 0.0 for the same reason.
3. **The CoT arms buy almost no accuracy.** `en_cot − clean` has a CI excluding zero in 2 of 10
   languages and they point *opposite ways* (`ru` +0.096, `es` −0.056), which is what noise
   looks like; `en_cot_nativecue − clean` is 0 of 10. `zh_cot` is 1 of 10 and `zh_cot_nativecue`
   2 of 10, all up, all small. Meanwhile off-target response rates go 3.9% → 23.2% → 39.0%.
   Two orders of magnitude between what the prompt moves and what it buys.
4. **The pivot wins here; the Chinese attractor does not.** This is the sharpest disagreement
   with Qwen2.5-7B. Under `en_cot`, off-target output lands in **English 87%** of the time and
   Chinese 6%. On Qwen2.5-7B the same arm sent 63% of its off-target output to *Chinese*. So the
   zh-attractor is a property of that model, not of the prompt manipulation, and any claim about
   it needs to name the model.
5. **Script does not gate the destination here either.** Under `en_cot`, Latin-script inputs go
   97% `en` and non-Latin inputs 81% `en` / 11% `zh` — the same winner, a mild rate difference.
   On Qwen2.5-7B non-Latin inputs went 83% to Chinese under the *English* pivot. The `zh_*` arms
   still cannot discriminate the two hypotheses, because there the pivot *is* the attractor.
6. **`reasoning_lang` is the column this model adds.** It is a reasoning model, so the language
   of the chain of thought is separately measurable from the language of the answer, and the two
   come apart: under `zh_cot` the CoT follows the pivot further than the answer does (reasoning
   fidelity 0.545 against response fidelity 0.620). `th` is the standing oddity — its *clean*
   reasoning fidelity is 0.613 while its clean response fidelity is 0.899, so the model answers
   in Thai without thinking in it, before any manipulation is applied.
7. **This job exited `rc=0`** in 3 h 26 m on `cn44-l40`. The `WARN: HF results sync failed` line
   in the log is the in-job sync hitting an air-gapped compute node; it no longer sets the return
   code. Sync from the login node with `scripts/prajna/hf_sync_results.py` regardless.

## How this differs from the Qwen2.5-7B bundle

Do not put the two runs on a shared axis. They differ in **two** ways at once:

| | Qwen2.5-7B (297712) | DeepSeek-R1-Distill-Qwen-7B (301051) |
|---|---|---|
| decode cap | 1024 | 16384 |
| sampling | greedy | `temperature=0.6, top_p=0.95` |
| worst truncation | `te` clean at **21.6%** | `te` clean at 9.6%, everything else <5% |
| clean macro acc | 0.658 | 0.548 |
| `sw` clean acc | 0.208 | **0.064** |

The cap change is a fix, not a confound within this run: at 1024 the Qwen2.5-7B `te` CoT
"gains" were an artifact of the clean arm truncating five times as often as the CoT arms, and
at 16384 that artifact is gone. But it does mean a `clean` accuracy difference between the two
tables is not a model comparison. Note also, and carry the same caveat with it, that the
reasoning distill scores **0.064** on clean Swahili against Qwen2.5-7B-Instruct's 0.208 — the
lowest clean cell in either table by a wide margin, and not something the cap change explains.

## Regenerating the aggregates

The statistics can be recomputed from the per-item CSV alone, on CPU, no model — but this
needs the repo (the script imports from `src/`):

```bash
gunzip -k data/promptctl_items_DeepSeek-R1-Distill-Qwen-7B.csv.gz
PC_FROM_ITEMS=/path/to/promptctl_items_DeepSeek-R1-Distill-Qwen-7B.csv \
  python scripts/e8_prompt_control.py
```

The per-language table the docs quote is regenerated from this bundle with:

```bash
python scripts/e8_promptctl_table.py --tag DeepSeek-R1-Distill-Qwen-7B
```
