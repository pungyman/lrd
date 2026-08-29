# E8-C3 prompt control — Qwen2.5-7B-Instruct, all 250 MGSM problems, en + zh pivots

Everything needed to read this experiment off the cluster. No repo, no model, no GPU: the
CSVs and a `pandas`-only script that prints the headline tables. Exported 2026-08-28 from
Prajna, repo `shaanil` @ `7d1487a`.

## What the run is

C3 asks the deflationary question the paper has to answer: *how much of the ablation's
accuracy gain do you get by simply asking the model to reason in another language?* No
intervention anywhere — no hooks, no subspace, no activation cache. Seven arms, generated
by SLURM job **295383** on one A100 (cn12-dgx) via vLLM 0.7.3 / torch 2.5.1+cu124, decoded
at `max_new_tokens=1024`, 8-shot, `PC_SPLIT=all` (all 250 problems, not the frozen test
half — C3 tunes nothing, so there is no hyperparameter to protect).

| arm | question | exemplars | answer cue |
|---|---|---|---|
| `clean` | native | native | native |
| `{p}_cot` | native | pivot | pivot |
| `{p}_cot_nativecue` | native | pivot | **native** |
| `{p}_question` | **pivot translation** | pivot | pivot |

for pivots `p ∈ {en, zh}`. Languages: `bn de es fr ja ru sw te th zh` (10 — `en` is the
reference, not a target). The `zh_*` arms skip `zh` itself, so 67 (lang, arm) cells ×
250 = **16,750 generations**, all present.

`en_cot_nativecue` exists because `en_cot` moves the exemplars *and* the answer cue, and
the cue is the last token before generation — the strongest single signal of output
language. Holding the cue native separates the two effects.

## Files

```
data/promptctl_agg_<tag>.csv       67 rows — per (lang, arm) acc, response_fidelity,
                                   undetectable_rate, truncation_rate, + bootstrap CIs
data/promptctl_paired_<tag>.csv    57 rows — each pivot arm minus clean, paired on item id,
                                   with CI; which contrast is in the `contrast` column
data/promptctl_items_<tag>.csv.gz  16,750 rows — the per-item record: pred, gold, correct,
                                   output_script, output_lang, reasoning_lang, n_new_tokens,
                                   truncated, the full `output` text, cond, engine
analysis/quicklook.py              prints the three tables + the output-language breakdown
provenance/e8-c3-7b-295383.{out,err}  the job's own log
provenance/e8_prompt_control.py    the generating script, as run
provenance/e8_prajna.sbatch        the launcher (arms, env, walltime)
MANIFEST.txt                       sha256 of every data file
```

The per-item CSV is gzipped (13 MB → 3.4 MB) and is `.gitignore`d in the repo, so this
bundle is the only copy off the cluster. `pandas.read_csv` reads the `.gz` directly.

## Read it

```bash
pip install pandas          # the only dependency
python analysis/quicklook.py            # accuracy / fidelity / truncation / paired deltas
python analysis/quicklook.py --items    # + where the off-target output actually goes
```

## Six things to know before you interpret it

1. **`{p}_question` fidelity is 0.0 by construction.** That arm hands the model the pivot
   translation of the problem, so answering in the pivot is correct behaviour, not drift.
   Its accuracy is the translate-everything upper bound (`sw` +0.672, `te` +0.592 against
   clean); its fidelity number carries no information.
2. **The CoT arms buy almost no accuracy.** `en_cot − clean` has a CI excluding zero in
   1 of 10 languages (`es`, +0.064); `zh_cot − clean` in 2 of 9. What the prompt buys is
   *language substitution*, not reasoning: `en_cot` goes off-target on 59% of items and
   63% of that lands in **Chinese, not English**. This is the zh-attractor result — it
   shows up under plain prompting, with no representation surgery involved.
3. **The job's `rc=1` is the in-job HF sync failing on an air-gapped compute node**
   (`httpx.ConnectError: name resolution`). All seven arms completed; the per-item CSV is
   written before post-processing. Expected, not a fault.
4. **`agg` and `paired` were regenerated at 13:38 on 2026-08-26**, after `7d1487a` fixed a
   raise in the paired-delta path on pivot arms. They are newer than the items CSV by
   design and are consistent with it.
5. **The attractor splits by writing system.** The pooled "63% goes to `zh`" in item 2
   hides a partition that holds in 9 of 9 target languages: Latin-script inputs drift to
   English (`de` 57%, `es` 57%, `fr` 61%, `sw` 93% — pooled 66% en / 34% zh), non-Latin
   ones drift to Chinese (`bn` 83%, `ja` 84%, `ru` 68%, `te` 92%, `th` 93% — pooled 16% en
   / 83% zh). Both arms carry *English* exemplars, so the non-Latin languages are resisting
   an explicit English signal to land in Chinese. Russian is the case that rules out a
   resource-level explanation: Cyrillic, European, well-resourced, 68% → zh, while Swahili
   — the weakest language here at 0.212 clean — goes 93% → en. Replicates in
   `en_cot_nativecue` (Latin 69/29, non-Latin 7/93), on smaller off-target counts. Reproduce
   with `--items` plus a group-by on `output_lang` for `cond == "en_cot"`.
6. **The `{p}_question` arms are cross-language replicates, not ten measurements.** MGSM is
   parallel, so the English translation of problem *i* is the same string for every source
   language: `en_question` is one identical 250-prompt English workload run ten times under
   a `lang` label that does not touch the prompt. 82.8% of its generations are byte-identical
   across the ten; the rest differ only through vLLM's nondeterministic batching. So (a) its
   "all 10 languages positive" is a single ceiling read against ten different baselines, not
   ten independent confirmations, and (b) the spread across those replicates is a free
   decode-noise floor — accuracy SD 0.0021 (en, n=10) and 0.0035 (zh, n=9), correctness
   flipping on 2.0% / 2.4% of problems. Nothing smaller than that is a real effect on this
   engine.

## Regenerating the aggregates

The statistics can be recomputed from the per-item CSV alone, on CPU, no model — but this
needs the repo (the script imports from `src/`):

```bash
gunzip -k data/promptctl_items_Qwen2.5-7B-Instruct.csv.gz
PC_FROM_ITEMS=/path/to/promptctl_items_Qwen2.5-7B-Instruct.csv \
  python scripts/e8_prompt_control.py
```
