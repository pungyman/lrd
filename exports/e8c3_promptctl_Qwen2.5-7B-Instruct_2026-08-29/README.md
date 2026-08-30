# E8-C3 prompt control — Qwen2.5-7B-Instruct, all 250 MGSM problems, 11 languages, en + zh pivots

Everything needed to read this experiment off the cluster. No repo, no model, no GPU: the
CSVs and a `pandas`-only script that prints the headline tables. Exported 2026-08-29 from
SLURM job **297712**, repo `shaanil` @ `47834be`.

**Supersedes `../e8c3_promptctl_Qwen2.5-7B-Instruct_2026-08-26/` (job 295383).** That run is
the same experiment on 10 languages: it dropped `en` entirely, so it has 67 cells to this
one's 71. Its numbers are not wrong, just incomplete — prefer this bundle.

## What the run is

C3 asks the deflationary question the paper has to answer: *how much of the ablation's
accuracy gain do you get by simply asking the model to reason in another language?* No
intervention anywhere — no hooks, no subspace, no activation cache. Seven arms on one A100
via vLLM, decoded at `max_new_tokens=1024`, 8-shot, `PC_SPLIT=all` (all 250 problems, not
the frozen test half — C3 tunes nothing, so there is no hyperparameter to protect).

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

| arm | langs | acc | fidelity | off-target |
|---|---|---|---|---|
| `clean` | 11 | 0.658 | 0.999 | 0.001 |
| `en_cot` | 10 | 0.653 | 0.408 | 0.592 |
| `en_cot_nativecue` | 10 | 0.630 | 0.815 | 0.186 |
| `en_question` | 10 | 0.886 | 0.000 | 1.000 |
| `zh_cot` | 10 | 0.670 | 0.044 | 0.956 |
| `zh_cot_nativecue` | 10 | 0.648 | 0.307 | 0.694 |
| `zh_question` | 10 | 0.810 | 0.000 | 1.000 |

The CoT arms move fidelity by 0.18–0.95 and accuracy by −0.03 to +0.01. Two orders of
magnitude apart. That gap is the whole result: what a prompt buys is language substitution,
not reasoning.

## Files

```
data/promptctl_agg_<tag>.csv       71 rows — per (lang, arm) acc, response_fidelity,
                                   undetectable_rate, truncation_rate, + bootstrap CIs
data/promptctl_paired_<tag>.csv    per pivot arm minus clean, paired on item id, with CI;
                                   which contrast is in the `contrast` column
data/promptctl_items_<tag>.csv.gz  17,750 rows — the per-item record: pred, gold, correct,
                                   output_script, output_lang, reasoning_lang, n_new_tokens,
                                   truncated, the full `output` text, cond, engine
analysis/quicklook.py              prints the tables + the output-language breakdown
provenance/e8_prompt_control.py    the generating script, as run
provenance/e8_prajna.sbatch        the launcher (arms, env, walltime)
MANIFEST.txt                       sha256 of every data file
```

The per-item CSV is gzipped (13 MB → 3.4 MB) and is `.gitignore`d in the repo, so this
bundle is the only copy off the cluster. `pandas.read_csv` reads the `.gz` directly.

**Missing from provenance: the job's own SLURM log.** `hf_sync_results.py` uploads only
`results/scaleout_logs/<tag>.log`, not `slurm_logs/`, so `e8-c3-7b-297712.{out,err}` stayed
on Prajna. To complete the bundle, from the repo root there:
`cp slurm_logs/e8-c3-7b-297712.{out,err} exports/e8c3_promptctl_Qwen2.5-7B-Instruct_2026-08-29/provenance/`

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
   1 of 10 languages (`es`, +0.064); `zh_cot − clean` in 4 of 10. What the prompt buys is
   *language substitution*, not reasoning: `en_cot` goes off-target on 59% of items and
   63% of that lands in **Chinese, not English**. This is the zh-attractor result — it
   shows up under plain prompting, with no representation surgery involved.
3. **Script gates whether a pivot beats the Chinese attractor; it does not choose the
   destination.** Under `en_cot`, Latin-script inputs go 66% en / 34% zh and non-Latin ones
   16% en / 83% zh — so with an English pivot, script decides who wins. Under **both** `zh`
   CoT arms everything goes to Chinese at 97–100%, Latin or not: English itself lands 100%
   `zh`, exactly like Russian. The `zh_*` arms cannot discriminate the two hypotheses,
   because there the pivot *is* the attractor. Do not read them as confirmation.
4. **English resists in the rate, not the destination.** Under `zh_cot_nativecue` English
   goes off-target on 7% of items against `ja` 37% and `bn` 99% — far and away the most
   resistant — yet what does leave goes 100% to Chinese. Clean `en` is 0.892, the model's
   best language, and `zh_cot` pulls it down 0.040 (CI [−0.080, 0.000]), the only language
   that significantly loses. Substitution damages the strongest language.
5. **The `{p}_question` arms are cross-language replicates, not ten measurements.** MGSM is
   parallel, so the pivot translation of problem *i* is the same string for every source
   language: each is one identical 250-prompt workload run ten times under a `lang` label
   that does not touch the prompt. So (a) "all 10 languages positive" is a single ceiling
   read against ten different baselines, not ten independent confirmations, and (b) the
   spread across replicates is a free decode-noise floor — accuracy SD 0.0021 (`en_question`)
   and 0.0034 (`zh_question`), correctness flipping on 2.0% of problems in both. Nothing
   smaller than that is a real effect on this engine.
6. **This job exited `rc=0`.** Its predecessor 295383 exited `rc=1` from the in-job HF sync
   failing on an air-gapped node; that WARN still prints here but no longer sets the return
   code. Sync from the login node with `scripts/prajna/hf_sync_results.py` regardless.

## Regenerating the aggregates

The statistics can be recomputed from the per-item CSV alone, on CPU, no model — but this
needs the repo (the script imports from `src/`):

```bash
gunzip -k data/promptctl_items_Qwen2.5-7B-Instruct.csv.gz
PC_FROM_ITEMS=/path/to/promptctl_items_Qwen2.5-7B-Instruct.csv \
  python scripts/e8_prompt_control.py
```
