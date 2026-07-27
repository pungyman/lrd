# H100 runbook — the E5+E6 ladder run

Everything below is executed by **one command per box** (`scripts/e5_scaleout.py`); this doc
is the morning-of checklist plus the condensed design so you know what you're launching.

---

## 1. What this run is (the design, in brief)

Two questions, one intervention template, five arms.

**Questions.**
1. *E5 (the original bet):* does Zhao et al.'s language-subspace intervention replicate at
   scale, and does **diffPCA** (our instance-level subspace estimator) beat **Algorithm 1**
   where it's supposed to — 7B, the massive-activation regime?
2. *E6 (the Plan-B bet):* was the subspace ever the right lever? E6 varies the **operator**
   (how the edit is applied) instead, plus a control asking whether the effect is
   language-specific at all.

**Template, held constant across every arm:** edit the residual stream on the **prompt pass
only**, in a **mid-layer band** at the model's language/content entanglement trough, with a
top-layer **re-injection band**; λ tuned per arm on **dev only**; all reported numbers from
**test only**.

**The arms** (each contrast isolates one knob of target × operator × dose):

| arm | target | operator | isolates |
|---|---|---|---|
| clean | — | — | baseline |
| alg1 | language-mean span | hard orthogonal projection | the paper's method (incumbent) |
| diffpca | instance-residual PCA | hard projection | the *subspace* lever (+ rank sweep >10) |
| leace | language-mean span | oblique whitened erasure | the *operator/metric* lever |
| wiener | language-mean span | soft SNR shrinkage | the *dose-profile* lever |
| shrink | none | uniform scaling, energy-matched to alg1 | **specificity control** |

**Dose comparability:** operators differ 7–40× in edit size at equal λ, so each arm searches
its own λ grid and every candidate is logged with its **dose** (total edit energy). The
headline readout is the **accuracy-vs-dose frontier** per arm (fidelity alongside), not a
single argmax.

**Models** (7B first — the priority operating point):
`Qwen2.5-7B-Instruct → Qwen2.5-3B → Qwen3-1.7B → Qwen3-4B → Qwen3-8B`, each at the full
profile: subspaces from **n=7500** parallel MATH problems × 11 languages; evaluated on
**MGSM** (11 langs, generative — the low-resource story lives here), **M-MMLU** (10 langs,
MC), **XWinograd** (5 langs, cloze).

**The three possible verdicts (all publishable):**
1. alg1/diffpca beat clean *and* the shrink control → the language-removal story holds; then
   leace/wiener show whether the same gain comes at 10–40× less collateral.
2. shrink matches alg1 at 7B (it was *identical at matched dose* at 1.5B) → the effect is
   substantially nonspecific activation scaling — a reinterpretation of the original paper.
3. diffPCA's 7B head-to-head + rank sweep settle the estimator question (local evidence: its
   handicap is the population choice itself, at every scale, under every operator).

Full specs: [experiments/E5_multibench_intervention.md](experiments/E5_multibench_intervention.md),
[experiments/E6_planb_operators.md](experiments/E6_planb_operators.md); local results so far:
[experiments/E5_results.md](experiments/E5_results.md),
[experiments/E6_results.md](experiments/E6_results.md).

---

## 2. Box requirements

- 1× H100 80GB (largest model is 8B bf16 — comfortable).
- **Disk ≥ 300 GB.** The n=7500 activation caches are big (≈33 GB for a 7B-shaped model,
  ≈150 GB for the full ladder) + HF model weights (~60 GB) + benchmark caches.
- Python ≥ 3.11, git, [uv](https://docs.astral.sh/uv/) (or plain pip), tmux.

## 3. Setup (fresh box → running, ~15 min + downloads)

```bash
# 1. clone (branch: shaanil — everything is committed and pushed there)
git clone https://github.com/MO-DadhichiT-42760/experiments.git LRD
cd LRD
git checkout shaanil

# 2. environment
uv venv && source .venv/bin/activate
uv pip install -e ".[notebooks]"        # notebooks extra = matplotlib for nb09 figures
uv pip install jupyter nbconvert         # the driver runs notebooks headless via nbconvert

# 3. Hugging Face auth (needed for the private parallel-MATH dataset repo)
export HF_TOKEN=<your token>             # or: huggingface-cli login

# 4. construction corpus (11 JSONs, ~106 MB) — either let corpus.load_parallel pull it from
#    the private HF repo MO-AI-Research/LRD-Dataset on first use, or prefetch:
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='MO-AI-Research/LRD-Dataset', repo_type='dataset')"
#    (fallback: clone github.com/MuyuenLP/Language-Reasoning-Disentangle and copy/symlink
#     its data/parallel_multilingual_math into data/ — see data/README.md)

# 5. sanity check
pytest -m "not slow" -q                  # expect ~105 passed in a few seconds
```

## 4. Launch

```bash
tmux new -s ladder
source .venv/bin/activate

# S3 streaming (optional but recommended): pick a run prefix once…
export LRD_S3_URI=s3://<bucket>/LRD/h100-<date>
# …then give the results/figs watcher its own tmux window (decoupled: survives a driver crash)
tmux new-window -t ladder -n s3 'LRD_S3_URI='"$LRD_S3_URI"' scripts/s3_watch.sh'
# and (optional) a milestone ticker for the priority model:
tmux new-window -t ladder -n ms 'scripts/run_milestones.sh Qwen2.5-7B-Instruct 7500'

# Recommended: start with the priority model only; decide about the rest after reading it.
python scripts/e5_scaleout.py --models Qwen/Qwen2.5-7B-Instruct --batch-size 192 --s3-uri "$LRD_S3_URI"

# Full ladder (7B first, then 3B, Qwen3 1.7B/4B/8B):
python scripts/e5_scaleout.py --batch-size 192 --s3-uri "$LRD_S3_URI"
```

Per model the driver now runs, before the E5 notebooks: the **E3 ρ-trough measurement at the
run's n** (nb04 + `scripts/extract_trough.py` → `results/shared/trough_<model>.json`, consumed by all
downstream phases via `E5_TROUGH_JSON` — so band placement is measured, not the n=512 dict or
the 0.6·depth guess), and the **E4 phase-0 geometry gate** for `--e4-models` (default: the 7B).
Both are non-fatal: on failure the chain proceeds with the historical dict/fraction seeding and
says so loudly in the driver output. `--no-measure-trough` restores the old behavior exactly.

Generation batching is env-driven now: the driver exports `E5_EVAL_BATCH=64` /
`E5_EVAL_MAX_BATCH_TOKENS=32768` (flags `--eval-batch-size` / `--eval-max-batch-tokens`), sized
for this box's 94 GB H100 NVL. Local runs without the env keep the old 16 / 4096 defaults.

Per model this runs, in order: **extract** the n=7500 activation cache → **E5 notebooks
06→09** (clean baselines, Alg1 replication, diffPCA head-to-head + rank sweep, figures) →
**E6 scripts** (cache-only geometry/probe screen incl. the full target×operator matrix, then
the behavioral head-to-head clean/alg1/leace/wiener/shrink with per-arm λ grids + dose
logging). Artifacts are model-stamped, so a partial sweep resumes safely; a failed phase
stops only that model's chain.

Useful flags:
- `--extract-only` / `--skip-extract` — split the cache-building step out.
- `--subset` — the local fast profile (2–4 langs, small N): a ~1–2 h end-to-end smoke of the
  whole chain on the H100 before committing to the full run. Worth doing once.
- `--no-e6` — E5 only. `--with-transports` — re-enable the E6 P3 transport ladder (it failed
  its 1.5B gate; off by default).
- `E6_SEARCH=optuna python scripts/e5_scaleout.py ...` — multi-objective (accuracy, fidelity)
  search that also un-freezes the ablate/inject **layer bands** per arm. Recommended as a
  second pass on the 7B alg1-vs-leace pair; keep the default coordinate search for the main
  reported numbers.

## 5. Monitoring

```bash
tail -f results/scaleout_logs/Qwen2.5-7B-Instruct.log        # per-model driver log
tail -f results/E5/Qwen2.5-7B-Instruct/E5_phase3_progress_Qwen2.5-7B-Instruct.log   # live per-language E5 progress
tail -f results/E6/Qwen2.5-7B-Instruct/E6_phase2_progress_Qwen2.5-7B-Instruct.log   # live E6 arms + doses
scripts/run_milestones.sh Qwen2.5-7B-Instruct 7500           # blocking ticker: M1 cache → M2
                                                             # trough → M3 first accs → M4 clean
                                                             # → M5 alg1 → M6/M7 headline CSVs
cat results/shared/trough_Qwen2.5-7B-Instruct.json                  # the measured n=7500 trough
```

With `LRD_S3_URI` set and `s3_watch.sh` running, everything under `results/` and `figs/` (plus
the executed notebooks) mirrors to S3 every 5 min; the activation caches land under
`$LRD_S3_URI/activations/` via the driver's background upload right after each extract.

Rough timing at extract batch 192: extraction ~1–2 h per model; the trough measurement adds
~15–45 min of CPU; the generative MGSM λ-searches dominate the rest. The original **1–2 day**
7B-chain estimate assumed the old eval batch of 16 — at `E5_EVAL_BATCH=64` on the 94 GB NVL it
should land meaningfully faster (plausibly ~1 day). Read the 7B results before deciding whether
the whole ladder is worth the hours.

Things the pipeline checks for you: the massive-activation screen runs per model (angular
diffPCA is automatic); Qwen3 models have no pre-measured ρ-trough, so band placement falls
back to ~0.6·n_layers (fine — `tuning.trough_layer`); MPS-specific memory hygiene is harmless
on CUDA.

## 6. What to look at first (morning-after checklist)

1. `results/E5/Qwen2.5-7B-Instruct/E5_phase3_diffpca_paired_Qwen2.5-7B-Instruct.csv` — the paired diffPCA−Alg1
   deltas (H2/H3): the original bet, settled.
2. `results/E6/Qwen2.5-7B-Instruct/E6_phase2_paired_Qwen2.5-7B-Instruct.csv` — leace/wiener/**shrink** vs alg1 and
   vs clean. **The single most important cell: does shrink still match alg1 at 7B?**
3. `results/E6/*/E6_phase2_searchlog_*.csv` — plot `acc` vs `dose` per cond: the dose–response
   frontier (the headline figure).
4. `results/E6/Qwen2.5-7B-Instruct/E6_phase1_frontier_Qwen2.5-7B-Instruct.csv` at n=7500 — does the probe-level
   ordering (leace ≈ alg1 at ~35× less edit; instance target loses everywhere) hold at the
   full corpus size?
5. Low-resource: `E5_phase3` / MGSM sw-te-th-bn rows — the languages the whole thesis is
   about, finally with headroom at 7B.

## 7. Sync results back

```bash
git add results/ figs/ && git commit -m "H100 ladder: <models>" && git push
python scripts/sync_acts.py push        # optional: upload the n=7500 caches to the HF acts repo
```
