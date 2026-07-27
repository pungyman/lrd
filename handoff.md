# E7 execution handoff — non-thinking tier, MGSM-only, on a g6e.4xlarge (1 × L40S 48 GB)

You are running **E7 (DiffPCA × operator)** on a **g6e.4xlarge** (1× L40S 48 GB, 16 vCPU, 128 GB RAM),
on the **7 non-thinking models**, evaluating **MGSM only**. This is the cheap validation tier (greedy
decode, no thinking variance) — it lands and validates the whole pipeline before the expensive
reasoning tier. This doc is the setup checklist + what to watch + how to diagnose, and doubles as the
brief for a Claude Code CLI session babysitting the run.

- **Design:** [docs/experiments/E7_diffpca_x_operator.md](docs/experiments/E7_diffpca_x_operator.md)
- **Pre-execution Q&A (what/why, the 5 departures):** [docs/experiments/E7_pre_execution_qna.md](docs/experiments/E7_pre_execution_qna.md)
- **Driver (THIS box):** [scripts/run_e7_singlecard.sh](scripts/run_e7_singlecard.sh) — sequential, one model at a time.
- **Multi-GPU driver (NOT this box):** [scripts/run_e7_multigpu.sh](scripts/run_e7_multigpu.sh) + its own
  [handoff_g5_multigpu.md](handoff_g5_multigpu.md). That doc describes a **4-GPU RAM-budgeted pool**;
  almost none of its sizing advice transfers here. **Do not follow it on this box.**

## 0. TL;DR

```bash
tmux new -s e7
source .venv/bin/activate
export E5_TASKS=mgsm                                                  # MGSM-only, every phase
scripts/run_e7_singlecard.sh --pull-only --tier non-thinking          # stage ~215 GB, verify, exit
scripts/run_e7_singlecard.sh --no-pull Qwen/Qwen2.5-1.5B-Instruct --subset   # smoke + TIME IT
scripts/run_e7_singlecard.sh --no-pull --tier non-thinking 2>&1 | tee results/scaleout_logs/driver.log
```
The driver syncs the banked n=7500 caches from S3, **hard-fails** if any cache or sidecar is missing,
sizes the eval batch from the detected VRAM, then runs the 7 models **one after another**.

## 1. Why this box is simpler than the g5 (read before touching knobs)

The g5 doc's central idea — a **RAM-budgeted GPU pool**, an idle 4th GPU by design, `HEADROOM_GB` —
**does not exist here.** This driver is sequential: one model, one GPU, one process at a time.

That removes the constraint that dominated the g5 run. The fp32 activation caches are held
**CPU-resident** for the whole P3/P4 run (14–43 GB each), but only **one at a time**: the worst case is
Llama or Mistral at ~43 GB plus ~10 GB of interpreter/torch host context ≈ **53 GB of your 128 GB**.
RAM is not binding. Do not port `HEADROOM_GB` reasoning from the other doc.

**What IS worth knowing about this box:**

- **1× L40S 48 GB.** Largest weight is Llama-3.1-8B (~16 GB bf16). The driver auto-sizes the eval batch
  from detected VRAM — 48 GB lands on **32 / 16384**. You do not need to pass a flag. (`EVAL_BATCH` /
  `EVAL_MAX_TOKENS` override it; an explicit `--eval-batch-size` also wins.)
- **16 vCPU, all of it to one model.** The estimator builds (`np.cov` / `eigh`, float64, in
  `src/operators.py`) are **CPU-only by design** — a lane sitting at 0% GPU while burning CPU is
  *normal*, not a stall. For reference the g5 pool gave each of its 4 lanes only 12 threads, so
  per-model CPU here is *better*, not worse.
- **Sequential is the cost.** Seven models run back-to-back with no overlap. That, not RAM, is what
  sets wall-clock.

## 2. What this run produces (per model)

Chained per model, all artifacts model-stamped (`<tag> = id.split('/')[-1]`):

| phase | what | key artifacts |
|---|---|---|
| **P1** trough | E3 ρ trough at n=7500 (band seed) | `results/shared/trough_<tag>.json` |
| **P3** head-to-head (nb08) | diffpca−alg1 (H2) + **the unified retuned rank sweep** (λ re-tuned per rank, both sides of 10, all langs — **the dominant cost**) + r\* | `results/E5/<tag>/E5_phase3_diffpca_{paired,rankcurve,searchlog}_<tag>.csv` |
| **P4** operators×DiffPCA (e6_phase2) | full matrix incl. the **2 raw crosses**, best-λ verdict | `results/E6/<tag>/E6_phase2_{items,agg,paired,crossverdict,searchlog}_<tag>.csv` |

> **MGSM-only is deliberate (`E5_TASKS=mgsm`).** Every E7 headline reads MGSM — H2's low-resource edge,
> H4/H5, the G0 floor, the Zhao Table-1 map — and the retuned rank sweep was already MGSM-gated. The
> variable is resolved **once**, in [src/benchmarks.py](src/benchmarks.py), so nb06/nb07/nb08 **and**
> `e6_phase2_behavioral.py` narrow together. What you give up is E5's *breadth* arm: M-MMLU's `sw te bn`
> coverage and the knowledge-MC modality. It does **not** speed up the rank sweep (MGSM-only either
> way). A typo in `E5_TASKS` raises at import — an empty task set would evaluate nothing and look like
> a fast, successful run. **If the human has not exported it, ASK — do not assume.**

> **The E6 P0/P1 cache screen (`e6_phase01_operators.py`) is NOT in this run.** It is opt-in
> (`--with-screen`), and off. It gated nothing (it ran *after* the eval its verdict would prune), **no
> code reads its artifacts**, and it hardcodes `n_samples=512` — a second cache that is **not banked**,
> whose absence sends `load_or_extract_acts(device="cpu")` into a CPU re-extraction, i.e. a hang. Do
> not re-enable it. Its absence does not affect H2/H3/H4/H5 or any headline.

The 5 E7 departures baked in: unified retuned rank sweep, raw-DiffPCA crosses, dose dropped from the
headline (`E6_LADDER_K=1`), R1-14B native bf16 (reasoning tier only), the wrappers.

> **P0 / G0 is NOT automated.** No driver calls `scripts/smoke_model.py`. The real chain is
> **nb04 + `extract_trough.py`** (P1 — non-fatal; on failure band seeding falls back to the dict /
> 0.6·depth) → **nb06/07/08/09** → **`e6_phase2_behavioral.py`** (P4). Qwen2.5-7B additionally runs
> `e4_phase0_geometry.py` (it is the default `--e4-models`) — that is **a gate, not a dependency**: a
> nonzero rc there does not stop the chain. Do **not** grep the logs for a G0 verdict and do not report
> the run broken when you find none. G0 is a **manual post-step** (§8).

> **The run is NOT resumable.** There is no skip-if-exists logic: re-invoking the driver **re-runs
> every phase from scratch** for the models you pass. Only the S3 sync and the model-stamped CSV
> filenames are idempotent. Re-run a failed model **by name**, not the whole tier. (The driver's own
> header used to claim otherwise; that was wrong and is fixed.)

## 3. Instance requirements (g6e.4xlarge)

- **GPU:** 1× L40S 48 GB. Auto-sized eval batch = 32/16384. VRAM is comfortable.
- **System RAM: 128 GB** — ample, because only one ~43 GB cache is resident at a time (§1).
- **DISK ≥ 350 GB on the volume holding the repo.** The #1 setup trap, and it spans **two
  filesystems**: the n=7500 caches (**~215 GB**) plus the benchmark cache (`BENCH_CACHE_DIR` is pinned
  to `<repo>/data/benchmarks` — it is **not** in `HF_HOME`) land on the **repo** volume, while the bf16
  model weights (**~70 GB** for the 7 non-thinking models) land in `~/.cache/huggingface` (or
  `$HF_HOME`). A g6e's fast NVMe instance store (~950 GB) is **not mounted by default** on EC2 and is
  **not exposed at all** on SageMaker-managed instances — so on SageMaker this must be EBS you
  provisioned up front. Check `df -h .` **and** `df -h ~` **before** the pull; a mid-pull ENOSPC leaves
  a truncated cache.
- Python ≥ 3.11, `git`, `tmux`, **AWS CLI** (S3 pull), `HF_TOKEN`.
- *(Aside, not this run: the reasoning tier plausibly fits this box — R1-14B is ~30 GB bf16 in 48 GB,
  and its ~81 GB fp32 cache fits 128 GB RAM with ~47 GB to spare. Untested and tight. **Do not start
  it without the human's explicit go.**)*

## 4. Setup (fresh box → ready)

```bash
# 0) DISK FIRST.
df -h . ~                     # need >=350 GB free where the repo lives; check ~ separately
lsblk                         # EC2 only: an unmounted ~950 GB nvme can be mounted and used
# e.g.: sudo mkfs -t xfs /dev/nvme1n1 && sudo mkdir -p /mnt/data && sudo mount /dev/nvme1n1 /mnt/data
#       sudo chown $USER:$USER /mnt/data && export HF_HOME=/mnt/data/hf && cd /mnt/data
# On SageMaker there is no instance store to mount — resize the space/volume instead.

git clone https://github.com/MO-DadhichiT-42760/experiments.git LRD && cd LRD
git checkout shaanil

python -m venv .venv && source .venv/bin/activate
# torch is pinned only as ">=2.1" with no index — on a fresh box confirm you get a CUDA build,
# NOT the CPU wheel. If torch.cuda.is_available() is False, reinstall from the cu12x index.
pip install -e ".[notebooks,dev]"      # notebooks = matplotlib (nbconvert figures); dev = pytest
pip install jupyter nbconvert          # the driver executes nb06-09 headless

export HF_TOKEN=<token>
export E5_TASKS=mgsm                   # MGSM-only. Put this in the tmux shell BEFORE the driver.

# AWS creds for the private bucket: SageMaker -> execution role needs s3:GetObject on
# echome-tts-project; bare EC2 -> `aws configure` or AWS_ACCESS_KEY_ID/AWS_SECRET_ACCESS_KEY.

python -c "import torch; print('cuda', torch.cuda.is_available(), torch.cuda.device_count())"  # -> True 1
pytest -m "not slow" -q                # expect all green (166 passed, 1 skipped)
```

> **This driver has NO dataset warmup gate.** The multigpu driver warms + hard-fails on every benchmark
> before dispatch; the single-card one does not. With `E5_TASKS=mgsm` you no longer need the
> Global-MMLU terms, but a bad `HF_TOKEN` or an MGSM load failure would otherwise surface **inside the
> first model, after GPU time is spent**. Warm it manually once — it takes seconds:
> ```bash
> python -c "
> import sys; sys.path.insert(0,'src')
> from config import Config
> from benchmarks import TASKS, eval_languages, load_benchmark
> cfg = Config(n_samples=7500)
> for t in TASKS:
>     for l in eval_languages(t, cfg):
>         load_benchmark(t, l, 'test', cfg=cfg, n_shot=(8 if t=='mgsm' else 0)); print('warm', t, l)
> "
> ```

## 5. Launch

```bash
tmux new -s e7
source .venv/bin/activate
export E5_TASKS=mgsm

# 1) Stage the caches once (idempotent `aws s3 sync`; verifies, then exits before dispatch).
#    It HARD-FAILS if any .pt or .meta.json sidecar is missing — a missing cache does NOT skip work,
#    load_or_extract_acts() falls through to a fresh extraction despite --skip-extract.
scripts/run_e7_singlecard.sh --pull-only --tier non-thinking

# 2) Smoke on the smallest model — and TIME IT (§6 ETA).
time scripts/run_e7_singlecard.sh --no-pull Qwen/Qwen2.5-1.5B-Instruct --subset

# 3) The real run.
scripts/run_e7_singlecard.sh --no-pull --tier non-thinking 2>&1 | tee results/scaleout_logs/driver.log
```

> **The smoke is NOT 10–20 minutes.** `--subset` shrinks the eval corpus (langs / N) but **not the
> tuning budget** — the driver still forces `--search optuna` × 40 trials for the §3 head-to-head and
> `E5_N_DEV_GEN=125` everywhere. Budget **~1–2 h**. To actually shorten it, aim at the right knob: the
> **rank sweep already uses the cheap coordinate search** (`E7_RANK_SEARCH`, default `coordinate`), so
> `--search`/`--n-trials` do **not** touch it. The levers that shrink the rank sweep are
> **`--n-dev-gen 24`** and **`E7_RANK_GRID=1,5,10,20`** (trims the 11-rank grid; recorded as
> `grid_reduced` in the artifact, never silent). `--search coordinate --n-trials 5` only shortens the
> head-to-head.
> Also: `unset E5_FULL` if it is exported in your shell — the driver pops it, but an old shell that
> exports it would otherwise have silently upgraded the smoke to the multi-day full profile.

**Flags.** Value flags work in **both** forms (`--eval-batch-size 8` and `=8`). Bare words are HF model
ids. A mistyped `--tier` **errors** (it used to silently expand to all 13 models — a ~500 GB pull).
Passing both `--tier` and a model id errors. Env knobs: `E5_TASKS`, `EVAL_BATCH`/`EVAL_MAX_TOKENS`
(override the VRAM-derived 32/16384), `E7_RANK_SEARCH`, `E7_RANK_GRID`, `E5_N_DEV_GEN`, `E6_LADDER_K`.

## 6. Monitoring — TWO logs here, not three

The single-card driver `exec`s `e5_scaleout.py`, so **the driver pane IS e5_scaleout's stdout**. There
are no `[dispatch]`/`[done]` lines and no scheduler banner — those belong to the multigpu pool. Do not
go looking for them.

```bash
# 1) DRIVER stdout (the tmux pane, or driver.log if you tee'd it). Contains ONLY: the target-model +
#    cache-presence banners, the `=== <model> ... ===` per-model banner, per-phase `rc=` lines, the
#    trough verdict, and the final `=== summary ===`. A bare `Killed` HERE = the e5_scaleout parent
#    was OOM-killed (unlikely on this box — see §1). There are NO tracebacks in this stream.
tail -f results/scaleout_logs/driver.log

# 2) *** THE REAL ERRORS LIVE HERE. *** e5_scaleout `_run()` redirects EVERY subprocess's
#    stdout+stderr into this file: nbconvert cell tracebacks, CUDA OOM, phase banners.
#    When a phase reports rc=1, this is the file to read.
tail -f results/scaleout_logs/<tag>.log

# Live per-phase progress sidecars (the best signal that the run is ALIVE and advancing):
tail -f results/E5/<tag>/E5_phase3_progress_<tag>.log     # P3 incl. the rank sweep, per language
tail -f results/E6/<tag>/E6_phase2_progress_<tag>.log     # P4 arms

watch -n5 nvidia-smi          # ONE GPU. 0% util while CPU is pegged = a normal estimator build (§1)
free -g                       # watch "available", not "free" (page cache is not pressure)
df -h . ~                     # BOTH filesystems (caches vs HF weights)
ls -t results/*/*/*.csv | head    # newest artifacts landing
```
**Expect P3 (nb08) to dominate wall-clock** — the retuned rank sweep is 11 ranks × 11 langs × 2
(DiffPCA + retuned random floor) × a dev λ-search each.

**ETA — measure, don't extrapolate from the g5 doc.** Its 10–16 h figure came from a **4-GPU pool** and
does not transfer. The honest anchor: seven models run **sequentially**; per model the L40S is roughly
2× an A10G and MGSM-only trims the eval corpus, but the rank sweep is unchanged. That lands somewhere
around **~15–25 h for the tier, ±2×** — treat that as a guess until the 1.5B smoke gives you a real
per-model number to multiply. **Time the smoke and report the extrapolation.**

**Cost:** roughly **$2–3/hr** for a g6e.4xlarge (verify the exact SageMaker rate — it is above the EC2
on-demand price). Lower hourly than the g5 box, so even a longer wall-clock may cost less overall.

## 7. Diagnosing common failures

| symptom | likely cause | action |
|---|---|---|
| `CUDA out of memory` | eval batch too large | re-run that model with `EVAL_BATCH=16 EVAL_MAX_TOKENS=4096`. The 32/16384 default is VRAM-derived, not tuned. |
| log ends in a bare **`Killed`**, no traceback | system-RAM OOM | surprising here (§1) — check `free -g` and report it. Something else is holding RAM. |
| a phase prints `rc=1` | that phase's chain failed | driver stdout tells you *which* phase; the **traceback is in `results/scaleout_logs/<tag>.log`**. |
| cache **MISS** / sidecar MISSING at startup | S3 pull incomplete | the driver **hard-fails** here on purpose. Re-run `--pull-only` (sync resumes). Never `--no-pull` past it. |
| `ValueError: E5_TASKS=... names unknown task(s)` | typo in `E5_TASKS` | it fails at import by design. Valid: `mgsm`, `mmlu`, `xwinograd`. |
| `FAIL`/exception on an mgsm load | `HF_TOKEN` unset or dataset unreachable | run the §4 manual warmup; this driver has no pre-dispatch gate. |
| nbconvert cell error | a real bug in P1/P3 for that model | traceback in **`<tag>.log`**; **only that model's chain stops**, the rest continue. Report the failing cell. |
| `NoCredentialsError` / S3 403 | AWS creds/role missing bucket access | fix creds (§4). |
| GPU at 0% for >30 min | CPU-bound estimator build (**normal** — §1), or a stall | check CPU is busy (`top`) and that `E5_phase3_progress_<tag>.log` is still advancing. Both idle = a real stall. |

## 8. Done when

- Each model has `results/E5/<tag>/E5_phase3_diffpca_paired_<tag>.csv` (H2) + `..._rankcurve_<tag>.csv` (spans
  all 11 ranks, each row carrying its own `lam`) + `results/E6/<tag>/E6_phase2_paired_<tag>.csv` +
  `E6_phase2_crossverdict_<tag>.csv` (the best-λ rung −1 verdict).
- Driver printed `=== summary ===` with every model `ok` (not a phase `rc=1`).
- **G0 checked MANUALLY** (it is not automated — §2): per model, either run
  `scripts/smoke_model.py --model <id>`, or eyeball the clean hi-resource (en/de/es/fr) MGSM mean in
  `results/E5/<tag>/E5_phase1_clean_agg_<tag>.csv` against the ≥0.4 floor. A floored clean baseline is a
  template/parse mismatch — **a real finding to report, not a pass**.
- Every artifact carries **MGSM rows only**. That is expected here — not a truncated run.
- First reads: `E5_phase3_diffpca_paired_*` (diffpca−alg1, low-resource sw/te/th/bn) and
  `E6_phase2_paired_*` (leace/wiener/crosses − alg1 — does a gentle operator beat the hard projection?).

## 9. For the Claude Code babysitter — scope & guardrails

**Your job:** watch the run, report progress in plain terms, and diagnose *operational* problems
(GPU/RAM/disk/runtime errors). You are ops support, **not** a scientist rewriting the experiment.

**Do:**
- Tail the two logs in §6; run `nvidia-smi`, `free -g`, `df -h`; read tracebacks and explain them.
- Distinguish **system-RAM OOM** (bare `Killed`) from **VRAM OOM** (`CUDA out of memory`) — different
  causes, different fixes (§7).
- Report which model and which phase the run is in, and — since it is sequential — **how many of the 7
  remain**. Flag when P3's rank sweep is the bottleneck.
- **Cost clock:** this box bills ~$2–3/hr. State elapsed wall-clock and rough spend in each status
  update, unprompted. After the smoke, give a real per-model ETA instead of the §6 guess.
- **Stall detection:** if the progress sidecar has not advanced in ~45 min AND the GPU is at 0% AND
  nothing is burning CPU, say so — that is a hang. GPU at 0% *with* CPU pegged is a normal estimator
  build (§1); do not report that as a stall.
- **On completion:** say so immediately and prominently, remind the human the box is still billing, and
  summarize the §8 checks. Then **stop and wait** — do not start the reasoning tier.

**Do NOT (without the human's explicit OK):**
- Edit any methodology — λ grids, ranks, the arm set, the read-out, gates, fidelity handling, or
  `E5_TASKS`. If a number looks wrong or an arm is missing, **surface it**; never "fix" results or
  silently patch code.
- Change model precision, re-extract caches, or alter `E6_LADDER_K` / `E7_RANK_*` mid-run.
- Follow [handoff_g5_multigpu.md](handoff_g5_multigpu.md) — different box, different driver. Its
  `HEADROOM_GB` / `NGPU` / idle-GPU guidance is meaningless here and its ETA is wrong.
- Start the reasoning tier because "it fits" (§3 aside). It is untested on this box.
- Commit, push, or upload results; delete caches or artifacts; resize/terminate the instance.
- Treat a G0-floored or template-mismatched model as "passing" — that's a real finding to report.

**Escalate to the human before:** spending more (bigger instance), any git/push, **getting results off
the box** (the human decides how), any destructive action, or any change to what is being measured.
When unsure whether something is ops vs science, assume it's science and ask.
