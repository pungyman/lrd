# E7 execution handoff — non-thinking tier on a g5.12xlarge (4 × A10G 24 GB)

> **⚠ NOT the current run.** This doc describes the **4-GPU g5.12xlarge** box and the multigpu pool
> driver. The live E7 run is **single-card on a g6e.4xlarge** — see **[handoff.md](handoff.md)**.
> Keep this only if you are actually on a 4×24 GB box: its RAM-pool sizing, `HEADROOM_GB`/`NGPU`
> guidance, idle-GPU-by-design section, three-log layout, and ETA are all **wrong for a single card**.
> It also predates the `E5_TASKS=mgsm` (MGSM-only) decision and still assumes all three benchmarks.

You are running **E7 (DiffPCA × operator)** on a **g5.12xlarge** (4× A10G 24 GB, 48 vCPU, 192 GB RAM),
starting with the **7 non-thinking models**. This is the cheap validation tier (greedy decode, no
thinking variance) — it lands and validates the whole pipeline before the expensive reasoning tier.
This doc is the setup checklist + what to watch + how to diagnose, and doubles as the brief for a
Claude Code CLI session babysitting the run.

- **Design:** [docs/experiments/E7_diffpca_x_operator.md](docs/experiments/E7_diffpca_x_operator.md)
- **Pre-execution Q&A (what/why, the 5 departures):** [docs/experiments/E7_pre_execution_qna.md](docs/experiments/E7_pre_execution_qna.md)
- **Driver (THIS box):** [scripts/run_e7_multigpu.sh](scripts/run_e7_multigpu.sh) — data-parallel, one model per GPU.
- **Single-card driver (NOT this box):** [scripts/run_e7_singlecard.sh](scripts/run_e7_singlecard.sh) — hardware-generic
  (it sizes the eval batch from the detected VRAM) but **sequential**, so on a 4-GPU box it would
  leave three cards idle. Use it on a one-card instance; use the multigpu driver here.

## 0. TL;DR

```bash
tmux new -s e7
source .venv/bin/activate
scripts/run_e7_multigpu.sh --pull-only --tier non-thinking          # stage ~210 GB of caches (idempotent)
NGPU=1 scripts/run_e7_multigpu.sh --no-pull Qwen/Qwen2.5-1.5B-Instruct --subset   # smoke, 1 lane
scripts/run_e7_multigpu.sh --no-pull --tier non-thinking            # the real run, 3-4 lanes
```
The driver syncs the banked n=7500 caches from S3, hard-fails if any cache or benchmark is missing,
warms the shared datasets once, then runs a **RAM-budgeted GPU pool**.

## 1. Why a RAM-budgeted pool (read this before touching the knobs)

The pipeline is single-device by construction, so 4 GPUs = **one model per GPU across processes**
(`CUDA_VISIBLE_DEVICES`), no in-code device changes. The **binding constraint is system RAM, not
VRAM**: the fp32 activation caches (14–43 GB each) are held **CPU-resident** for the whole P3/E6 run,
because the estimator math (covariance eigendecompositions, float64) runs on CPU.

So the scheduler dispatches a model to a free GPU only while `Σ(cache + ~10 GB) ≤ RAM − HEADROOM_GB`:
**4-wide on the small models, self-capping to ≤3 once the two 43 GB lanes (Llama, Mistral) run.**

> **An idle 4th GPU and near-zero `free -g` are BY DESIGN, not faults.** With Llama (54G) + Mistral
> (54G) + Qwen2.5-7B (44G) = 152G reserved against a ~165G budget, the 4th GPU *correctly* stays idle
> — a 4th heavy lane would OOM-kill the box. Do not "fix" this by raising `NGPU` or lowering
> `HEADROOM_GB`. Linux also uses free RAM as page cache, so `free -g` "available" matters, not "free".

## 2. What this run produces (per model)

Chained per model, all artifacts model-stamped (`<tag> = id.split('/')[-1]`):

| phase | what | key artifacts |
|---|---|---|
| **P1** trough | E3 ρ trough at n=7500 (band seed) | `results/shared/trough_<tag>.json` |
| **P3** head-to-head (nb08) | diffpca−alg1 (H2) + **the unified retuned rank sweep** (λ re-tuned per rank, both sides of 10, all langs — **the dominant cost**) + r\* | `results/E5/<tag>/E5_phase3_diffpca_{paired,rankcurve,searchlog}_<tag>.csv` |
| **P4** operators×DiffPCA (e6_phase2) | full matrix incl. the **2 raw crosses**, best-λ verdict | `results/E6/<tag>/E6_phase2_{items,agg,paired,crossverdict,searchlog}_<tag>.csv` |

> **The E6 P0/P1 cache screen (`e6_phase01_operators.py`) is NOT in this run.** It is opt-in
> (`--with-screen`), and off. It was chained *after* the eval its G1 verdict is meant to promote into
> (so it gated nothing), **no code reads its artifacts** (only prose in `docs/` cites them), and it
> hardcodes `n_samples=512` — a second cache that is **not banked anywhere**, whose absence would send
> `load_or_extract_acts(device="cpu")` into a CPU re-extraction, i.e. a hang. Do not re-enable it
> without staging n=512 caches first. Its absence does not affect H2/H3/H4/H5 or any headline.

The 5 E7 departures baked in: unified retuned rank sweep, raw-DiffPCA crosses, dose dropped from the
headline (`E6_LADDER_K=1`), R1-14B native bf16 (reasoning tier only), the wrappers.

> **P0 / G0 is NOT automated.** No driver calls `scripts/smoke_model.py`. The real chain is
> **nb04 + `extract_trough.py`** (P1 — non-fatal; on failure band seeding falls back to the dict /
> 0.6·depth) → **nb06/07/08/09** → **`e6_phase2_behavioral.py`** (P4). That is the whole chain — the
> E6 screen is off (above). Qwen2.5-7B additionally runs `e4_phase0_geometry.py` (it is the default
> `--e4-models`) — that is **a gate, not a dependency**: a nonzero rc there does not stop the chain.
> Do **not** grep the logs for a G0 verdict and do not report the run broken when you find none.
> G0 is a **manual post-step** (§8).

> **The run is NOT resumable.** There is no skip-if-exists logic: re-invoking the driver **re-runs
> every phase from scratch** for the models you pass. Only the S3 sync and the model-stamped CSV
> filenames are idempotent. Re-run a failed model by name, not the whole tier.

## 3. Instance requirements (g5.12xlarge)

- **GPU:** 4× A10G 24 GB. Largest weight is Llama-3.1-8B (~16 GB bf16) — VRAM fits, but the eval batch
  must stay at **16 / 4096** (the driver bakes this in; the 64/32768 defaults OOM a 24 GB card).
- **System RAM: 192 GB — the real sizing axis**, and the reason the pool self-caps to 3 lanes.
- **DISK ≥ 400 GB on the volume holding the repo.** This is the #1 setup trap, and it spans **two
  different filesystems**: the n=7500 caches (**~215 GB**) plus the benchmark cache (`BENCH_CACHE_DIR`
  is pinned to `<repo>/data/benchmarks` — it is **not** in `HF_HOME`) land on the **repo** volume,
  while the bf16 model weights (**~70 GB** for the 7 non-thinking models) land in `~/.cache/huggingface`
  (or `$HF_HOME`). A g5's fast NVMe instance store is **not mounted by default**, and a SageMaker/EC2
  root EBS is often far smaller. Check `df -h .` **and** `df -h ~` **before** the pull — a mid-pull
  ENOSPC leaves a truncated cache.
- Python ≥ 3.11, `git`, `tmux`, **AWS CLI** (S3 pull), `HF_TOKEN`.

## 4. Setup (fresh box → ready)

```bash
# 0) DISK FIRST. If the NVMe instance store is unmounted, mount it and put the repo + HF cache there:
df -h .                       # need >=400 GB free where the repo lives
lsblk                         # g5.12xlarge: look for an unmounted ~3.8 TB nvme
# e.g.: sudo mkfs -t xfs /dev/nvme1n1 && sudo mkdir -p /mnt/data && sudo mount /dev/nvme1n1 /mnt/data
#       sudo chown $USER:$USER /mnt/data && export HF_HOME=/mnt/data/hf && cd /mnt/data

git clone https://github.com/MO-DadhichiT-42760/experiments.git LRD && cd LRD
git checkout shaanil

python -m venv .venv && source .venv/bin/activate
# torch is pinned only as ">=2.1" with no index — on a fresh box confirm you get a CUDA build,
# NOT the CPU wheel. If torch.cuda.is_available() is False, reinstall from the cu12x index.
pip install -e ".[notebooks,dev]"      # notebooks = matplotlib (nbconvert figures); dev = pytest
pip install jupyter nbconvert          # the driver executes nb06-09 headless

export HF_TOKEN=<token>
# The HF account MUST have accepted the CohereLabs/Global-MMLU dataset terms, or every lane dies at
# the mmlu load. The driver's warmup now hard-fails on this BEFORE dispatch — heed it.

# AWS creds for the private bucket: SageMaker -> execution role needs s3:GetObject on
# echome-tts-project; bare EC2 -> `aws configure` or AWS_ACCESS_KEY_ID/AWS_SECRET_ACCESS_KEY.

python -c "import torch; print('cuda', torch.cuda.is_available(), torch.cuda.device_count())"  # -> True 4
pytest -m "not slow" -q                # expect all green
```

## 5. Launch

```bash
tmux new -s e7
source .venv/bin/activate

# 1) Stage the caches once (idempotent `aws s3 sync`; exits before dispatch).
#    It hard-fails if any .pt or .meta.json sidecar is missing — a missing cache does NOT skip work,
#    load_or_extract_acts() falls through to a fresh extraction despite --skip-extract.
scripts/run_e7_multigpu.sh --pull-only --tier non-thinking

# 2) Smoke on the smallest model, ONE lane, caches already local.
NGPU=1 scripts/run_e7_multigpu.sh --no-pull Qwen/Qwen2.5-1.5B-Instruct --subset

# 3) The real run.
scripts/run_e7_multigpu.sh --no-pull --tier non-thinking 2>&1 | tee results/scaleout_logs/driver.log
```

> **The smoke is NOT 10–20 minutes.** `--subset` shrinks the eval corpus (langs / N) but **not the
> tuning budget** — the driver still forces `--search optuna` × 40 trials for the §3 head-to-head and
> `E5_N_DEV_GEN=125` everywhere. Budget **~1–2 h**. To actually shorten it, aim at the right knob: the
> **rank sweep already uses the cheap coordinate search** (`E7_RANK_SEARCH`, default `coordinate`), so
> `--search`/`--n-trials` do **not** touch it. The levers that shrink the rank sweep are
> **`--n-dev-gen 24`** and **`E7_RANK_GRID=1,5,10,20`** (trims the 11-rank grid; recorded as
> `grid_reduced` in the artifact, never silent). `--search coordinate --n-trials 5` only shortens the
> head-to-head.
> Also: `unset E5_FULL` if it is exported in your shell — the driver now pops it, but an old shell
> that exports it would otherwise have silently upgraded the smoke to the multi-day full profile.

**Flags.** Value flags work in **both** forms (`--eval-batch-size 8` and `=8`). Bare words are treated
as HF model ids. A typo'd `--tier` now **errors** instead of silently expanding to all 13 models.
Env knobs: `HEADROOM_GB` (default 20), `NGPU`, `EVAL_BATCH`/`EVAL_MAX_TOKENS`, `LANE_THREADS`
(per-lane BLAS cap, default vCPU/NGPU), `SKIP_WARMUP=1`, `E7_RANK_SEARCH`, `E7_RANK_GRID`.

## 6. Monitoring — three DIFFERENT logs

```bash
# 1) DRIVER stdout (the tmux pane, or driver.log if you tee'd it) — the ONLY place [dispatch]/[done]
#    lines and the scheduler banner appear. This is how you know which model is on which GPU.
tail -f results/scaleout_logs/driver.log

# 2) The lane's own e5_scaleout prints ONLY: the `=== <model> ... ===` banner, per-phase `rc=`
#    lines, the trough verdict, the `=== summary ===`. A bare `Killed` HERE = the e5_scaleout
#    parent was OOM-killed. There are NO tracebacks in this file.
tail -f results/scaleout_logs/mgpu_<tag>.log

# 3) *** THE REAL ERRORS LIVE HERE. *** e5_scaleout `_run()` redirects EVERY subprocess's
#    stdout+stderr into this file: nbconvert cell tracebacks, CUDA OOM, phase banners.
#    When a lane reports rc=1, this is the file to read — not #2.
tail -f results/scaleout_logs/<tag>.log

# Live per-phase progress sidecars (the best signal that a lane is ALIVE and advancing):
tail -f results/E5/<tag>/E5_phase3_progress_<tag>.log     # P3 incl. the rank sweep, per language
tail -f results/E6/<tag>/E6_phase2_progress_<tag>.log     # P4 arms

watch -n5 nvidia-smi          # a healthy P3/P4 lane is ~80-100% util; an idle 4th GPU is BY DESIGN (§1)
free -g                       # watch "available", not "free" (page cache is not pressure)
df -h . ~                     # BOTH filesystems (caches vs HF weights)
ls -t results/*/*/*.csv | head    # newest artifacts landing
```
**Expect P3 (nb08) to dominate wall-clock** — the retuned rank sweep is 11 ranks × 11 langs × 2
(DiffPCA + retuned random floor) × a dev λ-search each.

**Rough ETA (crude, ±2×):** ~10–16 h for the tier. The three 7-8B lanes (152G of the ~165G budget)
run concurrently from the start and the **4th GPU stays idle behind them** (§1 — the budget forbids a
4th lane, even a small one). The four small models only start as heavy lanes retire, so they **extend
the tail rather than hide under it**.

## 7. Diagnosing common failures

| symptom | likely cause | action |
|---|---|---|
| lane log ends in a bare **`Killed`**, no traceback | **system-RAM OOM** (not VRAM) | check `free -g` and the `[dispatch]` reserves. Report it — raise `HEADROOM_GB` and re-run *that model*. Do not raise `NGPU`. |
| `CUDA out of memory` | eval batch too large for 24 GB | re-run that model with `EVAL_BATCH=8`. |
| driver prints `== FAILED lanes: ... ==` and exits 1 | ≥1 lane's chain failed; the others **completed** | `mgpu_<tag>.log` tells you *which phase* returned nonzero; the **traceback is in `<tag>.log`**. The pool no longer dies with it. |
| cache **MISS** / sidecar MISSING at startup | S3 pull incomplete | the driver now **hard-fails** here on purpose. Re-run `--pull-only` (sync resumes). Never `--no-pull` past it. |
| warmup prints `FAIL mmlu <lang>` and exits | `HF_TOKEN` unset, or **Global-MMLU terms not accepted** | accept the dataset terms on huggingface.co with the same account. Retrying without that never helps. |
| nbconvert cell error | a real bug in P1/P3 for that model | traceback is in **`<tag>.log`** (not `mgpu_`); **only that model's chain stops**. Report the failing cell. |
| `NoCredentialsError` / S3 403 | AWS creds/role missing bucket access | fix creds (§4). |
| a lane's GPU sits at 0% for >30 min | CPU-bound estimator build (normal), or a stall | check the lane is burning CPU (`top`) and that `E5_phase3_progress_<tag>.log` is still advancing. Estimator builds are CPU-only by design. |

## 8. Done when

- Each model has `results/E5/<tag>/E5_phase3_diffpca_paired_<tag>.csv` (H2) + `..._rankcurve_<tag>.csv` (spans
  all 11 ranks, each row carrying its own `lam`) + `results/E6/<tag>/E6_phase2_paired_<tag>.csv` +
  `E6_phase2_crossverdict_<tag>.csv` (the best-λ rung −1 verdict).
- Driver printed `== all lanes complete ==` (not `== FAILED lanes ==`).
- **G0 checked MANUALLY** (it is not automated — §2): per model, either run
  `scripts/smoke_model.py --model <id>`, or eyeball the clean hi-resource (en/de/es/fr) MGSM mean in
  `results/E5/<tag>/E5_phase1_clean_agg_<tag>.csv` against the ≥0.4 floor. A floored clean baseline is a
  template/parse mismatch — **a real finding to report, not a pass**.
- First reads: `E5_phase3_diffpca_paired_*` (diffpca−alg1, low-resource sw/te/th/bn) and
  `E6_phase2_paired_*` (leace/wiener/crosses − alg1 — does a gentle operator beat the hard projection?).

## 9. For the Claude Code babysitter — scope & guardrails

**Your job:** watch the run, report progress in plain terms, and diagnose *operational* problems
(GPU/RAM/disk/runtime errors). You are ops support, **not** a scientist rewriting the experiment.

**Do:**
- Tail the three logs in §6; run `nvidia-smi`, `free -g`, `df -h`; read tracebacks and explain them.
- Distinguish **system-RAM OOM** (bare `Killed`) from **VRAM OOM** (`CUDA out of memory`) — different
  causes, different fixes (§7).
- Report which phase each model is in, rough ETA, and flag when P3's rank sweep is the bottleneck.
- **Cost clock:** this box bills ~$5–7/hr. State elapsed wall-clock and rough spend in each status
  update, unprompted.
- **Stall detection:** if a lane's log has not advanced in ~45 min AND its GPU is at 0% AND it is not
  burning CPU, say so — that is a hang, not progress.
- **On completion:** say so immediately and prominently, remind the human the box is still billing,
  and summarize the §8 checks. Then **stop and wait** — do not start the reasoning tier.

**Do NOT (without the human's explicit OK):**
- Edit any methodology — λ grids, ranks, the arm set, the read-out, gates, fidelity handling. If a
  number looks wrong or an arm is missing, **surface it**; never "fix" results or silently patch code.
- Change model precision, re-extract caches, or alter `E6_LADDER_K` / `E7_RANK_*` mid-run.
- Raise `NGPU` or lower `HEADROOM_GB` to "use the idle GPU" — that idle GPU is the OOM guard (§1).
- Commit, push, or upload results; delete caches or artifacts; resize/terminate the instance.
- Treat a G0-floored or template-mismatched model as "passing" — that's a real finding to report.

**Escalate to the human before:** spending more (bigger instance), any git/push, **getting results off
the box** (the human decides how), any destructive action, or any change to what is being measured.
When unsure whether something is ops vs science, assume it's science and ask.
