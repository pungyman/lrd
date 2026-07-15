# E7 execution handoff — non-thinking tier (first run)

You are running **E7 (DiffPCA × operator)** on a fresh GPU box, starting with the **7 non-thinking
models**. This is the cheap validation tier (greedy decode, no thinking variance) — it lands and
validates the whole pipeline before the expensive reasoning tier. Everything is one wrapper script;
this doc is the setup checklist + what to watch + how to diagnose, and doubles as the brief for a
Claude Code CLI session babysitting the run.

- **Design:** [docs/experiments/E7_diffpca_x_operator.md](docs/experiments/E7_diffpca_x_operator.md)
- **Pre-execution Q&A (what/why, the 5 departures):** [docs/experiments/E7_pre_execution_qna.md](docs/experiments/E7_pre_execution_qna.md)
- **Older full-ladder runbook (background):** [docs/H100_runbook.md](docs/H100_runbook.md)
- **Wrapper:** [scripts/run_e7_gb202.sh](scripts/run_e7_gb202.sh) — works on **any single CUDA card**
  (the `gb202` in the name is just the original target; it's hardware-generic).

## 0. TL;DR

```bash
tmux new -s e7
scripts/run_e7_gb202.sh --tier non-thinking      # the 7 non-thinking models, sequentially
```
The wrapper pulls the banked n=7500 caches from S3, prints a present/missing report, sets the E7
env, and drives `e5_scaleout.py --skip-extract`. **Do the subset smoke in §4 first.**

## 0b. Multi-GPU box (g5.12xlarge / g6.12xlarge — 4 × 24 GB) — the fast path

If you're on a **4-GPU** box (4× A10G on g5, or 4× L4 on g6; 48 vCPU, 192 GB RAM), use the
data-parallel driver instead of the single-card wrapper — it runs one model per GPU, ~3–4× faster:

```bash
tmux new -s e7
scripts/run_e7_multigpu.sh --tier non-thinking          # pool the 7 models across all GPUs
NGPU=2 scripts/run_e7_multigpu.sh Qwen/Qwen2.5-1.5B-Instruct google/gemma-2-2b-it --subset   # smoke
```
It pulls the 7 caches once, warms the shared benchmark datasets serially (so lanes don't idle on the
HF filelock), then runs a **RAM-budgeted GPU pool**. The binding constraint is **system RAM**, not
VRAM: the fp32 caches (14–43 GB each) stay CPU-resident, so it dispatches a model to a free GPU only
while `Σ(cache + ~10 GB) ≤ RAM − HEADROOM_GB` — **4-wide on the small models, self-capping to ≤3 once
the two 43 GB lanes (Llama, Mistral) run**. It picks bf16 (prefer **g5/A10G** over g6/L4 — faster).

- **VRAM:** each lane runs at `--eval-batch-size=16 --eval-max-batch-tokens=4096` (baked in — the 64/
  32768 driver defaults would OOM a 24 GB card). Override with `EVAL_BATCH=8` if a 7-8B lane OOMs.
- **RAM knob:** `HEADROOM_GB` (default 20). Raise it if `free -g` shows pressure; the scheduler then
  runs fewer lanes concurrently. `NGPU` auto-detects (`nvidia-smi -L`); set it to cap lanes.
- **The notebook race is handled:** each lane executes a *per-model copy* of the notebooks under
  `results/executed_nb/<tag>/` (the `run_notebook` fix), so concurrent lanes never collide. Don't
  revert that. All result CSVs are model-stamped, so 4 lanes never clobber each other.
- **Monitor per lane:** `tail -f results/scaleout_logs/mgpu_<tag>.log` (the `[dispatch]`/`[done]`
  lines show which model is on which GPU), plus `watch -n5 nvidia-smi` and `free -g`.
- **Ctrl-C** cleanly tears down all lanes (process-group kill).
- **Reasoning tier does NOT fit 24 GB** (R1-14B bf16 ~30 GB) — run it on a bigger card, not here.

The rest of this doc (setup, per-phase map, monitoring, diagnostics, done-criteria, babysitter
guardrails) applies to both the single-card and multi-GPU paths.

## 1. What this run produces (per model)

Chained per model, all artifacts model-stamped (`<tag> = id.split('/')[-1]`), resumable:

| phase | what | key artifacts |
|---|---|---|
| **P0** smoke | arch assert, template dump, **G0 clean floor ≥ 0.4**, angular decision | stdout |
| **P1** trough | E3 ρ trough at n=7500 (band seed) | `results/trough_<tag>.json` |
| **P2** screen | cache-only D-battery + probe frontier (G1) | `results/E6_phase1_frontier_<tag>.csv` |
| **P3** head-to-head (nb08) | diffpca−alg1 (H2) + **the unified retuned rank sweep** (λ re-tuned per rank, both sides of 10, all langs — **the dominant cost**) + r\* | `results/E5_phase3_diffpca_{paired,rankcurve,rstar,searchlog}_<tag>.csv` |
| **P4** operators×DiffPCA (e6_phase2) | full matrix incl. the **2 raw crosses**, best-λ verdict | `results/E6_phase2_{items,agg,paired,crossverdict,searchlog}_<tag>.csv` |

The 5 E7 departures already baked in: unified retuned rank sweep, raw-DiffPCA crosses, dose dropped
from the headline (`E6_LADDER_K=1`), R1-14B native bf16 (reasoning tier only), this wrapper.

## 2. Instance requirements

- **GPU:** L40S (48 GB) *or* GB202 (96 GB) — either is fine for non-thinking. Largest weight is
  Llama-3.1-8B (~16 GB bf16); VRAM is **not** the constraint here. (Recommendation: use the L40S for
  this tier and save the GB202 for the reasoning tier, where its 96 GB + Blackwell decode actually
  pay off — 16384-token KV cache, R1-14B.)
- **System RAM ≥ 64 GB (128 GB comfortable) — the real sizing axis.** Activation caches load as
  **fp32 on CPU** (estimator math runs on CPU); the 7-8B caches are ~30-45 GB each, held all-11-langs
  at once. Too little RAM → the process is **OOM-killed** (looks like a silent death). On SageMaker
  that's `ml.g6e.4xlarge` (1× L40S + 128 GB) — `ml.g6e.2xlarge` (64 GB) works but is tight.
- **Disk ≥ 250 GB** — 7 non-thinking caches (~200 GB) + HF model weights (~40 GB) + benchmark caches.
- Python ≥ 3.11, `git`, `tmux`, and the **AWS CLI** (to pull caches from the private S3 bucket).

## 3. Setup (fresh box → ready)

```bash
git clone https://github.com/MO-DadhichiT-42760/experiments.git LRD && cd LRD
git checkout shaanil

python -m venv .venv && source .venv/bin/activate     # or: uv venv && source .venv/bin/activate
pip install -e ".[notebooks]"                          # notebooks extra = matplotlib (nbconvert figures)
pip install jupyter nbconvert                           # the driver executes nb06-09 headless

export HF_TOKEN=<token>          # benchmark datasets (MGSM/M-MMLU/XWinograd) + corpus fallback

# AWS creds so the wrapper can `aws s3 cp` from the private bucket:
#   SageMaker  -> the execution role needs s3:GetObject on echome-tts-project (usually already granted)
#   bare GB202 -> `aws configure` (or export AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY)

pytest -m "not slow" -q          # sanity: expect all green in a few seconds
```

## 4. Launch

**Do the subset smoke first** (~10-20 min): validates the pipeline end-to-end — including the new
retuned rank sweep and the raw crosses — on the smallest model before committing hours.
```bash
tmux new -s e7
source .venv/bin/activate
scripts/run_e7_gb202.sh Qwen/Qwen2.5-1.5B-Instruct --subset     # 2 langs, small N — fast smoke
```
If the smoke's CSVs land and G0 passes, launch the tier:
```bash
scripts/run_e7_gb202.sh --tier non-thinking
```
Useful passthrough flags (anything after the tier/model goes to `e5_scaleout.py`):
`--no-pull` (caches already local), `--eval-batch-size N`, `--no-e6` (P3 only).
Env knobs: `E7_RANK_SEARCH=coordinate` (default cheap greedy), `E7_RANK_GRID=1,3,5,10,20,50` (trim the
rank grid explicitly — flagged in the artifact), `E5_N_DEV_GEN` (shrink the per-rank dev λ-search).

## 5. Monitoring

```bash
watch -n5 nvidia-smi                                          # GPU util + VRAM (a healthy P3/P4 is ~80-100% util)
free -g                                                       # SYSTEM RAM — watch during P2/P3 estimator builds
df -h .                                                       # disk (caches are large)
tail -f results/scaleout_logs/<tag>.log                      # per-model driver log (phase transitions, tracebacks)
tail -f results/E5_phase3_progress_<tag>.log                 # live per-language P3 progress (incl. rank sweep)
tail -f results/E6_phase2_progress_<tag>.log                 # live P4 arms
ls -t results/*.csv | head                                   # newest artifacts landing
```
**Expect P3 (nb08) to dominate wall-clock** — the retuned rank sweep is 11 ranks × 11 langs × 2
(DiffPCA + retuned random floor) × a dev λ-search each. That's the single heaviest part of the run.

## 6. Diagnosing common failures

| symptom | likely cause | action |
|---|---|---|
| **G0 fail** (clean en/de/es/fr mean < 0.4), model stops | chat-template / answer-parse mismatch, *not* a crash | read the P0 smoke stdout in the driver log; it's a template bug for that model, the chain skips it — surface it, don't paper over the parse |
| process **Killed** with no traceback | **system-RAM OOM** (fp32 cache too big) | bigger-RAM instance, or run one model at a time; check `free -g` at the moment it died |
| `CUDA out of memory` | eval batch too large | lower `--eval-batch-size` (e.g. 32/16) or `E5_EVAL_MAX_BATCH_TOKENS` |
| cache **MISS** in the presence report | that model's S3 cache absent | it will **re-extract on GPU** (needs the model + the parallel-MATH corpus + HF auth) — confirm that's intended; otherwise fix the S3 pull |
| HF `401` / dataset download error | missing/insufficient `HF_TOKEN`, or network | set `HF_TOKEN`; retry (datasets cache after first pull) |
| nbconvert cell error | a real bug in P1/P3 for that model | the traceback is in the driver log; **only that model's chain stops** — read it, report the failing cell |
| `NoCredentialsError` / S3 403 on pull | AWS creds/role missing bucket access | fix creds (§3); or `--no-pull` if caches are already local |

The run is **resumable and model-stamped**: re-invoking the wrapper skips completed work, and a
failed phase stops only that one model's chain (the others continue).

## 7. Done when

- Each model has `results/E5_phase3_diffpca_paired_<tag>.csv` (H2) + `..._rankcurve_<tag>.csv`
  (the rank curve spans all 11 ranks, each row carries its own `lam`) + `results/E6_phase2_paired_<tag>.csv`
  + `E6_phase2_crossverdict_<tag>.csv` (the best-λ rung −1 verdict).
- G0 passed for every model that produced results.
- First reads: `E5_phase3_diffpca_paired_*` (diffpca−alg1, low-resource sw/te/th/bn) and
  `E6_phase2_paired_*` (leace/wiener/crosses − alg1 — does a gentle operator beat the hard projection?).

## 8. For the Claude Code babysitter — scope & guardrails

**Your job:** watch the run, report progress in plain terms, and diagnose *operational* problems
(GPU/RAM/disk/runtime errors). You are ops support, **not** a scientist rewriting the experiment.

**Do:**
- Tail the logs in §5; run `nvidia-smi`, `free -g`, `df -h`; read tracebacks and explain them.
- Diagnose OOM (VRAM vs system-RAM — they're different, see §6), suggest a batch size or instance
  change, and *ask before* acting on anything that costs money or restarts work.
- Restart a failed model's chain by re-running the wrapper (it resumes; model-stamped artifacts are safe).
- Summarize which phase each model is in and rough ETA; flag when P3's rank sweep is the bottleneck.

**Do NOT (without the human's explicit OK):**
- Edit any methodology — λ grids, ranks, the arm set, the read-out, gates, fidelity handling. If a
  number looks wrong or an arm is missing, **surface it**; never "fix" results or silently patch code.
- Change model precision, re-extract caches, or alter `E6_LADDER_K` / `E7_RANK_*` mid-run.
- Commit, push, or upload results; delete caches or artifacts; resize/terminate the instance.
- Treat a G0-floored or template-mismatched model as "passing" — that's a real finding to report.

**Escalate to the human before:** spending more (bigger instance), any git/push, any destructive
action, or any change to what is being measured. When unsure whether something is ops vs science,
assume it's science and ask.
