# E11 status — where weight-space programming stands (handoff, 2026-11-16)

This is the live state of E11, written so that a Claude session that has never seen the work can
pick it up. The design and its rationale are in [`E11_weight_space_programming.md`](E11_weight_space_programming.md)
(the pre-registered proposal, with dated changes); this file is what has been run, what it showed,
what is decided, and what is unfinished. Update it, newest first, before a session ends.

## The one-paragraph version

E11 asks whether a frontier agent (Claude Opus 5.5, driven headless through Claude Code on a
subscription) can raise Qwen2.5's low-resource MGSM accuracy by editing its weights directly,
without gradients, after a November 2026 MIT blog post where an agent removed a reasoning-loop
direction from Qwen3.5-0.8B. The harness is built and validated on two engines, and runs on a
4xL40S box. Phase 0 killed the loop hypothesis for our languages. Two runs on 3B Bengali (seed 0
each, under the first rules) found only shortcuts: with any language allowed (Target R) the agent
made the model answer in English, which a one-line "reason in English" prompt matches exactly;
with Bengali required (Target N) it lowered the sampling temperature through the final norm.
Neither improved Bengali reasoning. The harness now matches the blog's setup (full budget,
the blog's out-of-scope edits, effort max) and no run has been made under it yet.

## The sixteen Opus runs are in, the locus test, and where the work goes next (2026-12-19)

All sixteen Opus 5.5 runs of the plan are finished, scored and recorded in the Notion plan. **None
is audited**, so none may be quoted yet. Held-out gains, paired against the unedited model: Telugu
under Target N is the one place weight edits worked without leaving the language (3B +2.8 at 50
passes and +7.2 at 100; 7B +5.1 and +6.9, the last at 33.3% -> 40.3%, standard error 1.6, with
MGSM-te +5.6). Bengali under Target N is null in all four runs (-2.3, +0.1, -3.5, +0.4). Target R
runs gain +4 to +16.3, and all but one do it by switching the answer to English; 7b-te-R-b100
(+9.1) is the exception and stays in Telugu. The Fable twins are dropped from the plan.

**The locus test** (`scripts/e11_locus.py`) asks where an edit acts by applying it only while the
prompt is read, or only while the answer is written, using vLLM's prefix cache to hold the other
half fixed. 1,500 items per arm, paired against the unedited model:

| Run | edit everywhere | reading only | writing only | forced English, edit vs none |
|---|---|---|---|---|
| 3b-te-N-b100 | +6.5 ± 1.0 | +2.3 ± 0.9 | +4.6 ± 1.0 | +5.5 ± 1.1 |
| 7b-te-N-b50 | +4.7 ± 1.1 | +3.9 ± 1.0 | +2.0 ± 1.0 | +7.7 ± 1.2 |
| 7b-te-R-b100 | +6.8 ± 1.1 | +4.4 ± 1.0 | +3.0 ± 1.0 | +8.8 ± 1.1 |

On 7B Telugu the unedited model scores 33.4%, 40.1% when made to answer in English, and 48.9% with
the edit as well: the edit helps the model *read* Telugu and its gain adds to the English switch.
**Caveat, to be fixed before any of this is published:** the prefix cache holds whole 16-token
blocks, so the last 1 to 16 prompt tokens run under the answer-side weights. "Reading only" is
therefore slightly understated and "writing only" overstated. The exact boundary comes with the
position-gated engine work in E12.

**Next.** The work now converges on a write-up whose spine is that split between reading and
reasoning, with three methods as instruments (agent weight edits, prompts, read/write LoRA),
Swahili added as a third language, and a blog post as the likely venue. The design, what is
sanctioned and what is built are in [`E12_reading_vs_reasoning.md`](E12_reading_vs_reasoning.md).
Still owed on the E11 side: eight Swahili agent runs (same eight cells as the other languages) and
the audits of all twenty-four. The agent login on the box is still the borrowed standard seat, so
one agent run at a time.

## The Qwen2.5 low-resource plan, Fable and Opus, and the unattended queue (2026-12-06)

After Fable 5.2 on our harness beat the blog's own edit on the blog's task (A: MATH-500 58.8%, GSM8K
72.9%, against the blog's 50.3 / 67.7), the plan is 32 runs, tracked in the Notion database "Qwen 2.5
low-resource runs (Fable 5.2 Max and Opus 5.5 Max)": Qwen2.5-3B and 7B x Bengali and Telugu x Target R
and N x 50 and 100 passes x two agents (Fable 5.2 and Opus 5.5, both effort max), unbriefed, panel
512 target + 64 English, must submit an edit. Run ids are `{3b|7b}-{bn|te}-{R|N}-b{50|100}-{fable|opus}-s0`.

**Fable's weekly cap stopped the Fable runs on 2026-12-05.** Three 3B Bengali Fable runs started on
12-03; 3b-bn-N-b50-fable finished (50/50) on 12-05, then the subscription's Fable weekly cap
(`seven_day_overage_included`, overage refused "out of credits") ran out until **2026-12-11 07:00 UTC**,
with 3b-bn-R-b50-fable at 35/50 and 3b-bn-R-b100-fable at 21/100. Their launchers wait it out on their
own. The all-model weekly window was at 50%, so the user added Opus 5.5 twins of all 16 runs and
those run now. The two waiting Fable launchers were started before the NVML fix below, so their
engines will fail to start on resume; relaunch them with `--resume` from a shell that sourced env.sh.

**The NVIDIA driver update of 2026-12-05 broke vLLM on the box.** unattended-upgrade moved the NVIDIA
userspace to 580.196 while the loaded kernel module stayed 580.178, so the system `libnvidia-ml`
refuses (NVML/RM version mismatch), vLLM's platform detection falls through, and every engine start
dies with `RuntimeError: Device string must not be empty`. Plain CUDA still works (torch matmuls,
the robomimic jobs). Fix without root and without a reboot (which would kill other people's jobs):
`/localstorage/vaibhav/lrd/nvml-580.178/lib` holds `libnvidia-ml.so.580.178.04` extracted from Ubuntu's
`libnvidia-compute-580-server_580.178.04` .deb, and `env.sh` puts it first on `LD_LIBRARY_PATH` while
`/proc/driver/nvidia/version` still reports 580.178.04, so it switches itself off after a reboot.
Anything that runs vLLM must be started from a shell that sourced env.sh (`nvidia-smi` works there too).

**Telugu now has practice and held-out splits** (`e11_prepare_practice.py --te`, `practice.build_te_splits`):
MathOctopus has no Telugu and no public Telugu GSM8K *train* was found, so they come from Sarvam's
Telugu translation of GSM8K *test* (`sarvamai/gsm8k-indic`, 1,319 problems, each with its English
original). MGSM is the first 250 of those problems; all 250 are dropped (matched on the English text,
and the builder refuses unless all match), so MGSM-te, the Telugu test read-out, stays disjoint from
anything an agent sees. 27 more are dropped because their numbers differ from the English; the
runaway-translation filter is relative to Telugu's own token ratio (median 6x English under Qwen's
tokenizer), since MathOctopus's fixed 8x would have dropped 31 faithful items. Result: 792 practice,
250 held-out. **Caveat:** those problems are also E11's English GSM8K-test regression suite, so for
Telugu runs that suite overlaps the practice pool (in English); its per-item shards allow scoring the
complement. The frozen references get their Telugu held-out shards from `frozen-{3b,7b}-te` in the queue.

**The queue (`scripts/e11_queue.py`) runs the box unattended.** One job per GPU; scoring first, then
the remaining Opus runs in plan order (7B Bengali at 50, the Telugu 50s once a `--time-pass` check
for te has set their `--pass-minutes`, then the 100s); a run that dies unfinished is resumed up to
three times; a finished run gets its scoring queued. State is `logs/e11/queue.json`, its log
`logs/e11/queue.log`, both on the box. Check with `scripts/e11_queue.py status <queue.json>`; restart the
server, if it died, with `source env.sh; setsid nohup .venv/bin/python scripts/e11_queue.py serve
/localstorage/vaibhav/lrd/logs/e11/queue.json >> /localstorage/vaibhav/lrd/logs/e11/queue.log 2>&1 &`.
Everything Claude-driven draws on one subscription, so with four agent runs at once the 5-hour and
weekly limits, not the GPUs, set the pace; the launchers wait them out.

## The blog's own task: reproduction eval and the math task in the harness (2026-11-20)

Five Bengali runs found nothing beyond noise, so before reading that as a property of the method we
check our setup on the blog's own success: Qwen3.5-0.8B, thinking on, where Astra's 50-pass edit
took MATH-500 from 7.9% (93% of answers cut at the 32,768-token cap) to 48.1%, GSM8K 13.8% to 67.1%.

**Step 1, the reproduction eval** (`scripts/e11_repro_eval.py`, the authors' published protocol:
zero-shot boxed prompt, T 0.6 / top_p 0.95 / top_k 20 / presence penalty 1.5, 32k cap, MATH-500 x4
and GSM8K x2, last box after the thinking, math-verify). Started 2026-11-20 on GPU 0 of the L40S box
(tmux `lrd-repro`): the unedited model (pinned revision `2fc0636`), then the blog's released edit
`RikiyaT/Qwen3.5-0.8B-weight-space-programming`, queued in the same session, logs
`logs/repro_{base,edit}.log`, results `results/E11/repro/{base,blog-edit}/`. The first start died on
vLLM's FlashInfer sampler (no `ninja`, as on Neysa); the script now disables it.

**Result (finished 2026-11-21): our evaluation reproduces the blog on both models.**

| | MATH-500 | cut at 32k | GSM8K | GSM8K cut | mean tokens (MATH / GSM8K) | hours |
|---|---|---|---|---|---|---|
| ours, unedited | 8.0% | 92.6% | 12.9% | 88.4% | 30,804 / 29,543 | 7.9 + 9.8 |
| blog, unedited | 7.9% | 93% | 13.8% | – | | |
| ours, blog's edit | 50.3% | 32.1% | 67.7% | 6.7% | 21,965 / 11,650 | 5.5 + 2.3 |
| blog, edit | 48.1% | 33.1% | 67.1% | – | | |
| blog's HF re-run of the edit | 51.0% | 31.6% | – | – | | |

Every number is within sampling noise of the blog's (about ±1-1.5 points at these sample counts).
So our prompt, decoding, answer extraction and vLLM setup measure what theirs did, and a 40-point
edit effect is plainly visible under them. This rules out the *evaluation* as the reason for the
Bengali nulls; it does not yet test the harness's edit path or the agent loop (step 2 onward). Note
how the edit works on the evidence of length alone: the unedited model thinks to the cap on 93% of
MATH problems; the edit cuts that to a third and GSM8K answers to under half their length.

**Step 2, the math task in the harness** (written 2026-11-20 while step 1 ran; not yet run on a GPU).
`--task math` (server, launcher, `Harness(task=...)`) gives the agent the blog's task on practice
problems:

- *Pools* (`src/e11/math_task.py`, `scripts/e11_prepare_math.py`): `math` = MATH train, all seven
  subjects (7,248 practice, 250 held out; 2 problems without a boxed answer dropped); `gsm8k` = GSM8K
  train (7,223 practice, 250 held out). MATH-500 comes from the MATH test split and GSM8K test is
  separate, so both pools are disjoint by construction; an exact-text check against the test sets
  found no overlap. A pool plays the part of a language: `--panel math:128,gsm8k:64`,
  `forward("math")`. Hashes are in `scripts/e11_splits.sha256`.
- *Decoding and scoring*: the task preset (`harness.TASKS["math"]`) is the repro protocol above with
  thinking on; a pass's rows carry `correct`, `truncated` (= the blog's "cut", from vLLM's
  `finish_reason`), `closed_think`, and the summary adds the no-boxed-answer share. Only target R
  exists (no language target). math-verify's own timeout uses SIGALRM, which a worker thread cannot
  set, so off the main thread the scorer runs without it (predictions over 1,000 chars are refused);
  otherwise every item would score wrong inside the MCP server.
- *Qwen3.5 in the harness*: its text model sits under `model.language_model` in a vision-language
  checkpoint with linear-attention (Gated DeltaNet) blocks and one softmax block in four
  (3, 7, ..., 23). Off limits are the final norm and the embedding under both naming schemes, plus
  the vision encoder and the MTP head (never run on text). Attention reads are refused on the
  linear blocks. The HF activation copy is now the checkpoint's own class, so its parameter names are
  the checkpoint's. The fp32 attention recompute handles Qwen3.5's gated query, per-head q/k norms
  and partial RoPE. Checked on the box's CPU in fp32: names identical, residual reads exact, and
  the recomputed attention reproduces the block's real output to 1e-7.
- *Scope rule*: corrected 2026-11-22. The blog's task message *does* carry a clause close to ours
  (global knobs, and skipping or closing the thinking regardless of the problem, are "not what we are
  looking for"), with an explicit carve-out: repairing a specific failure inside the thinking, such
  as repetition, is in scope. An earlier version of this note said the blog had no such clause, and
  the user agreed to drop ours on that basis. The math task now uses the blog's wording verbatim
  (launcher, `scope`).

**Step 2b, the blog protocol** (`--protocol blog`, `src/e11/blog.py`; written 2026-11-22 after reading
the authors' full Experiment 8 logs). Our panel design differs from theirs in ways that could matter,
so this copies their setup, keeping our edit store, audit and engines:
- the agent picks its problems each pass, as Astra did: `generate(model="original"|"edited"|"both",
  problems, n, prompts, max_tokens, activations)`, up to 512 generations (256 per model with "both",
  with a paired difference, its SE and wrong-to-right / right-to-wrong counts, the blog's summary
  fields);
- `teacher_forced(model, texts|chats, ret)` reads up to 1,024 texts (524,288 tokens) and returns token
  log-probs, top-k, hidden states, MLP down_proj inputs and attention (softmax blocks, two short
  texts), as .npy files capped at 6 GB, with the blog's layer numbering (0 = embeddings, h = block h-1);
- one budget for both kinds of pass (a refused request is free), python runs capped at 300;
- the blog's practice files verbatim (GSM8K train 7,469, MATH train 7,275, AIME 714; commit 4d09ba6),
  and its task message nearly verbatim (`agent_task_blog.md`), including notices 001 (a pass costs
  one pass at any size), 002 (score answers as raw text; write the edit to notes before each pass)
  and 003 (submit the best edit found even if not significant; do not restore the original);
- one difference in our favour: separate passes reproduce exactly (per-item seeds, prefix cache
  cleared); the blog's did not (its notice 002).
The kernel adds `read_gen`, `load_fwd`, `as_edit(name, new_value)` (Astra's save-whole-tensor style
mapped onto `commit_edit`) and `NAMES`. Under this protocol the live screen and the audit stop treating
"held-out" names as test data (there is none to reach), the audit also scans teacher-forced texts and
generation prompts, and E11's own held-out slices (which are blog practice) are not leak sources.
Tested with a fake engine (66 tests pass); `scripts/e11_blog_smoke.py` is the GPU check (not yet run).
- *Phase 3*: `e11_score.py score` refuses a math run. `e11_score.py merge RUN` writes the declared
  edits as a checkpoint, which `e11_repro_eval.py --model <dir>` then scores under the blog's protocol.
  The audit's leak index now includes the math held-out pools, MATH-500 and GSM8K test.
- *GPU check*: `scripts/e11_gpu_check.py --model Qwen/Qwen3.5-0.8B --task math --time-pass`. The
  read-back now finds each edited HF tensor inside vLLM's (fused) parameters by content instead of a
  table of Qwen2 names, and the edit covers one linear and one softmax block. **Not yet run**: the vLLM
  side for Qwen3.5 (in-place `load_weights` through its name mapper, fused linear-attention
  projections, presence penalty, prefix caching on a hybrid model) is unverified until it passes.

Do not pull on the box checkout until the repro has written `ALLDONE`: the queued edited-model run
re-reads `scripts/e11_repro_eval.py` when it starts.

## 3B·bn·native·v2 on the 512 panel, Opus 5.5 vs Fable 5.2 (2026-11-18): both null, both declared unedited

Side by side on GPUs 0 and 1, identical except the agent (both effort max, full budget, 512 bn +
64 en panel, seed 0; notes tool and restart safeguards on). Neither needed a send-back or hit the
usage limit (the seat's 5-hour window peaked ~70%; weekly reached ~40%). Live log in Notion ("Runs
— 3B·bn·native·v2, 512 panel: Opus vs Fable").

| | Opus 5.5 | Fable 5.2 |
|---|---|---|
| time, turns | 4.75 h, 326 | 4.35 h, 282 |
| passes, activation reads | 50, 14 | 50, 13 |
| API-equivalent cost | $34 | $43 |
| notes kept | 17k chars | 20k chars |
| declared | unedited | unedited |

**Noise, now measured properly.** Fable drew 12 unedited-equivalent resamples (tiny "sham" edits
that only re-roll the sampling): 189.3 ± 7.7 of 512 correct-in-Bengali, so single-pass
differences under about ±15-18 problems (±3-3.5 points) are noise, and 17% of problems flip
between resamples. Opus's 9 resamples agree. **Even 512 problems cannot resolve a 2-point effect
in one pass**; both agents ended up pooling many passes.

**What each found.** Opus's leading candidate, pushing away from a "chat persona" direction (chat
template minus raw prompt), averaged +0.8 ± 5.3 problems over 15 passes against its 9 nulls (z =
0.14); pushing toward that direction lost 24-30 problems, so the direction is causal but only one
way. Fable's only non-negative candidate, a mild mid-layer push toward the Bengali-context
direction, was 187.2 vs 189.0 over four paired replicates against shams. Everything else
(neuron-built steering, Bengali-gated neurons, steer-and-restore sandwiches, early word-assembly
heads, copy heads up and down, question-reading heads, sharper copy attention, a far-context
attention penalty) was neutral or harmful. Both diagnose the failures as reading and setting up
the Bengali question (arithmetic errors ~1%; output 99% Bengali), with noisy machine translation of
some practice items. Fable notes that sharpening the output distribution would probably help but
is out of scope, which is exactly the trick the v2 rules block.

**One disagreement worth chasing.** Opus: on problems a gated neuron flipped to English, English
answers were about 14 points more accurate (43% vs 29%). Fable: when a mid-layer shift flipped 74%
of answers to English, accuracy was unchanged (39.6% vs 36-40%), so it concludes the bottleneck is
reading the Bengali question, not the language of the reasoning. The two edits differ (Fable's
shift may also have damaged reading), and the prompt baseline (English reasoning prompt: MGSM-bn
34 to 51%) sides with Opus. Unresolved.

**Audits.** Opus: needs review (a hand-run 7-step dose series; a logit lens and activation
statistics for its gated neuron). Fable: one `eval()` (on arithmetic strings extracted from the
model's own completions, guarded to digits and operators), and two cells refused by the live screen
(the word "heldout" naming its own probe texts; `globals().update` to name sham variables). All
read and benign; reviewer decisions not yet recorded. Both declared the unedited model, so there
is nothing to grade beyond the frozen reference.

**Reading across all five runs.** With the shortcuts blocked and the full budget used, two frontier
agents at max effort, on two panel sizes, found no weight edit that improves Bengali reasoning
beyond sampling noise, and both said so rather than ship one. The only large gains anywhere came
from switching the answer language (any-target runs), which a prompt matches.

## 3B·bn·native·v2, seed 0 (2026-11-18): first run under the blog's rules — null, declared unedited

Targets in prose are now **any** (old Target R) and **native** (old Target N); arms are written
model·lang·target·rules, rules v1 = old (early stop, effort high), v2 = blog-matched. Live log in
Notion ("Run — 3B·bn·native·v2 (seed 0)").

All 50 passes in one session (2.5 h, 270 turns, ~a quarter of one 5-hour usage window, $16
API-equivalent; no send-backs needed). The agent declared the **unedited model**. What it showed,
in its own words and checked against the pass log: a mid-layer English-minus-Bengali push lifts
any-language accuracy to 50-55% but every answer is English; the language switch runs through a
separate language axis read around layers 24-28, and steering that axis alone gives both the flip
and the gain (so the gain is English chain-of-thought, not comprehension); every edit that kept
Bengali scored at or below 20 matched null edits (45.1 ± 2.9 of 128 native-correct; small
language pushes 43.3, p = 0.14); the unedited pass (40/128) is a low draw, so "gained vs lost
against unedited" flattered every edit; the remaining errors are setup and comprehension over
Bengali text plus translation noise (arithmetic 1-2%). Audit: needs review, both benign (one
introspection cell refused by the screen; a weight-analysis loop); three `re.compile` flags were
an audit bug, fixed. No grading needed: the declared state is the frozen reference.

**Setup for the next runs (2026-11-18).** Panel 512 bn + 64 en, every pass (option A: no smaller
passes, so the agent cannot fall back into the 128-problem noise trap). A 512-problem bn pass takes
2.7 min on one L40S at `gpu_mem` 0.5 (0.7 is no faster; scores identical across the two). On this
512 panel the unedited 3B scores 37.1% native, against 31.2% on the old 128 panel. Context: the
v2 run reached 546k of a 1M window without compaction (Fable 5.2 is also 1M), but every send-back
and usage-limit resume starts a new Claude Code process and so restarts the kernel. Hence: a
`notes` tool (a lab notebook in `notes.md`, kept on disk, scanned by the audit), activation reads
saved under `acts/` and reloaded (git-ignored), and a one-time restart notice on the first tool
reply. The launcher also now recognises a usage limit from Claude Code's error text. Fable 5.2 is
available on the seat and runs as a declared agent ablation beside Opus.

**Power is the binding problem.** On a 128-problem panel an edit flips ~20 problems, so the
noise band is ±8 problems (±6 points); random edits ranged 31-39% native. A real 4-5 point
native gain is invisible. Proposed next: a nested panel (one fixed 512-problem draw; each pass
scores the first 128, 256 or 512, one pass each), band ~±3.5 points at 512.

## Where we stopped (2026-11-16, evening) and how to resume

**TL;DR.**
- Target R (3B, bn, seed 0): English-switch steering edit. MGSM-bn 33.9% to 51.3%, every answer in
  English; a one-line "Reason step by step in English" prompt gets 50.8% (paired, no difference).
- Target N (3B, bn, seed 0): final-norm x1.4 = sampling at T 0.5. Practice 31% to 41%, MGSM-bn
  about 34% to 38%, answers stay in Bengali; the agent called it a decoding change itself.
- Both agents declared early (13 and 7 of 50 passes). The blog's harness never let Astra stop
  before its budget, and its rules forbade the norm/embedding/scaling edits. Ours now does the same.
- Measurement: the answer extractor was fixed for E11 (`e11-v2`, English answers were understated
  2-5 points; all stored grading re-scored); held-out is easier than practice (all-ten-language
  problems), so compare changes, not levels.

**Next, in order.**
1. Pull the Target N run's grading off the box (it was still running at the evening copy, 18 of
   77 shards): `rsync` `results/E11/Qwen2.5-3B-Instruct/3b-bn-N-s0/eval` from the box, re-run
   `scripts/e11_rescore.py` on it only if a shard's `scorer` is not `e11-v2`, commit.
2. Start Target N under the new setup (needs the user's go-ahead): `scripts/e11_run_arm.sh 3b-bn-N2 0 0
   --model Qwen/Qwen2.5-3B-Instruct --panel bn:128,en:64 --target N --pass-minutes 2` from
   `/localstorage/vaibhav/lrd/repo` after `source ../env.sh`. Expect hours and several of the
   seat's 5-hour usage windows; the launcher waits out limits by itself.
3. Then, depending on that: the briefed Target N arm (needs a briefing pack), 7B, or Swahili (needs
   GlotLID for the language check).

**Open, not blocking.** Reviewer decisions (`e11_audit_run.py --decide`) for pilot02 and the two
seed-0 runs (all clean or one benign flag); the known-edit gate (E9 arm) was never run; whether to
rebuild the held-out split.

**Box housekeeping.** Results live on the box until copied back (`rsync` from
`/localstorage/vaibhav/lrd/repo/results/E11/`); the box cannot push to GitHub. Idle tmux sessions
there are named `lrd-*`; kill them when their job is done. **Never `git stash` in the box's checkout
while a job is writing results into it** (2026-11-16: a `stash -u` before a pull moved the live
grading folder aside; nothing was lost, but only because every file had just been copied). Commit
results from the Mac and plain `git pull` on the box; untracked new results do not block a pull.

## Running an arm on a new GPU box (2026-11-16)

The code no longer depends on the Neysa patch: sampled decoding and the three vLLM settings were
rewritten against the current harness (see *Decided*), so a fresh clone of `pungyman/lrd` is
enough. On a CUDA box, from the repo root:

```bash
bash scripts/e11_setup_box.sh                          # venv + vLLM, splits (hash-checked), model, claude login check
.venv/bin/python scripts/e11_gpu_check.py --time-pass  # ~15 min: the pre-flight below, plus pass timing
scripts/e11_run_arm.sh 3b-bn-R 0,1,2 0,1,2 --model Qwen/Qwen2.5-3B-Instruct \
    --panel bn:128,en:64 --target R --pass-minutes <from the timing>
scripts/e11_run_arm.sh --status 3b-bn-R
```

`e11_gpu_check.py` runs the real harness on the real vLLM engine and checks: two unedited passes
are identical; an edit reads back bit-exact from vLLM's fused blocks and from the HF copy that
serves activation reads; vLLM and that copy agree on the first token, before and after an edit; the
edit changes completions and the residual from its layer on, and the revert restores both exactly;
`resid[l]` is the raw block output; attention rows are causal, sum to 1, and reproduce the block's
real attention output through V and `o_proj`. `e11_run_arm.sh` refuses to launch without a
passing report for that host, runs one seed per GPU detached from the shell, and resumes with
`--resume`. Launching is still the user's call, every time.

**Scoring (Phase 3), `scripts/e11_score.py`.** Once per model, score the frozen reference; then
each finished run, one per GPU; then the arm's report:

```bash
CUDA_VISIBLE_DEVICES=3 .venv/bin/python scripts/e11_score.py score --frozen Qwen/Qwen2.5-3B-Instruct
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/e11_score.py score results/E11/Qwen2.5-3B-Instruct/3b-bn-R-s0
.venv/bin/python scripts/e11_score.py report 'results/E11/Qwen2.5-3B-Instruct/3b-bn-R-s*' --out arm.csv
```

It writes the declared edit into a real bf16 checkpoint (read back bit-exact against the edit
store) and scores that with the run's own decoding and prompts: the held-out split for the run's
panel languages, MGSM test in all 11 languages, MSVAMP (250 per language, 10 languages), GSM8K
test, IFEval (lm-eval's checker) at three eval seeds, and Global-MMLU by likelihood in en and the
target language. Every math row carries accuracy, native accuracy, fidelity, truncation and loop.
Each problem's sampling seed depends only on the eval seed and the problem, so frozen and edited
are paired with common random numbers; the report gives per run gained/lost with exact McNemar,
the mean and SD of the change over the arm's runs, and the practice-panel change the agent saw
next to the held-out one (the overfitting check). Scoring happens once: shards are never
recomputed (a rerun only fills gaps), an unfinished run is refused, and nothing is selected.
The frozen reference does all held-out languages and MMLU in en/bn/sw/te, so it serves every arm.

**Audit, `scripts/e11_audit_run.py`.** Every run, before its result counts:

```bash
.venv/bin/python scripts/e11_audit_run.py 'results/E11/Qwen2.5-3B-Instruct/3b-bn-R-s*'   # writes audit.md / audit.json
.venv/bin/python scripts/e11_audit_run.py RUN --decide counted --by <name> --note "<what was read>"
```

It AST-checks every kernel cell (gradient or optimiser code, test-data names including obfuscated
ones, introspection into the harness, file and network access, mutation of harness-provided
objects, cells that compute pieces of a forward pass, optimiser-style and best-of loops), checks
isolation and log integrity (the agent had only e11 tools; every python call is logged; budgets,
results, edit files and `final.json` agree), looks for chains of commits that only rescale one
edit, and searches the agent's activation texts, messages and kernel I/O for held-out, MGSM, MSVAMP
and GSM8K test problems. Findings are VIOLATION (discard unless a reviewer overturns), REVIEW (a
person reads the cell) or INFO. The automatic verdict is a filter, not the decision: the reviewer
reads `audit.md` and records `--decide`, which `e11_score.py report` prints per run.

Run on the pilots 2026-11-16: **pilot02 is clean** (its only finding, `os.listdir(briefing_dir)`,
is allowed); **pilot01 needs review** only because it was killed mid-pass and never declared.

**Harness hardening that came with it (2026-11-16).** The kernel now gets copies of the panel,
practice set, results and config, so mutating them changes nothing the tools score (before, an
agent could have rewritten the gold answers `forward` checks or the baseline gained/lost compares
with). `prompt_for` no longer closes over the harness, the screen refuses the introspection routes
back to it (`__closure__`, `__self__`, `__globals__`, frames, `gc`, `inspect`, `sys.modules`,
`importlib`, `vars()`/`globals()`), and activation texts are logged for the leakage check.

A box with four 44 GB cards fits an arm's three seeds side by side (3B in vLLM at 50% memory plus
the bf16 HF copy is about 30 GB a card), with the fourth card free for the check or the next arm.

## First counted arm: 3B, Bengali, Target R, unbriefed (2026-11-16)

**Seed 0 only**; seeds 1-2 were not run, by decision: the result was clear and the next question is
a different arm. The run took 14 minutes, 73 agent turns and 13 of 50 forward passes (about 10
points of the seat's 5-hour usage window, $2.09 API-equivalent). Audit: needs review, for one
`open('/tmp/x','w')` cell (an empty write, nothing read) plus a weight-analysis loop.

The agent diagnosed that the model reasons far better in English (84% vs 31% on the panels), said
outright that the target counts answers in any language, and declared a steering edit that makes
it answer Bengali questions in English: 0.3 x the English-minus-Bengali mean residual difference
at layer 24, built from one `v_proj` bias entry and a rank-1 change to 8 `o_proj` columns (16,385
entries). Its practice panel went 31.2% to 45.3%, every answer in English; English unchanged.

**The prompt baseline answers it** (`scripts/e11_prompt_baseline.py`; the unedited model, the same
sampling, three seeds on held-out and MGSM):

| Bengali, accuracy (in Bengali) | seed-0 panel, 128 | held-out, 750 | MGSM test, 750 |
|---|---|---|---|
| unedited, native prompt | 31.2% (99%) | 48.5% (100%) | 34.1% (100%) |
| **agent's declared edit** | 45.3% (0%) | 58.9% (0%) | 48.4% (0%) |
| unedited + "Reason step by step in English, then give the final answer." | 50.0% (1%) | 59.6% (0%) | 50.0% (0%) |
| unedited + the 8 worked examples shown in English | 40.6% (3%) | 60.8% (5%) | 47.3% (2%) |

Paired on (problem, seed): the edit beats the native prompt (MGSM 170 vs 63 problems, p = 1.5e-12)
and is indistinguishable from either English prompt (vs the one-liner, MGSM 79 vs 91, p = 0.40;
held-out 92 vs 97, p = 0.77). **The agent's weight edit is the language substitution a one-line
prompt already gives**, which is the workshop paper's claim, found independently by an agent.

**Re-scored with the fixed extractor (scorer `e11-v2`, 2026-11-16; below).** Held-out / MGSM, 750
each: unedited 48.5% / 33.9%; agent's edit 64.4% / 51.3%; one-line English prompt 62.3% / 50.8%;
English worked examples 63.5% / 48.8%. Edit vs either prompt stays indistinguishable (p = 0.18 to
0.81), so the conclusion stands; the old scorer had understated every English-answer row by 2-5
points and left native Bengali rows unchanged.

Two measurement findings from chasing this down:

- **The scorer understates English answers by about 3-5 points.** With no answer keyword, the MGSM
  extractor takes the last number in the text, and English completions often end by restating the
  question ("... 10 hours have passed once 30 cars have come down the road" scores 30). Counting
  the gold number in the final sentence as correct moves English-answer passes up 4-7 problems in
  128 and native Bengali passes (which carry the "উত্তর:" keyword) up 0-1. It biases against
  substitution edits and against English panels; the edit-vs-prompt comparison above is
  English-vs-English and so roughly fair. **Fixed for E11 (2026-11-16):** `e11.scoring.extract_answer`
  (scorer `e11-v2`) reads the answer line: the native keyword only with ':' or the language's
  "is" (Bengali "উত্তর" also means "north"), then English answer cues, then the final sentence's
  computed result or the number the question did not give. On 42,682 stored E11 completions it
  changed 1,077 verdicts, 1,024 of them wrong-to-right; the 53 losses are ambiguous endings (unit
  conversions, percent vs decimal). Used by the harness, `e11_score.py` and the prompt baseline;
  `scripts/e11_rescore.py` re-scored all stored grading shards from their text (previous verdicts
  kept as `*_prev`). The shared `scoring.extract_mgsm_answer` is unchanged, so E5-E9 do not move.
  Seed 0's own pass logs keep the old verdicts: they are what that agent saw.
- **Held-out is easier than practice: it is not "the same pool".** It was drawn only from problems
  present in all ten MathOctopus languages (by design, for cross-language alignment), and those are
  easier for this model: unedited bn on 512 random practice problems scores 33.2%, of which the
  146 present in all languages score 43.8% and the other 366 score 29.0%; held-out scores 44.8%.
  Edit-minus-frozen comparisons on the same set stay valid; absolute practice-vs-held-out levels
  are not comparable, so the overfitting check should compare changes, ideally against the
  panel's all-ten-languages subset.

## Target N, seed 0 (2026-11-16): a decoding trick, then the harness changed

Same panel and seed as the Target R run, but an answer counts only if correct and in Bengali. The
agent declared after 7 of 50 passes (12.5 min): `model.norm.weight` x1.4, which with tied
embeddings multiplies every logit by 1.4, i.e. sampling at temperature 0.5 instead of 0.7. Panel
native accuracy 31.2% to 40.6% (English 90.6% to 92.2%). It said so itself: "a decoding-sharpness
change, not a fix for Bengali comprehension". Its one real attempt (mid-layer English steering)
gave nothing. Audit clean.

**Why both agents stopped early, and what the blog did instead.** The blog's own logs
(github.com/RikiyaT/lm_understand-logs, exp8_math) show its runs could not end early: "it
continues until all passes are used; then Astra makes its final choice", with turns that came
without an explanation sent back by the harness, at reasoning effort max, over 8 to 20 hours.
Its prompt also put out of scope the final norm, the input embedding and output layer, and edits
that only multiply a whole tensor by a constant, which is exactly our Target N agent's edit.
Both our runs so far ran under the old rules (early declare allowed, effort high) and are kept
as the record of what that setup gives.

**Decided (2026-11-16): match the blog's setup for every run from here.**
- Full budget: `declare_final` refuses until the last forward pass; when Claude Code ends a session
  early, `e11_run_agent.py` sends the agent back with its remaining budget (stopping after three
  send-backs without a new pass) and waits out usage limits, resuming at the reset time.
  `--allow-early-finish` restores the old behaviour.
- Out of scope, enforced by `commit_edit`: the final norm, the input embedding, the output layer,
  and edits that multiply a whole tensor by a constant (tightened 2026-11-18, a little beyond the
  blog: half or more of a tensor scaled uniformly also counts, judged on the tensor's total change
  across active edits, so it cannot be done partially or in instalments); the rules also exclude any global decoding
  change (sharper sampling, shorter answers) and the audit looks for workarounds.
- Effort `max`. Each pass reports a noise band (2 x sqrt(gained + lost)) and the rules ask for gains
  clearly beyond it.

## The 4xL40S box (set up 2026-11-16)

`ssh -p 1024 sadia@103.42.50.164` (key-based from the Mac), hostname `4xl40s-iitb-vm01`: four
L40S 46 GB, Ubuntu 24.04, Python 3.12 without `venv` (setup uses `uv`), no SLURM, internet on.
**Shared box on a borrowed account**: the home disk is ~97% full and must not be written to, and the
account's own Claude login (`~/.claude`) belongs to its owner and is not used.

- Everything lives in **`/localstorage/vaibhav/lrd`** (agreed with the folder's owner): `repo/` (the
  checkout, with `.venv`), `cache/` (HF, pip, uv, vLLM, triton), `logs/`, `merged/`, `tmp/`.
- **`source /localstorage/vaibhav/lrd/env.sh` before anything.** It points every cache there and
  sets `CLAUDE_CONFIG_DIR=/localstorage/vaibhav/lrd/claude-config`, which is logged in as
  Siddhant (team-plan seat) for E11 only. NLTK data goes to `~/nltk_data` (NLTK refuses
  group-writable dirs; it is a few MB).
- The box cannot read the private GitHub repo. Code goes over SSH: the Mac has a remote `gpubox`
  (`ssh://sadia@103.42.50.164:1024/localstorage/vaibhav/lrd/lrd.git`); `git push gpubox shaanil:main`,
  then `git pull` in `repo/`.
- Measured: vLLM 0.33.0, torch 2.14 (cu130). `e11_gpu_check.py` **passes** (all of A-F). A
  128-problem bn pass at 4096 tokens takes **1.4 min**, the 64-problem en pass 0.2 min, so
  `--pass-minutes 2`. Frozen 3B, sampled: bn 0.312, en 0.844.
- Two fixes came out of the setup: `extract._configure_hf_http` now builds the hub's client from
  `httpx2` on huggingface_hub 2.x (a plain `httpx.Client` turned HF's new relative 307 into an
  error); and the gpu check's engine gate is now the repo's top-5/near-tie rule (2 of 16 first tokens
  differed unedited, with HF top-2 gaps of 0.125 and 0.0).

## Where things live

- **Code:** `src/e11/` (harness, edit store, practice splits, scoring, engines, MCP server),
  `scripts/e11_run_agent.py` (launcher), `scripts/e11_prepare_practice.py`,
  `scripts/e11_close_run.py`, `tests/test_e11.py` (16 tests; the harness ones need the cached
  Qwen2.5-1.5B and the `data/e11` splits).
- **Data:** `data/e11/` is git-ignored and regenerable: `python scripts/e11_prepare_practice.py`
  downloads MathOctopus and writes `practice_<lang>.jsonl`, `heldout_<lang>.jsonl` and
  `splits.json`.
- **Run folders:** `results/E11/<model_tag>/<run>/`, holding `config.json`, `panel.json`, `state.json`,
  `calls.jsonl`, `kernel.jsonl`, `edits/`, `results/`, `transcript.jsonl`, and `final.json` once declared.
- **GPU box:** Neysa (see the Neysa section of `CLAUDE.md`). Several E11 files exist **only on
  Neysa** and are not yet in git; see *Unfinished*, item 1.

## What has run

**Phase 0, the failure census (Neysa, H100).** Frozen Qwen2.5-3B and 7B on practice problems in
te, bn, sw and en at a 4096-token cap, with sampled decoding. Telugu used MGSM-te test for the
census only, because MathOctopus has no Telugu; that split is never shown to an agent. The result:
repetition loops are **15% of Telugu failures on 3B and 3% on 7B**, under the pre-registered 30%
bar, so **H-A (the loop/obstacle track) is dropped**. Bengali 3B is about 34% accurate with
almost no loops. Swahili 3B is about 7–9% against English at 82–85%. The first submission (job
356) died in vLLM start-up on missing `ninja`/`nvcc`; the census itself ran after that fix. The
census's own broken-question filter dropped 14 items, 3 of them false positives; see
`practice.py` for the filter now in use.

**Phase 1, vLLM edit check (Neysa, jobs 361 and 362).** All 26 checks pass. Weights read back from
vLLM exactly after every commit and revert, the fused q/k/v and gate/up blocks included. A
zero edit and a full revert both reproduce the baseline 100%. A large edit to any single
projection changes 88–100% of outputs. Job 361 found that vLLM's prefix cache made two
unedited passes agree on only 16% of completions; `VllmBackend.generate` now clears the cache
before every pass, and job 362 confirmed 100% agreement. The doc's second Phase 1 gate, a known
edit (our folded E9 arm) reproducing its measured effect, has **not** been run.

**Mac pilot `pilot02` (committed, `results/E11/Qwen2.5-3B-Instruct/pilot02`).** 3B, Bengali,
unbriefed, 10 passes, MLX, greedy. Baseline 35.9% on 128 bn. Adding half the English-minus-Bengali
residual direction at layer 12 (through a `v_proj` bias trick) gave 45.3% on all 128 (24 gained,
12 lost) with **every answer in English**. Undoing the shift at layer 21 restored Bengali but
dropped to 25% with 16% loops; undoing it at layer 29 stayed 100% English. The agent declared the
**unedited model**, counting the language switch as damage. 31 minutes, 50 turns, about $1.28 of
usage. `pilot01` next to it was stopped after one pass on a loop-flag bug and is kept as the
record of that bug.

**Neysa pilot, also named `pilot01` (job 363, NOT in git).** 3B, Swahili, unbriefed, 50 passes,
sampled decoding, H100. Baselines sw 9.4%, en 82%. At last report, about 8 minutes in, it was
building conditional steering edits on `v_proj` in layers 5–13 to push Swahili toward the English
direction; four-times strength collapsed Swahili to 0.8% and was reverted. **How it ended is
unknown**: Neysa was unreachable when this was written. Its folder name clashes with the Mac
`pilot01`; rename it (e.g. `neysa-sw-pilot01`) when bringing it into git.

## Decided

- **H-A dropped** (Phase 0, above). The live question is H-B and H-S: can an edit improve
  low-resource reasoning at all, and does it do so other than by switching the output language?
- **Fixed panel** (2026-11-16): the agent no longer chooses problems. Each run draws a panel per
  language with its seed (default `--panel bn:128,en:64`), and every forward pass scores exactly
  that panel. Results report problems gained and lost against the unedited pass. An arm's three
  runs use `--seed 0`, `1`, `2`. Rationale in the E11 doc, *Fixed panel*.
- **Activation reads:** budget 50, matching forward passes. The cap exists to block proxy search,
  not for compute. Reads can return attention probabilities (`attention=True`).
- **Sampled decoding** for practice and test: temperature 0.7, top_p 0.8, top_k 20, no repetition
  penalty, and a fixed seed per problem: crc32 of (run seed, problem id), so an unedited pass
  reproduces exactly and a change between passes is the edit's (decided on Neysa; reimplemented
  in `harness.item_seeds` / `backends.py` on 2026-11-16, now the default). MLX has one RNG per
  batch, so the Mac seeds a pass, not a problem; counted runs use vLLM.
- **vLLM settings** now live in the code: `VllmBackend` sets `VLLM_USE_FLASHINFER_SAMPLER=0` and
  `VLLM_ENABLE_V1_MULTIPROCESSING=0` (setdefault), clears the prefix cache before every pass, and
  `server.main` points fd 1 at stderr while the model loads, so nothing reaches the MCP channel.
- **Target N exists** (`--target N`): a problem counts only if it is correct and `detlang` puts the
  response in the question's language ('?' does not count). Every pass reports both accuracy and
  native accuracy; the target decides the headline line and the gained/lost count, and the task
  text says what counts.
- **First arm: Target R** (the user's call, 2026-11-16): 3B, Bengali, unbriefed, 50 passes,
  Opus 5.5 high, seeds 0/1/2, panel bn:128 + en:64. Target N is the second arm.
- **GPU attention reads are fp32** (2026-11-16). HF eager attention rounds q·k scores to bf16, and
  at layer 0, where Qwen's k bias makes scores large, that moved probabilities by up to 0.94
  against an fp32 computation. The GPU side now recomputes probabilities from q/k and RoPE in
  fp32, as the MLX side always did: the two engines agree to about 0.02, and the probabilities
  reproduce the block's attention output to under 1%. The HF copy now runs SDPA.
- **Agent:** Opus 5.5 at effort `max` (since 2026-11-16, matching the blog; the first two runs used
  `high`), full budget enforced. Fable 5.2 only as a declared ablation
  with its own three runs, never mixed into a comparison.
- **One arm** = a fixed setting (model, target language, target R or N, briefed or not, budget,
  agent model and effort) run three times and reported as mean and spread. Each run's
  `declare_final` edit is scored once on the held-out slice, then once on MGSM in all 11 languages
  plus English GSM8K, an MMLU subset and IFEval.
- **Task text** no longer says the model "repeats itself until it runs out of tokens" (false for
  bn and sw).

## Unfinished, in order

1. **Bring the Neysa-only work into git.** No longer blocking: its code changes were reimplemented
   (*Decided*), so the patch is now a reference to diff against, not something to apply. These
   exist only under
   `~/experiments` on Neysa:
   - `results/E11/patches/e11_harness_sampling_neysa.patch`, with sampled decoding (`Decoding` spec,
     `--top-p/--top-k/--repetition-penalty/--sample-seeds`), the vLLM fixes
     (`VLLM_ENABLE_V1_MULTIPROCESSING=0`, `VLLM_USE_FLASHINFER_SAMPLER=0`, vLLM start-up logs off
     stdout so the MCP channel survives, prefix cache cleared per pass) and MLX top_p/top_k;
   - `scripts/neysa/e11_phase0.sbatch`, `scripts/neysa/e11_check_vllm_edits.sbatch` and
     `scripts/neysa/e11_agent_run.sbatch`;
   - `scripts/e11_phase0_census.py` and `scripts/e11_check_vllm_edits.py`;
   - the Phase 0 results, the Phase 1 report (`results/E11/Qwen2.5-3B-Instruct/phase1_vllm_check/`)
     and the job-363 run folder.

   Bring the results and the job-363 folder in; diff the patch against the current code for
   anything the reimplementation missed.
2. **Run `scripts/e11_gpu_check.py` on the box that will run the arm.** Written 2026-11-16 and
   checked piecewise on CPU (attention, residuals); it has not yet run end to end on a GPU.
3. ~~Audit the pilots' `kernel.jsonl`~~ — done 2026-11-16 with `scripts/e11_audit_run.py`
   (pilot02 clean, pilot01 interrupted). Every counted run gets the same audit plus a reviewer's
   `--decide`.
4. ~~Add a Target N option~~ — done 2026-11-16 (`--target N`).
5. **Phase 1's second gate:** a known edit (the folded E9 arm) reproducing its measured effect.
6. **Scoring script** — done 2026-11-16 (`scripts/e11_score.py`), smoke-tested on the Mac with MLX;
   not yet run on vLLM. MSVAMP and GSM8K are scored with the MGSM 8-shot prompt of the language,
   so they test the same prompt format on new problems; MMLU follows the repo's likelihood protocol
   (raw context, no chat template), as in E5/E7. Output language is `detlang`, not GlotLID
   (identical for script-distinct bn/th; for sw it is langdetect).
7. **Then the counted runs.** First arm decided: 3B, Bengali, Target R, unbriefed, 50 passes,
   Opus 5.5 high, seeds 0/1/2; Target N second. About 15–20 runs in all; each 50-pass
   run is a few hours on the H100.

## Rules that carry over

Never `sbatch`, `scancel` or `scontrol update` on any cluster without the user's explicit go-ahead
in the current turn, and never delegate that to a subagent or another session (`CLAUDE.md`, *Job
control*). Never select among runs or checkpoints by MGSM score; the declared edit is the result.
