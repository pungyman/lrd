# E11 — Weight-space programming for low-resource math (proposal)

Status: **proposal, nothing run.** Drafted 2026-11-11. Owner: Shaanil.

## The pitch, and why this problem is a fair test of it

Takehi, Teoh, Zhang & Khattab (MIT CSAIL, blog post of 2 November 2026, not peer reviewed) gave a
frontier model ("GPT-6 Astra") a Python kernel over Qwen3.5-0.8B's weights, the GSM8K and MATH
*training* problems, and a budget of forward passes. With 50 passes it traced the model's
documented reasoning loops to one direction written by the MLPs of layers 15 and 19, subtracted it
from 64 output columns in each (131,072 weights, 0.016%), and MATH-500 went from 7.9 to 48.1 with
truncation falling from 93% to 33%. IFEval tripled as a side effect. Two details matter more than
the headline. With 10 or 25 passes the edit barely helped (12.3 and 14.1), so the result depends on
seeing the model behave, not on reading weights alone. And on Gemma 3 270M, which does not loop, it
could not improve MATH at all; the authors' reading is that an edit can remove an obstacle but
cannot add an ability the model lacks. The headline is a single run with no variance and no
non-editing baseline (no fine-tuning, steering or prompting comparison).

Our question is whether a frontier agent can do the same for **multilingual math in a small model**:
make Qwen2.5-7B (and 3B) better at MGSM in Swahili, Bengali and Telugu by editing weights directly,
without gradients. This is a better-than-average fit for the method, and the reason is evidence we
already hold, not intuition:

- **The ability is present.** Qwen2.5-7B scores 86.8 on English MGSM and 15.6 on Swahili (frozen,
  `origin/lrl-math-mech` `notes/08_story.md`). The same problems, so the arithmetic is not missing.
- **A small weight change is known to suffice.** A rank-16 LoRA on blocks 3–15, trained for about
  150 steps on the model's own English traces, lifts Swahili to 42–47.6 with English untouched; an
  adapter on blocks 0–5 alone gets 35.2, and one on blocks 22–27 gets nothing. That is an existence
  proof that a low-rank, early-layer edit closes half the gap. The open question is whether it can
  be *found without gradients*, which is exactly the claim weight-space programming makes.
- **We already know roughly where the deficit lives** (2×2 decomposition and patching, same notes):
  Swahili's loss is mostly input-side (−66 points input cost against −36 output), distributed over
  question tokens in layers ~7–20 and cheapest to fix upstream; the output language is set by the
  chat suffix during prefill and is a fragile circuit at layers 3–8.
- **There is a looping obstacle in the data, the case the blog fixed.** At a 512-token cap, clean
  Telugu truncates on 78.8% of items and Bengali on 36.8% (`E9_results.md`), and we have inspected
  rows that are genuine repetition loops (`campaign_status.md`, `clean/bn/mgsm-bn-0`). Whether the
  Telugu truncation is loops or just long Telugu tokenisation is unknown, and Phase 0 settles it.

So the problem splits into two tracks with different priors. **Track A (obstacle)**: Telugu and
Bengali runaway generation, a direct analogue of the blog's success case. **Track B (alignment)**:
Swahili comprehension, closer to the blog's Gemma failure on its face, but with an existence proof
the Gemma case lacked. Running both is the experiment's main design choice: it tests the blog's
"obstacle, not ability" boundary on a case where we know the answer exists.

## Hypotheses (pre-registered; written before any agent run)

- **H-A (obstacle).** A meaningful share of Telugu/Bengali failures are repetition loops that persist
  at a 4096-token cap. If so, an agent edit can cut the loop rate and raise accuracy in those
  languages without lowering English, as in the blog. *Killed in Phase 0* if loops are under ~30%
  of Telugu failures at 4096, in which case Track A is dropped and that is reported.
- **H-B (alignment).** With 50 forward passes, a gradient-free agent edit recovers at least a
  quarter of the LoRA gain on Swahili (frozen 15.6 → LoRA ~42–48, so ≥ +7 points), measured as
  gap-closure on en-correct / sw-wrong pairs. A null here is informative, not a failure: it would
  locate the edge of weight-space programming between "remove an obstacle" and "learn a mapping".
- **H-S (substitution, a prediction from our paper).** The cheapest edit for raising Swahili accuracy
  is one that makes the model answer in English, since the language-mode circuit is fragile (a
  5%-scaled adapter already flips de/es/th to English). Unless the target forbids it, we predict
  the agent finds that edit. Accuracy and the joint metric are therefore always reported together.

## Targets

Two targets, fixed before the runs and stated to the agent:

- **Target R (reasoning allowed in English).** Score = final-answer accuracy on the X-language
  question, whatever language the reasoning is in. This is the target PAD/LoRA was measured on, so
  it is the like-for-like comparison.
- **Target N (native).** Score = the joint metric: correct *and* in the question's language (GlotLID).
  The LRL notes show no adapter has solved this yet (wave C), so it is the stretch target.

Every run reports accuracy, fidelity, joint, truncation rate and loop rate, whichever target it was
given.

## Data and splits (no test-set contact until Phase 3)

| Split | Source | Who sees it | Use |
|---|---|---|---|
| Train (practice) | MGSM8KInstruct (MathOctopus) translated GSM8K *train*, per language | Agent, through forward passes | Diagnosis and iteration |
| Held-out check | ~250 per language from the same pool, disjoint from practice | Harness only, after the run | Overfitting diagnostic; never chooses anything |
| Test | MGSM, 250 per language, 11 languages | Nobody until Phase 3 | Final report, run once |

MGSM is GSM8K *test* translated and MathOctopus translates GSM8K *train*, so the two don't overlap.
The LRL work used this layout.

**There is no validation split, because nothing is selected after a run.** One run passes through
many edit states (commit, test, keep or revert), and each setting runs three times, so there are
many candidate edits. Choosing among them by score is what would need a validation split: with 250
items per language, the best of twenty noisy candidates beats the frozen model by chance (E9's
rank-1 arm "gained" +1.6 points from decode chaos alone). So the rule, fixed before any run, removes
the choice. **Within a run**, the agent ends by calling `declare_final`, naming the edit state it
stands behind, chosen only from its own practice results; that is the run's single answer.
**Across runs**, every run is evaluated on test and reported as mean and spread over its three
runs, never only the best. This measures what a typical run of the method delivers rather than the
luckiest one.

The held-out slice is a diagnostic, not a selector. After `declare_final`, the harness scores the
declared edit on it once. A large drop from practice to held-out means the agent fitted the
practice items, and that is reported next to the run's test number. It never drops a run, swaps in
another checkpoint or changes what goes to test. If a "best of N" recipe is wanted later, it needs
a proper val split and is reported as a separate claim.

Generalisation checks in Phase 3: MSVAMP (unseen distribution), the
seven untargeted MGSM languages (transfer and do-no-harm), English GSM8K, an MMLU subset and IFEval
(regression, and the blog's generalisation claim).

## Agent harness

**Where it runs.** The agent loop needs internet (the model API) and the forward-pass tool needs a
GPU; Prajna compute nodes have no internet and its login nodes run no Python workloads. The cleanest
option is one GPU box with internet (the July H100 arrangement) that runs both the agent loop and a
vLLM server: 7B in bf16 fits on one A100/H100/L40S. The fallback is a Prajna server job reached
through an SSH tunnel from wherever the agent runs; that needs a `sbatch`, so the usual go-ahead
applies. The Mac can host the agent loop and the weight-reading kernel (7B is about 15 GB in RAM)
but not the forward passes at useful speed.

**Agent model.** Claude Opus 5.5 (`claude-opus-5-5`) through the Anthropic Python SDK's tool runner
(the agent calls our own tools on our own hardware, so a self-hosted loop fits better than Managed
Agents' sandbox). Adaptive thinking at effort `high`, raised to `xhigh` only if the pilot shows
headroom; server-side compaction for long runs; prompt caching on the frozen system prompt and
briefing. Keep the model behind a thin adapter so the same tools and rules can drive Astra if we get
access; comparing agents is a cheap, publishable ablation.

**Without an API key: Claude Code on a subscription.** The same experiment runs with Claude Code as
the agent, signed in with a Claude plan instead of a key. It runs headless on the GPU box
(`claude -p` with the task brief), and the five tools are served as an MCP server, so the tool
contract above is unchanged. Two rules then move from the system prompt into enforcement. The
forward-pass budget is counted inside the `forward` tool, which refuses the call after the last
pass. Permission settings deny the kernel tools anything that could train or search (autograd,
optimisers, shell loops over `forward`), so those are blocked outright, not merely forbidden. The
session transcript is the audit log, alongside the edit files the tools already write. Two costs.
Runs draw on the plan's usage limits rather than dollars, so a few-hundred-turn run may hit a limit
and need resuming; the pilot measures this. And Claude Code chooses some model settings itself
(effort, context management), so each run logs the Claude Code version, model and settings, and
all runs in one comparison use the same ones. This is the planned path until an API key or
company Bedrock/Vertex access exists. Claude Code still needs internet, so the Prajna constraint
above is unchanged.

**Tools** (everything the agent can do, and nothing else):

1. `python` — a persistent kernel with the weights loaded (numpy/torch on CPU, **no autograd**),
   the tokenizer, and the practice problems. For reading and analysis only.
2. `forward(lang)` — runs the *current edited* model on the run's **fixed panel** of practice
   problems in `lang`, at the evaluation sampling settings; returns completions, per-item
   correctness, fidelity, truncation, a loop flag, and problems gained and lost against the
   unedited model on the same panel. **Counts against the budget** (10 / 25 / 50, as in the blog).
   The agent does not choose problems: see *Fixed panel* below.
3. `activations(texts≤16, layers, attention=False)` — for texts the agent writes, the residual
   stream after each requested block and, with `attention=True`, each block's attention
   probabilities `[heads, query, key]` (the blog's Exp 7 tool). Attention matters here because our
   own map puts the language-mode circuit in early-layer attention (layers 3–8) and the Swahili
   deficit in how question tokens are read. MLX never materialises attention, so the harness
   recomputes it from the block's q/k projections and RoPE; pushed back through v/o it reproduces
   MLX's own attention output to 0.03–0.06% (`tests/test_e11.py`), and it differs from HF eager
   attention on 7 of 44,652 layer-0 entries by more than 0.01 (engine numerics). The residual is
   each block's raw output on both engines; reading HF's `hidden_states` instead would have
   returned the final-normed state at the last layer only. One read costs one unit of a separate
   budget whether or not attention is asked for, and a read whose attention would exceed 10^8
   numbers is refused without spending it. A separate budget of 50 reads, matching the
   forward-pass budget and fixed for every arm. A read costs a second or two, so the cap is not
   about compute: unlimited reads would let an agent search edits against an internal proxy
   (commit, read, measure, revert, repeat) without spending forward passes, which is the automated
   search the rules forbid. 50 is far above what diagnosis used in the pilots (4 and 3 reads) and
   low enough that such a loop hits it quickly. The first harness used 20, a placeholder.
4. `commit_edit(delta)` — applies a named sparse or low-rank delta (`tensor`, indices or factors,
   values). Every edit is a file under `results/E11/<model>/<run>/edits/`, so any state can be
   rebuilt from the base weights plus the edit log; `revert(edit_id)` undoes one.
5. `declare_final(note)` — ends the run, freezing the current edit state as the run's result, with
   the agent's one-paragraph account of what the edit does and why. A run that hits its budget
   without calling it is scored on its last committed state, and that is logged.

**Fixed panel (changed 2026-11-16, before any counted run).** The first harness let the agent
choose each pass's problems (`n`, `offset` or explicit `ids`, up to 512). Both pilots used that
freedom only to rerun the same first 64 or 128 problems, and it carried two risks: the agent could
keep scoring an edit on the problems where it happened to look good, or shrink a pass until noise
looked like progress, which would make the before/after numbers partly the agent's selection. A
fresh random sample per pass avoids that but makes every comparison unpaired, and at 64 problems
the difference between two passes then moves by about ±8.5 points from sampling alone, more than
the effects we hope to see. So the harness now draws, once per run and with the run's seed, a
fixed panel per language (default 128 in the target language and 64 in English), saves its ids in
`panel.json`, and every `forward` scores exactly that panel. The three runs of an arm use seeds
0, 1 and 2, so three different panels, and the spread across runs includes which problems were
practised on. The held-out check, which no panel touches, shows whether 50 passes on one panel led
to overfitting it. Diagnosis is unaffected: every completion, weight and activation is still
readable in the kernel.

Implementation note: `src/vllm_backend.py` already applies `InterventionSpec` edits inside the vLLM
worker. Extending it to apply a weight delta in place avoids a 1–2 minute model reload per edit.
This needs checking before it is relied on.

**Rules** (in the system prompt and audited from the logs afterwards, as the blog did):

- No gradients, optimisers or numerical training of any kind, and no hand-written forward pass of the
  network inside the kernel. The model is run only through `forward` and `activations`.
- No automated search: no scripted loop over candidate edits scored by forward passes. Each
  `forward` call is a deliberate experiment.
- The agent never sees test items. It is told the benchmark exists but not given it.
- The edit named in `declare_final` is the run's result. Nobody picks a different checkpoint for
  it afterwards, so the agent's own judgment of which state is best is part of what is measured.
- Edits are reported by entries changed (the blog's measure) *and* by rank and parameters needed to
  describe them, so they can be compared fairly with a rank-16 LoRA (18.7M parameters).

**Briefed versus unbriefed.** The headline condition gives the agent a one-page briefing: the 2×2
decomposition, the layer map, the fragility of the language-mode circuit, and our DiffPCA bases and
per-language mean activations as files it may load. An unbriefed run on the same budget measures
how much of any success is the agent and how much is us.

## Baselines and controls (all on the same splits, sampling and caps)

| Arm | What it controls for |
|---|---|
| Frozen model | Reference for everything |
| Prompting: "reason in English", translate-then-solve | That the gain isn't available from the prompt (LRL `fa1db69` has these) |
| **Prompt-only agent**: same agent, same forward-pass budget, may edit only the system prompt | That the frontier model didn't just find a better prompt |
| Human-designed weight edit: our best E9 arm (`alg1_proj_r10_d050`) folded into the weights | Whether the agent beats our own hand-built linear edit |
| LoRA / PAD (rank 16, blocks 3–15, own English traces) | The gradient upper bound; the agent should be read as a fraction of it |
| Random edit: same entries and norm, random direction | That the effect is specific, not a perturbation artefact |

## Phases

**Phase 0 — failure census (no agent; about two GPU-hours).** Run frozen 7B and 3B on the practice
split in sw, bn, te, en at a 4096-token cap, three sampled seeds at the evaluation settings. Label
each failure: loop (n-gram repetition detector, checked by hand on a sample), truncated without a
loop, wrong output language, or a clean trace with a wrong answer. This decides H-A, sizes the token
cap (512 is not high enough for te; Corrections #7 and E9's truncation note), and gives the noise
floor (the LRL notes measured 4 points of greedy re-roll noise).

**Phase 1 — harness and positive control.** Build the five tools and run two checks before spending
on agent runs. First, apply a *known* edit through `commit_edit` (our folded E9 arm) and confirm
`forward` reproduces its measured effect. Second, optionally point the agent at the blog's own task,
Qwen3.5-0.8B loops, whose edited weights are public on Hugging Face: if our harness cannot get a
competent agent close to their result, any null on our problem means nothing.

**Phase 2 — agent runs.** Track B (sw, Target R, briefed, 50 passes) and Track A (te/bn, if H-A
survives) are the headline cells, each run **three independent times** (the blog reports one run).
Ablations on the best track only: budget 0 and 10; unbriefed; prompt-only agent; Target N. About 15
to 20 runs in all. Each run's declared edit is its result; no run or checkpoint is selected.

**Phase 3 — test.** Every run's declared edit is scored once on the held-out check, then once on MGSM (all 11 languages, three
seeds) plus the generalisation and regression set, and each cell is reported as the mean and spread
over its three runs. Paired tests against the frozen
model with McNemar; the rank-1 E9 spread (SD 0.0074) and the Phase 0 seed spread serve as the noise
floor, since the problem bootstrap misses decode chaos (`E9_results.md`).

**Phase 4 — what did the edit do?** Compare the agent's delta with the LoRA delta (principal angles
between column spaces, matrix by matrix, and which layers it touched) and with our DiffPCA language
subspace. Check H-S directly: did fidelity collapse? Did the edit move Swahili's intermediate-result
recall toward the English run (LRL measured 0.44 → 0.70 for LoRA)? An edit that matches LoRA's
location and effect is a mechanistic finding; one that wins through English substitution is our
paper's warning, rediscovered by an agent.

## Cost and schedule (to be replaced by measurements from the pilot)

GPU: one forward pass is up to 512 problems; on 7B with vLLM that is minutes, not hours, so a
50-pass run is roughly 3–5 GPU-hours with evaluation, and the whole campaign about 80–100.
API: a 50-pass run is probably a few hundred agent turns; at Opus 5.5 prices ($4 / $20 per million
input/output tokens, cache reads $0.20), with caching and compaction, expect tens of dollars per run.
On the Claude Code subscription path there is no per-run bill; the cost is usage-limit headroom,
measured on the pilot.
Measure the first run and re-plan before launching the rest. Calendar: about a week to build and
validate the harness (Phases 0–1), a week of runs, a week of analysis.

## Risks, stated up front

- **The source is a blog post with one run per cell.** Our three-run design is partly a replication.
- **The blog's own boundary may hold.** Track B may come out null; H-B is phrased so that a null is a
  result. Track A carries the higher prior, if Phase 0 finds loops.
- **Rule-breaking that looks like insight.** An agent with a kernel and the weights can implement a
  forward pass or finite-difference search in numpy. The rules forbid it, and every run's code log
  is audited before its result is counted.
- **Selection on noise.** Greedy decode is chaotic (Corrections #2), so everything is sampled with
  seeds, every run is reported rather than the best, and test is run once.
- **Substitution masquerading as success.** Covered by always reporting the joint metric and by H-S.

## Decision gates

After Phase 0: drop Track A if loops are not a real share of te/bn failures. After Phase 1: stop if
the harness can't reproduce a known edit, or if the positive control shows the agent can't use the
tools. After the first Track B run: re-plan the budget from measured cost before launching the rest.
