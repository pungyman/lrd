# E12 — reading vs reasoning: three ways to close the low-resource maths gap

Design agreed with the user on 2026-12-19. Nothing in here has been run yet except where a section
says so. The user sanctioned the **core** of the run list at the end on 2026-12-19 (A, B, C, D, E1,
G); the extras (agent-searched prompts, LoRA extras, locus rerun and combinations) are not
sanctioned, and neither is sharing GPUs with other people's jobs. The public repo for this work is `pungyman/reading-vs-reasoning` (renamed
from `pungyman/lrd` the same day).

## Objective and motivation

Make small language models (Qwen2.5-3B and 7B Instruct) better at grade-school maths in
low-resource languages. The motivation is that these models already do the maths in English (about
89% on the same problems), so the ability is there and the gap should be unfamiliarity with the
language. The working thesis, from the E11 results, is that "unfamiliarity" is two problems:
**reading** the question (comprehension, which prompts cannot fix) and **reasoning in the
language** (which a one-line "reason in English" prompt already fixes). The deliverable is a
write-up — problem, motivation, methods, findings — whose spine is that split, with three methods
used as instruments to show which half each one reaches. Venue undecided (the user leans blog
post, 2026-12-19); it is a **new** piece, separate from the language-substitution workshop paper.
Dadhichi's PAD draft on `origin/lrl-math-mech` is set aside for now; whether the two are merged or
only one is submitted is deferred.

## Scope

Models: Qwen2.5-3B-Instruct, Qwen2.5-7B-Instruct. Languages: Bengali, Telugu, **Swahili** (added
for breadth; largest gap, input-dominated). Targets, as in E11: **R** (accuracy, any answer
language) and **N** (correct and in the question's language). Splits are E11's: `data/e11/`
practice and held-out (250 held-out problems, parallel across bn/sw/en; Telugu from Sarvam's GSM8K
test, 792 practice), plus MGSM. Scoring is E11's (`e11_score.py`, scorer `e11-v2`, three eval
seeds, paired McNemar against the frozen model).

## Method 1 — weight-space programming (E11)

Done: 16 Opus 5.5 runs (2 models x bn/te x R/N x 50/100 passes), all scored, none audited, and the
locus tests on three Telugu runs (`scripts/e11_locus.py`; results in `E11_status.md` once written
up). To add: the same eight-run grid for Swahili, for uniformity. The Fable 5.2 twins are dropped;
the few that finished go in an appendix. Every run quoted is audited first
(`scripts/e11_audit_run.py` plus a human decision). New agent runs use the user's own premium seat.

**Known caveat on the locus test.** The vLLM prefix-cache trick caches whole 16-token blocks, so
the last 1–16 prompt tokens (the chat template's closing tokens and at most the question's last
few) run under the *answer* weights. "Reading only" is therefore slightly understated and "writing
only" overstated. Rerun with an exact boundary before those numbers are published.

## Method 2 — prompting

Hand-written prompts on the unedited model, every model x language, all in
`scripts/e11_prompt_baseline.py`: `native` (the harness's own prompt, which is already eight MGSM
worked examples in the question's language, so it is both the baseline and the "native examples"
prompt); `zero_shot` (no examples); `instruct_en` ("reason step by step in English");
`translate_en` (translate into English, then solve); `exemplars_en` (eight English worked
examples); `glossary` (a short maths glossary, target language to English, answer kept in the
language). `instruct_en`, `translate_en` and `exemplars_en` address R; `native` and `glossary`
address N.

The glossaries are `src/e11/glossary/{bn,te,sw}.json`, 43 terms each. They were written by Claude on
2026-12-19 from the most frequent words in each language's practice questions (quantity, comparison,
fraction, rate, money and time words; every term occurs in the practice text) and **have not been
checked by a native speaker**. No held-out or MGSM text was read to build them. The glossary is the prompt analogue of the agent's Telugu "dictionary" neurons.

**Agent-searched prompts**: the same agent and budget, allowed to change only the prompt; 12 runs
(every model x language x target, 100 passes). This answers "the agent would have done as well by
searching prompts". `e11_run_agent.py` has no prompt-only mode yet; it must be built.

**Translation ceiling**: a strong model translates each target-language question back into English
and the unedited Qwen solves that. Because held-out and MGSM are parallel, the English originals
give the true ceiling (about 89%); the back-translation shows how much of the gap is the dataset's
own translation noise, which no reading fix can recover.

## Method 3 — LoRA with read and write adapters (PAD, redesigned)

PAD is Dadhichi's QRE-LoRA (read) plus native-output adapter (write). We keep its core and change
what is needed to put it on the agent's footing.

**Principle.** The adapter may learn the language, never the maths: every training target is the
model's own correct solution, never a human one.

**Where each is active.** Read: the whole prompt (opening template, question, the five closing
template tokens). Write: the five closing template tokens and every generated token. They overlap
on the closing tokens, where the answer language is set.

**Training.** Read adapter: target-language question in, the unedited model's own correct English
solution to the English version of the same problem out; one example in five is English-to-English.
Write adapter: trained afterwards on top of the read adapter, which is **frozen** (so "read alone"
and "read inside the pair" are the same object and gains can be attributed; PAD also found a write
adapter trained separately fails on composition). Its target is the model's own correct
target-language solution; where none exists, the model's English solution translated by the model
with a digit check. R is served by the read adapter alone, N by read plus write.

**Shape and data.** Rank 16, alpha 32, dropout 0.05, all layers, all seven projection matrices
(about 40M parameters on 7B, 30M on 3B); a rank-1 arm for size. One adapter pair per model x
language, three training seeds. Data is the agent's 512 practice questions and no more (the
ceiling for now), with a data curve at 64/128/256. No language-detector gate; harm to English is
measured on the E11 off-target panel instead. All layers rather than PAD's blocks 3–15 because
that placement was chosen on MGSM, which is a test set here.

**Loss and optimisation.** Cross-entropy for both (the write adapter has no usable teacher for KL);
one KL comparison on the read adapter. AdamW, no weight decay, peak learning rate 1e-4, 10% warm-up
then cosine to a tenth, batch 8, gradient clipping 1.0, 5 epochs (about 350 updates). Ten
checkpoints; keep the one with the lowest loss on a 128-question check set drawn from practice
outside the agent's 512, then confirm it by generating on that set (accuracy, repetition rate).
Solutions are generated once and shared by all seeds; a random correct solution is kept, not the
shortest; truncated solutions are excluded; the length cap is set from the data (Telugu is long).

**Pilot, then freeze.** Two cells (7B Bengali, 3B Telugu), read and write, learning rates 5e-5 /
1e-4 / 2e-4, practice data only. It fixes the learning rate for every cell and checks that the
lowest-loss checkpoint is also the most accurate; if not, select on accuracy everywhere. Before any
write adapter is trained, count per cell how many of the 512 have an own correct target-language
solution; a very low count goes back to the user.

**Engineering.** Position-dependent adapters cannot be scored fast as things stand. They need to be
built into the vLLM path and validated against exact HF generation. This also gives the exact
boundary the locus rerun needs.

**What is built (2026-12-19).** `src/e12/lora.py` is the adapter itself: a wrapper around each
projection that carries any number of named low-rank updates, each multiplied by a per-token mask,
plus the exact generation path (the prompt pass and the answer steps are gated separately). No
`peft`: the box has none and it has no per-position gate. `scripts/e12_lora_data.py` produces the
targets and the coverage count; `scripts/e12_lora_train.py` trains one adapter. The checks that
were run, on a tiny random Qwen2 and then end to end on the box: an untrained adapter changes
nothing; with the gates off the model is the base model; teacher-forced logits under the training
masks reproduce gated generation token for token in all three arms (read, write, both), which is
the test that training and inference see the same thing; left padding does not change a row; a
frozen read adapter receives no gradient; the panel the data step draws is the agent's panel
(`the harness draw reproduces it: True` on 3b-te).

Two traps found by running it. Gradient checkpointing re-runs each block during the backward pass,
so the masks must still be set then; clearing them after the forward pass makes the recomputed
block a different graph and torch raises. And the output layer must be applied only where it is
needed (the solution tokens in training, the last position in generation): projecting a whole
5,000-token Telugu prompt to a 150k vocabulary is what ran a shared card out of memory.

**Measured cost (3B, Telugu, on a card shared with another training job).** A training example is
about 4,800 tokens, nearly all of it the eight worked examples, and takes about 1.6 s forward and
backward with gradient checkpointing at a peak of 8 GB. The fixed recipe is 640 examples for five
epochs, so roughly an hour and a half per 3B Telugu adapter including the ten check-loss passes;
7B is perhaps two to three times that, Bengali and Swahili less because their prompts are shorter.
The earlier "10 to 15 minutes per adapter" guess was wrong by that factor, because it ignored the
length of the prompt. Batching several examples per forward pass (`--micro`) is the first thing to
try when a card is free: 8 GB leaves room.

**The fast path (built and gated 2026-12-19).** `src/e12/vllm_lora.py` applies the same gated
updates inside vLLM, so adapters can be scored at vLLM speed; `scripts/e12_lora_score.py` is the
scorer (items, seeds, sampling and scoring are `e11_score`'s, so its shards pair row by row with
the frozen-model and agent-run shards). A vLLM forward is one flat list of tokens from many
requests, and whether a token is prompt or answer needs its own request's prompt length. The
model runner writes that down each step (`prepare_inputs` returns the batch's request spans and
slots, `req_states.prompt_len` the prompt lengths), so the masks are computed per token from the
engine's own record: read is `position < P`, write is `position >= P - 5`. Hooks on the four
projection modules add the updates; vLLM fuses q/k/v and gate/up into single modules, so an
adapter on one of them is an update to a slice of the fused output. Prefix caching stays on (a
cached block's masks depend only on position and prompt, and only a prompt with the same leading
tokens reuses it); switching adapters resets the cache. It needs eager mode, not CUDA graphs.

One thing to know before touching it: this box's vLLM 0.33 runs the *newer* runner class
(`vllm.v1.worker.gpu.model_runner`). The older `gpu_model_runner.py` sits beside it in the same
package with different fields, and reading that file instead cost one wrong first cut. The
module refuses to load on a runner it does not recognise rather than guess.

The gate is `scripts/e12_validate_vllm_lora.py`, and it passes on 3B with random adapters of the
real shape (rank 16, all layers, all seven projections), on Telugu alone and on four languages
interleaved. It compares token by token, feeding HF the tokens vLLM produced, because end-to-end
agreement measures nothing under chaotic decoding (CLAUDE.md, Corrections #2). Three checks:

1. *Bookkeeping, with no rounding in it.* Every token of every forward is checked against the
   finished outputs (it must be the token at that position of that request), and every mask value
   the hooks multiplied by is checked against the rule for the request's true prompt length.
   101,208 tokens and as many mask values on the Telugu run: none wrong.
2. *The arms agree with HF.* Distance between the two engines' top-five distributions, mean over
   steps, Telugu: no adapter 0.0049, read 0.0049, write 0.0070, both 0.0041; the same runs against
   HF with the adapter switched off are 0.045 to 0.059.
3. *Single-token probes.* A strong third adapter on exactly one token, at P-6, P-5, P-1 and P.
   HF matches with the probe on the same token (0.007 to 0.017) and not with it one token to
   either side (0.022 to 0.20). This is the numerical proof that both boundaries sit on the same
   token in both engines.

Two things the gate taught. A real adapter that is wrong by one token moves the output *less*
than bf16 rounding accumulated over a 5,000-token prompt, so comparing output distributions
cannot prove a boundary; that is why checks 1 and 3 exist. And a strong random read adapter
amplifies rounding: on the interleaved run the read arm sat at 0.033 from HF against a
no-adapter 0.008, which looked like a fault until HF was compared with itself at float32 and came
out 0.031 apart (both: 0.038 HF-vs-HF, 0.042 vLLM-vs-HF; Telugu rows at the floor, Swahili
worst). The gate now measures that floor and judges against it.

It also passes with a **trained** read adapter (the first checkpoint of the 3B Telugu pilot, half
an epoch in): read arm 0.0089 from HF under the same masks against 0.174 with the adapter off,
top-token match 0.997. **Still owed:** a trained write adapter, and 7B, which needs a free card
(the float32 floor for 7B needs 30 GB and may never be worth running; the fixed bound and the
probes do not need it).

**Coverage of own solutions, 3B (2026-12-19).** Questions of the 512 with at least one correct,
complete solution by the untouched model, from 4 English and 8 native samples each:

| 3B | own English solution | own native solution | native by fallback translation only | no native target |
|---|---|---|---|---|
| Bengali | 480 | 334 | 11 | 167 |
| Telugu | 473 | 154 | 18 | 340 |
| Swahili | 477 | 118 | 31 | 363 |

Read adapters are well covered everywhere (92% or more). Write adapters are not: Telugu has a
native target for 34% of the questions and Swahili for 29%, and the fallback (the model's own
translation of its English solution, kept only if the numbers and the answer survive) adds
almost nothing, passing 23 of 408 and 40 of 451. That is the low-coverage case the plan said to
bring back before training any write adapter, and it is selection as well as size: the questions
with a native solution are the ones the model already handles in the language.

## Combinations

Best prompt with the agent's edit, and best prompt with the read adapter, to test whether the
gains add (they did for the Telugu edit plus forced English: 33% -> 40% -> 49% on 7B).

## Run list (core sanctioned 2026-12-19; extras not)

See the conversation of 2026-12-19 for the estimates given to the user. In order: (A) preparation
without GPUs; (B) engine work for position-dependent adapters; (C) prompt grid and translation
ceiling; (D) LoRA solutions, coverage count, pilot, main grid, extras, scoring; (E) agent runs —
8 Swahili weight runs and 12 prompt-only runs, on the user's seat; (F) locus rerun, combinations;
(G) audits.
