# Campaign status

**The state a fresh session cannot derive from the filesystem.** `scripts/status.sh` already tells
you what is queued, what finished, and with what return code. This file carries the rest: which
campaign is live, what a returned `rc` actually *meant*, what is blocked on what, and which
decisions were taken since the last commit to `decisions.md`.

**Update it before a session ends.** Prajna logins drop without warning; anything held only in a
conversation is lost. Keep entries dated, keep the newest at the top of each section, and move
anything that hardens into a design decision over to
[`decisions.md`](decisions.md) (or, if still undecided, [`open.md`](../../open.md)).

## E12 is where E11 converges (2026-12-19)

The sixteen Opus weight-editing runs are done and the work is being pulled into one write-up on
reading versus reasoning: agent weight edits, prompts and read/write LoRA on Qwen2.5 3B and 7B in
Bengali, Telugu and Swahili. Design, sanctioned run list and build state:
[`E12_reading_vs_reasoning.md`](E12_reading_vs_reasoning.md). E11's results and the locus test are
in the top section of [`E11_status.md`](E11_status.md). It runs on the 4xL40S box, which is
currently shared with another user's training jobs, so 7B work and agent runs wait for cards.

## E11 is the live campaign; its state lives in `E11_status.md` (2026-11-16)

Since 2026-11-11 the live work is E11, weight-space programming: a Claude agent edits Qwen2.5's
weights to raise low-resource MGSM accuracy, run on the Neysa GPU server rather than Prajna. Its
state, decisions and unfinished work are kept in [`E11_status.md`](E11_status.md) rather than
here, because the work moves between machines (Mac, a work VM, Neysa) and needs one place to hand
over from. In brief: the harness is built and validated; Phase 0 dropped the loop hypothesis (loops
are 15% and 3% of Telugu failures on 3B and 7B); two Bengali pilots both found that the only gain
came from making the model answer in English; no counted run yet. Several Neysa-only files must be
brought into git before anything else (`E11_status.md`, item 1). The sections below are the
September GLM/workshop campaign and are historical.

## Four languages in: substitution severity tracks resource level (2026-09-13)

`g1` (de, es) **COMPLETED in 56m34s** and `g5` (te) in **1h14m30s**, joining `g4` (bn). Four
of eleven languages are now complete at seed 0, and the cross-language shape is already clear:

| lang | clean joint | clean trunc | `en_cot` fidelity | `en_cot` joint | `en_cot_target` joint |
|---|---|---|---|---|---|
| es | 0.900 | 0.004 | 0.244 | 0.236 | 0.892 |
| de | 0.808 | 0.000 | 0.340 | 0.304 | 0.812 |
| bn | 0.488 | 0.232 | 0.028 | 0.024 | 0.728 |
| te | 0.360 | 0.136 | 0.088 | 0.052 | 0.528 |

**The severity of language substitution tracks resource level.** Under a bare English cue,
high-resource German and Spanish still answer in-language 34.0% and 24.4% of the time, while
Bengali and Telugu fall to 2.8% and 8.8%. The pivot cue does not merely shift some probability
mass; for low-resource targets it very nearly eliminates the target language from the output.

**The explicit target-language instruction restores fidelity everywhere** — 0.996 (de), 0.992
(es), 0.980 (bn), 0.972 (te) — and costs essentially nothing in accuracy. Whether it *beats*
the clean baseline, though, is entirely a truncation story: for de and es it is a wash
(0.812 against 0.808, and 0.892 against 0.900), while for bn and te it is a large gain
(0.728 against 0.488, 0.528 against 0.360). Those are precisely the two languages whose clean
arm loses 23.2% and 13.6% of items to the 16,384-token cap. Truncation here is a low-resource
phenomenon: de and es truncate at 0.000 and 0.004.

So the earlier caution generalises rather than being a Bengali quirk. Any statement of the form
"pivot prompting improves accuracy" must be paired with the truncation rate of the arms being
compared, because the clean low-resource baselines are being suppressed by non-termination, not
only by reasoning failure.

The `_nativecue` arms continue to sit between the bare cue and the target arm, which is what
they were designed to do — separating the instruction language from the exemplar language:
zh_cot_nativecue joint is 0.684 (de), 0.696 (es), 0.488 (te), 0.328 (bn).

Seed 1 was pipelined rather than deferred: **309704** (`rep-g1`, de/es) and **309705**
(`rep-g4`, bn) started on dgx the moment g1 and g5 freed their slots, so the replicate overlaps
the remaining seed-0 splits instead of queueing behind them. Still outstanding at seed 0 are
`g2` (fr, ja), `g3` (ru, th) and `g6` (sw, en, zh).

## First complete language (bn): substitution reproduces, and a truncation trap (2026-09-13)

`g4` **COMPLETED in 1h07m17s** — Bengali, all 2,250 generations across all nine conditions,
`promptctl_items_GLM-Z1-9B-0414_glm-v2-g4-seed0.csv` at 14,975,594 bytes, engine `vllm`,
seed 0 throughout. The first whole language of the campaign:

| condition | acc | truncated | fidelity | joint | acc (terminated only) | mean tok |
|---|---|---|---|---|---|---|
| `clean` | 0.488 | **0.232** | 0.768 | 0.488 | 0.635 | 4907 |
| `en_cot` | 0.728 | 0.008 | **0.028** | **0.024** | 0.734 | 1518 |
| `en_cot_nativecue` | 0.748 | 0.008 | 0.128 | 0.104 | 0.754 | 1540 |
| `en_cot_target` | 0.740 | 0.008 | **0.980** | **0.728** | 0.746 | 1637 |
| `en_question` | 0.968 | 0.000 | 0.000 | 0.000 | 0.968 | 646 |
| `zh_cot` | 0.636 | 0.048 | 0.056 | 0.040 | 0.668 | 2106 |
| `zh_cot_nativecue` | 0.600 | 0.096 | 0.532 | 0.328 | 0.664 | 2880 |
| `zh_cot_target` | 0.616 | 0.068 | 0.812 | 0.536 | 0.657 | 2625 |
| `zh_question` | 0.876 | 0.008 | 0.000 | 0.000 | 0.883 | 897 |

**The substitution result reproduces on GLM-Z1.** Strict joint accuracy falls from 0.488 clean
to **0.024** under an English chain-of-thought cue, and essentially all of that is the language
channel: accuracy actually *rises* to 0.728 while fidelity collapses to 0.028. Adding one
explicit target-language instruction (`en_cot_target`) restores fidelity to 0.980 and lifts
joint to **0.728**, at no cost in accuracy (0.740 against 0.728). The `_nativecue` arms sit
between, as designed, separating the cue from the exemplars: 0.128 for en, 0.532 for zh. The
`_question` arms are 0.000 fidelity by construction and are not evidence of anything about
substitution.

**A trap worth recording, because the naive reading is wrong.** Accuracy *improves* under the
English cue, 0.488 to 0.728, which looks like pivot prompting making the model reason better.
Most of it is not reasoning, it is **termination**. Clean Bengali runs to a mean of 4,907
tokens and hits the 16,384 cap on **23.2%** of items; the English cue collapses generation to
1,518 tokens and truncation to 0.8%. Restricting to rows that actually terminated, clean is
0.635 rather than 0.488, and the en_cot gap narrows from +24.0 points to +9.9. A real residual
gain survives — `en_cot_target` is 0.746 against clean's 0.635 on terminated rows — but any
claim built on the unadjusted 0.488 baseline would be measuring the token cap. Every
cross-arm accuracy comparison in this campaign must carry its truncation rate beside it.

Note `clean` joint equals `clean` accuracy exactly (0.488): every correct Bengali answer under
the clean prompt was already in Bengali, so the fidelity loss there falls entirely on items
that were wrong anyway — mostly the truncated ones.

This is one language of eleven and one seed of two. It is recorded as a measured per-language
result, not as a manuscript claim; the macro comparison is defined over the nine non-en/zh
languages and is not computable until the remaining splits land.

## Sweep result: a genuine mid-stack trough at L20, with a pivot gap (2026-09-13)

**`sweep` 309610 COMPLETED in 33m44s** and wrote `results/shared/trough_GLM-Z1-9B-0414.json`:
**trough layer 20, rho_min 0.414776, relative depth 51%**, alg1 subspace at rank 10 on
`rho_perprompt`, from `E3_rank_sweep_math_GLM-Z1-9B-0414_n7500.csv`.

Importantly the file also records `global_argmin_layer = 20`. The global minimum and the
guarded interior minimum **coincide**, so GLM-Z1's trough is a real mid-stack feature and not
the early-layer artifact that CLAUDE.md Correction #9 documents for Qwen3-8B, where the
Version-A global argmin fell at layer 1 (3% depth) and silently corrupted a sweep read-out, a
rank table and two figure panels at once. The `[0.15, 0.95]` interior guard in `src/trough.py`
never had to override anything here, and nothing was masked.

The sweep's own pivot test at the trough is positive:

| layer | pivot-pairs rho | other-pairs rho | gap | n_piv |
|---|---|---|---|---|
| 20 (trough) | 0.5170 | 0.3608 | **+0.1562** | 19 |
| 39 (last) | 0.8296 | 0.8323 | -0.0027 | 19 |

Language pairs involving a pivot (en, zh) are markedly more similar at the trough, and the gap
is gone by the final layer. The script's stated criterion is that a gap large at the trough and
small at the last layer supports the pivot reading, while a flat gap does not; this is the
former. Per-language detail is in the side file. This is a within-MATH geometric result and is
not by itself a causal claim about the prompt-control behaviour.

`sweepmgsm` 309611 continues on cn27-a40, fitting on MATH and evaluating the MGSM translation
vectors.

## Publication: committed, pushed, banked; Overleaf remains blocked (2026-09-14)

Committed **16e0574** and pushed fast-forward `44c614a..16e0574` to origin/shaanil, no force.
81 files: the campaign tooling, `LanguageSplitTests` / `MergeShardsTests` / `ProbeMergeTests`,
provenance, the small numerical summaries (E3 sweeps, E10 probe, E8 agg/joint/paired, the
trough JSON, boundary CSVs) and this ledger. The raw side stays out of Git by existing
`.gitignore` rules and was verified staged-clean before committing: `promptctl_items_*.csv`
(176 MB across both seeds), `promptctl_shards/` (35 MB) and every `*.pt` are excluded, and a
size audit of the staged set found nothing above 7.3 MB.

**A latent `hf_sync_results.py` bug, hit live, fixed in 46a46ac.** `--acts` resolved the
activation-cache path from `LRD_MODEL` while everything else keyed on `--tag`. Because
`prajna_env.sh` exports a *default* model, a login shell that sourced it pointed `--acts` at
that default no matter which tag was being synced. Running `--tag GLM-Z1-9B-0414 --acts` began
uploading **`acts_Qwen2.5-3B-Instruct_n7500_stratified-s0.pt` (24.3 GB)** — the wrong model's
cache, silently. Killed, re-run with `LRD_MODEL=zai-org/GLM-Z1-9B-0414`, which then correctly
selected `acts_GLM-Z1-9B-0414_n7500_stratified-s0.pt` (54.1 GB). An explicit `--tag` now wins:
a mismatch aborts with a message naming both tags. This is the same shape as the
positional-model rule in CLAUDE.md — an exported default quietly standing in for what was asked
for — and is worth treating as a general hazard of this script, not a one-off.

Banked to the private dataset `LRD-E7-prajna` and **verified byte-exact against local**:
**356 GLM files**, including all **260 prompt shard files**, both merged per-item CSVs
(108,634,210 and 68,347,927 bytes), the merged probe, the sweeps, agg/joint/paired, the trough
JSON and the environment lock. The MGSM activation cache (1.8022 GB) with its sidecar, the full
boundary tensor capture (0.9228 GB) and `boundary.csv` went up via `--extra-pt`, which exists
because the folder sync ignores `*.pt` and `--acts` only knows the one canonical MATH cache —
without it neither capture would be banked at all. The acts sidecar is banked at the **repo
root** (555,960 bytes, matching local) per `extract._download_acts_from_hf`'s convention, not
under `data/activations/`; a verification that compares like-for-like paths must account for
that or it reports a false mismatch.

**The 54.07 GB MATH activation cache CANNOT be banked: HF caps individual files at 50 GB.**
The upload failed with `422 Unprocessable Entity ... Max individual file size for files:
50.0GB`. It was deliberately **not** split into parts: `extract._download_acts_from_hf` reads a
single file at the repo root, so a chunked upload would be invisible to the canonical loader
and would look banked while being unusable — worse than an honest gap. The provenance survives
regardless: the 555,960-byte `meta.json` carrying the exact stratified problem indices and
labels **is** banked, the model revision is pinned at `b221b06fefb23ca320922cf6e68ab5f2fb82de81`,
and regeneration is the `extract` phase at a measured **49m13s**. The cache itself remains only
on the shared filesystem at
`data/activations/acts_GLM-Z1-9B-0414_n7500_stratified-s0.pt`; treat it as reproducible rather
than archived, and note that anything depending on it (E3 sweeps, E10 probes) must re-extract
first if that file is lost.

Note also that `--acts` runs *before* `--extra-pt` in `hf_sync_results.py`, so the acts failure
aborted the whole invocation and the MGSM and boundary tensors did not upload on that pass;
they needed a separate run with `--acts` omitted. Worth remembering: a failure in the large-cache
step silently costs every later upload in the same command.

**Overleaf sync did NOT run and nothing is published there.** `python3 scripts/overleaf_sync.py
sync` stopped at *"Run init to establish the first shared baseline"* and modified neither side.
`~/.lrd_secrets` on Prajna contains only `HF_TOKEN`; the sync needs a git remote for the
paper-only Overleaf project and there are no credentials for it here, exactly as the
2026-09-12 session found. `init` was deliberately **not** run: it would establish a baseline
against a remote this machine cannot reach. This has to be done from the Mac, where the
Keychain connection exists. No manuscript claim was altered anywhere in this campaign.

## GLM headline: joint accuracy collapses under a pivot cue and one instruction restores it (2026-09-14)

Finalize **310433** (seed 0) and **310434** (seed 1) COMPLETED in about 3m40s each, merging the
six language splits per seed and recomputing agg/paired/joint through `e8_prompt_control.py`'s
own statistics tail via `PC_FROM_ITEMS`, so the split path and the single-job path cannot drift.
Merged per-item CSVs are 108,634,210 bytes (seed 0, 22,750 rows) and 68,347,927 bytes (seed 1,
12,750 rows).

**Macro over the nine non-en/zh languages, seed 0** — the campaign's primary comparison:

| condition | accuracy | strict fidelity | joint |
|---|---|---|---|
| `clean` | 0.7076 | 0.9453 | **0.7044** |
| `en_cot` | 0.7729 | 0.1778 | **0.1471** |
| `en_cot_nativecue` | 0.7640 | 0.4671 | 0.3622 |
| `en_cot_target` | 0.7462 | 0.9702 | **0.7249** |
| `en_question` | 0.9667 | 0.0004 | 0.0004 |
| `zh_cot` | 0.7049 | 0.2178 | 0.1769 |
| `zh_cot_nativecue` | 0.7093 | 0.7000 | 0.5027 |
| `zh_cot_target` | 0.6756 | 0.8502 | 0.5969 |

Joint accuracy falls from 0.7044 to **0.1471** under an English chain-of-thought cue while
**accuracy rises** from 0.7076 to 0.7729. The loss is entirely in the language channel: strict
fidelity goes 0.9453 -> 0.1778. Adding one explicit target-language instruction restores joint
to **0.7249**, marginally *above* the clean baseline, at fidelity 0.9702. This is substitution,
not a reasoning-versus-language trade-off, and it is recoverable by prompt alone.

The off-target destinations make the mechanism explicit rather than inferred. Under `en_cot`,
81.6% of responses leave the target language and **99% of those land in English**; under
`zh_cot`, 79.3% leave and 91% land in Chinese. The cue does not scatter the output language, it
redirects it to the pivot. `clean` is 4.5% off-target and `en_cot_target` 3.4%. The `_question`
arms are 100% off-target by construction and carry no evidence about substitution.

**Seed 1 replicates seed 0.** Across the five shared arms the largest shift in joint is
**0.0333**, and that is the clean arm; the pivot arms move by at most 0.0209
(`en_cot` +0.0076, `zh_cot` -0.0022, `en_cot_target` -0.0044, `zh_cot_target` -0.0209). The
effect is not a sampling artifact of one seed.

For context against the recovered historical Qwen3-8B on the same nine-language pool: thinking
clean 0.8204 / en_cot 0.1680 / zh_cot 0.1889, no-thinking clean 0.7489 / en_cot 0.2160 /
zh_cot 0.3702. GLM-Z1 at clean 0.7044 / en_cot 0.1471 / zh_cot 0.1769 behaves like the
*thinking* Qwen3 configuration. These are separate runs on separate engines and are recorded
side by side as context, **not** combined.

Retained caveat: the low-resource clean baselines remain truncation-suppressed at the 16,384
cap (bn 23.2%, te 13.6%), so the `clean -> en_cot` accuracy *rise* is partly a termination
effect. It does not touch the fidelity and joint conclusions, which are what the campaign turns
on, but it must accompany any accuracy comparison.

## All GLM phases COMPLETED; probe merged and read out (2026-09-14)

Everything finished overnight while the session was down. No GLM job remains in the queue.

| Phase | Job | State | Elapsed |
|---|---|---|---|
| prompt seed 0 | 309639/309640/309641/309642/309643/309821 | all COMPLETED | 0:56-3:03 each |
| prompt seed 1 | 309704/309766/309796/309705/309765/309817 | all COMPLETED | 0:44-0:59 each |
| probe layer 0-13 | 309747 | COMPLETED | 3:45:58 |
| probe layer 14-26 | 309748 | COMPLETED | 2:27:33 |
| probe layer 27-39 | 309749 | COMPLETED | 1:28:56 |
| probe rank/dose | 309682 | COMPLETED | 3:23:36 |
| checks | 309823 | COMPLETED | 42 passed |

**Seed 0 is 91/91 cells and seed 1 is 51/51**, twelve per-item CSVs totalling about 176 MB.
Probe wall-clock was **3h46m** against the ~12.7 h an undivided run was measured to need, so the
by-layer split delivered what it promised.

**The probe merge's overlap guard fired, and the investigation is the point.** Four of the five
cells the layer and rank/dose slices share at the trough agreed *exactly*, including
`acc_floor = 0.092655` bit-identically between two independently scheduled jobs — strong
evidence the two shards really were the same configuration. The fifth,
`(L20, diffpca, r=10, lam=1.0, frozen)`, differed by **0.000363**, which is
**0.998 x (1/2750)** — exactly one sample out of 250 items x 11 languages flipping in a 5-fold
CV. That is lbfgs/BLAS nondeterminism across nodes, not a configuration mismatch, so the
tolerance was set to one sample (`--rtol 0.00037`) **with the observed spread printed**
(`overlap agrees (max spread 3.63e-04)`) rather than silently widened. The merge keeps the
layer-slice value for shared cells, since the layer slice is their canonical source. Merged:
**286 unique cells over 40 layers**, floors measured at exactly `[0, 20, 39]` -> mean 0.091443
applied to 185 inherited rows. Row arithmetic checks: 200 layer-slice + 91 rank/dose - 5
overlap = 286.

**Probe read-out: the language signal is displaced, not erased, and the control holds.**
Retrained probes sit at ~1.000 at every layer, while frozen probes collapse toward the
permutation floor (0.0909 = 1/11) and recover with depth:

| layer | alg1 frozen | diffpca frozen | retrained | floor |
|---|---|---|---|---|
| 0 | 0.0909 | 0.1818 | 0.999 | 0.0909 |
| 10 | 0.1796 | 0.0909 | 1.000 | ~0.0914 |
| 15 | 0.3404 | 0.3618 | 1.000 | ~0.0914 |
| 20 (trough) | 0.3367 | 0.4942 | 1.000 | 0.0927 |
| 30 | 0.1945 | 0.1953 | 1.000 | ~0.0914 |
| 35 | 0.9960 | 0.9985 | 1.000 | ~0.0914 |
| 39 | 0.9087 | 0.9084 | 1.000 | ~0.0914 |

Frozen-at-floor with full retrained recovery is exactly the displacement signature the
experiment was built to detect. Note it is **strongest in the early layers**, not at the
geometric trough: alg1 frozen is at the floor at L0 and 0.337 at L20, and the effect is
essentially gone by L35 (frozen 0.996). The trough is where the *rho* geometry is extremal,
which is not the same place the ablation bites hardest — worth stating plainly rather than
eliding, since the campaign's framing has tended to treat the trough as the locus.

**The random-subspace control is clean.** At the trough, ablating a random subspace leaves the
frozen probe at **1.0000 at every rank from 1 to 100**, while alg1 and diffpca at rank >= 3
drop it to 0.28-0.49. The effect is specific to the identified subspace, not a generic
consequence of deleting directions. The rank ladder also shows rank 1 is nearly inert
(alg1 0.9993, diffpca 0.9553) with the drop arriving by rank 3.

Finalize jobs **310433** (seed 0, expecting 22,750 rows) and **310434** (seed 1, expecting
12,750) submitted to recompute agg/paired/joint through `e8_prompt_control.py`'s own statistics
tail via `PC_FROM_ITEMS`.

## Merge tooling: two bugs the tests caught before the data arrived (2026-09-13)

`tests/test_glm_campaign.py` gained `ProbeMergeTests` and `LanguageSplitTests`, and the probe
merge tooling failed both times reasoning alone had pronounced it correct. Both bugs would have
surfaced only at the very end of the campaign, on real data, after every GPU hour was spent.

**1. The de-duplication key omitted `probe_kind`.** `e10_probe_erasure.py` emits a `frozen` and
a `retrained` row for every `(layer, subspace, rank, lam)` cell, and the contrast between them
is the entire E10 read-out — "frozen at the floor while retrained recovers = the signal was
displaced, not erased". Keying on the cell alone would have silently dropped every `retrained`
row at the trough overlap, halving the table into something that still looked like a valid
result. Key is now `(layer, subspace, rank, lam, probe_kind)`.

**2. The overlap-agreement check crashed on a boolean column.** `floor_measured` is boolean and
numpy refuses `-` on bools (`TypeError: numpy boolean subtract`). Because the layer and
rank/dose shards genuinely overlap at the trough and carry that column, the production merge
would have died outright at its final step. The columns are now cast to float before
differencing, which also keeps `floor_measured` itself under comparison — two shards disagreeing
about whether a layer's floor was measured is precisely the misconfiguration the check exists
to catch.

Checks job **309795 FAILED with 41 passed, 1 failed**, which is the tests working as intended
rather than a campaign fault; after the fix, **309823 COMPLETED with 42 passed in 55.66s**.

Also recorded, because it cost twenty minutes of queue time: **an oversized `--time` request is
itself a scheduling barrier on a busy partition.** Probe shards 309748/309749 sat at
`Reason=Priority` with l40 QOS slots free and 28-48 idle CPUs per node; they started
*immediately* when their walltime was cut from 24 h to 8 h, because the backfill scheduler
could not fit a 24-hour reservation. Every subsequent submission in this campaign uses a
walltime sized to the measured phase rather than a blanket 24 h.

Split `g6` (sw, en, zh) was relocated mid-run from a40 to dgx: it was averaging about 12 minutes
per cell on the A40 against roughly 3 on an A100, with 10 of 19 cells still to go. Cancelling
and resubmitting under the same label resumed cleanly — the job skipped all 9 completed cells
and picked up at `zh_cot/sw/0` drawing `seed=1000253173`, byte-identical to that cell's seed in
the original eleven-language smoke. Both the shard-level resume and the deterministic per-cell
seeding survive a job moving between partitions.

## Probe re-split by LAYER after reading the floor logic properly (2026-09-13)

Measured rates made the slice-only split insufficient. `probe-layer` timed **layer 0 at
2274.2 s (37.9 min)** and **layer 1 at 1051.5 s (17.5 min)** — layer 0 being one of the three
permutation-floor layers. Extrapolated: 3 x 37.9 + 37 x 17.5 = **about 12.7 hours**, finishing
near 08:15. That fits a fifteen-hour target only by about two hours, with no slack.

**Splitting by layer turns out to be safe, and the earlier note here saying otherwise was
wrong.** Reading `e10_probe_erasure.py` to its end rather than stopping at the floor-selection
logic: `acc` is computed per layer and never depends on which other layers are in the job. The
floor enters only through `acc_floor` / `acc_over_floor`, and the script sets those in a single
global rewrite as its last act (lines 308-313): every row with `floor_measured=False` is
reassigned the **mean of all measured floors**, then `acc_over_floor = acc - acc_floor`. That
is a deterministic post-processing step, so it can be reproduced exactly at merge time across
shards.

The condition is therefore not "one job must touch every layer" but "**layers {0, 20, 39} must
each be measured exactly once across the shards, and the final rewrite must be redone against
their union**". `E10_FLOOR_LAYERS` is pinned per shard to arrange that, and
`glm_merge_probe.py` now performs the reconciliation, with `--expect-floor-layers` failing
loudly if the shards do not cover exactly the intended set rather than silently averaging
whatever it finds.

Re-split into three layer shards plus the existing rank/dose job:

| Job | Layers | Measures floor at | Partition |
|---|---|---|---|
| **309747** | 0-13 | 0 (already in `_INFLIGHT`) | a40 |
| **309748** | 14-26 | 20 (trough) | l40 |
| **309749** | 27-39 | 39 | l40 |
| **309682** | trough only (rank, dose) | 20 | l40 |

Expected wall-clock drops from about 12.7 hours to roughly **4 hours**. The two layers already
computed were preserved: 309747 reports `resuming from
E10_probe_erasure_GLM-Z1-9B-0414_layer_INFLIGHT.csv: 2 layers done [0, 1], floors measured at
[0]`, and `28 arm cells over 14 layers`, `floor measured at layers [0]` — both the range and
the floor pinning behaving as intended.

**A bug of my own making, caught in two minutes.** The first attempt (309729, and 309730/309731
carrying the same script copy) failed with exit 127 and
`E10_FLOOR_LAYERS=0: command not found`. The sbatch had used
`${FLOOR_ARG:+E10_FLOOR_LAYERS="$FLOOR_ARG"}` as a command prefix, but **bash parses assignment
prefixes before parameter expansion**, so the expansion is treated as a command word rather
than an assignment. Replaced with an explicit `if ... export ... fi` and the trap documented at
the site so it is not reintroduced. Note SLURM copies the batch script at submission, so the
two already-queued jobs carried the broken copy and had to be cancelled and resubmitted rather
than fixed in place. No computed results were affected — the failure was before any fitting,
and the `_INFLIGHT` checkpoint was untouched.

Seed 1 continues to be pipelined into GPU slots as they free rather than deferred behind
seed 0: **309704** (de/es) and **309705** (bn) have COMPLETED, with **309765** (te) and
**309766** (fr/ja) now running. Seed 1 has no dependency on seed 0, so the two seeds overlap
freely; they write separate labels and separate shard directories.

## Probe split by slice, on the user's instruction (2026-09-13)

The user asked for the probe to be split when it started, to protect a roughly fifteen-hour
completion target. Historical E10 probe runs on this account took **17:24:01, 12:03:56,
11:28:12 and 07:43:10, with one 14-hour TIMEOUT**, on models of 28-36 layers; GLM-Z1 has 40,
so an undivided run was the campaign's only plausible way of overrunning the target.

Single job 309612 was cancelled before it ever started and replaced by two concurrent jobs
gated `afterok:309610`:

| Job | Slices | Partition | Suffix |
|---|---|---|---|
| **309681** | `layer` | a40 (cn27-a40) | `layer` |
| **309682** | `rank,dose` | l40 (cn45-l40) | `rankdose` |

Both are **CPU-only** — `squeue` shows `TRES_P=N/A` for each, confirming neither consumes a
GPU. Putting `rankdose` on l40 therefore takes an l40 *QOS slot* without taking an l40 *card*,
leaving both free l40 GPUs available to the waiting `g3`/`g6` prompt splits.

The split is by **slice**, which is the only safe axis, and the reasoning is worth recording
because the tempting alternative is wrong. The `layer` slice touches every layer, so it
measures the floor at `{first, trough, last}` exactly as an undivided run would and the mean
that the remaining layers inherit is unchanged. The `rank` and `dose` ladders live wholly at
the trough, where the floor is measured directly and nothing is inherited. Splitting by
**layer** instead would change which layers the floor is measured at, and hence the inherited
mean for every other layer — a silent change to the result rather than a speedup. This is
documented in `e10_probe_erasure.py` at the `E10_OUT_SUFFIX` site and in
`scripts/glm_merge_probe.py`.

The two slices legitimately overlap at the trough, where `layer` contributes
`(trough, alg1|diffpca, rank 10, lam 1.0)` and `rank` contributes the same cells.
`glm_merge_probe.py` de-duplicates on `(layer, subspace, rank, lam)` and **verifies the
overlapping cells agree within tolerance before dropping them**, so a configuration mismatch
between the shards fails loudly instead of being silently resolved.

`glm_campaign.sbatch` gained eighth and ninth positionals (`slices`, `out_suffix`), both
defaulting to the previous behaviour so no earlier phase changes. No folds, perms or slices
were reduced: the experiment is the one that was authorised, executed in parallel rather than
trimmed to fit a clock.

## Matched HF/vLLM smoke pair: the engine change does not move the phenomenon (2026-09-13)

The vLLM smoke **309615 COMPLETED** (51 of 51 cells), so the campaign now holds a matched
102-response pair on the same prompts, seeds and 16,384-token cap, differing only in engine.
`glm_smoke_report.py --engine vllm` summarises it. Aggregate behaviour is near-identical:

| metric | HF `glm-v1` | vLLM `glm-v1v` |
|---|---|---|
| rows / cells | 102 / 51 | 102 / 51 |
| closed `</think>` | 101 | 101 |
| truncations | 2 | 1 |
| mean generated tokens | 1022 | 969 |
| empty predictions | 1 | 1 |
| unidentified output language | 1 | 1 |
| overall accuracy | 0.922 | 0.902 |

The quantity that decides the campaign — response fidelity by condition — reproduces across
engines within the noise of 20 items per arm:

| condition | HF fidelity | vLLM fidelity |
|---|---|---|
| `clean` | 1.00 | 0.909 |
| `en_cot` | 0.15 | 0.15 |
| `en_cot_target` | 1.00 | 1.00 |
| `zh_cot` | 0.10 | 0.15 |
| `zh_cot_target` | 0.75 | 0.80 |

So the substitution effect itself — fidelity collapsing to roughly 0.15 under a pivot-language
cue while accuracy holds, and being fully restored by an explicit target-language instruction —
is **engine-invariant**. That is the evidence needed to freeze vLLM for every prompt arm and
both seeds, and it is a distributional comparison, which is the level CLAUDE.md Correction #2
says the engine question lives at.

Per-item `pred` agreement was 0.892 and is recorded **as a diagnostic only, never as a gate**,
exactly as Correction #2 requires. It is high here only because the smoke's two-items-per-cell
sample is dominated by easy items both engines answer correctly; it must not be read as an
engine-equivalence metric, and the 0.324 measured on a clean Qwen2.5-7B/sw arm remains the
cautionary case.

## First full cells: throughput confirmed, and a large truncation finding (2026-09-13)

The first two chunk-250 cells landed and they settle both the budget question and a
substantive result.

**Throughput is what the relaunch predicted.** `g4` produced **1,226,764 generated tokens in
roughly thirteen minutes of decode, about 1,570 tok/s** on one A100, against the ~28 tok/s
per-sequence the chunk-25 configuration was achieving while the device sat mostly idle. GPU
telemetry holds at 69,719 MiB and 96% for the whole cell. The engine is now the bottleneck it
should be rather than the scheduler.

**Token volume and truncation are far higher than the smoke implied, and this is a finding,
not just a cost.** Measured on the full 250-item clean cells:

| cell | n | accuracy | truncated | mean tokens | median tokens |
|---|---|---|---|---|---|
| `clean/bn` | 250 | 0.488 | **58 (23.2%)** | 4907 | 1429 |
| `clean/te` | 250 | 0.360 | **34 (13.6%)** | 3830 | 1537 |

The 102-response smoke reported mean 1022 tokens and 2 truncations in 102 rows (2%). At full
scale Bengali averages nearly five thousand generated tokens and truncates almost a quarter of
the time. Two items per cell simply never sampled the tail, which is a caution worth keeping:
**the smoke was adequate to validate plumbing and wholly inadequate to predict load.**

The consequence for interpretation is direct. **60 of 250 `clean/bn` rows carry an empty
prediction** because the generation reached the 16,384-token cap without ever emitting a final
answer. So the clean Bengali baseline of 0.488 is roughly 0.635 among rows that actually
terminated, and the difference is cap-induced, not reasoning failure. Truncation must be
reported per arm and per language alongside accuracy, exactly as the plan requires; a clean
baseline this truncation-heavy cannot be compared naively against arms with different
truncation rates. The 16,384 cap was **not** changed in either direction — it is the protocol
value, and moving it mid-campaign is precisely the bias CLAUDE.md Correction #7 describes.

Note also that GLM-Z1 reasons **natively** in these low-resource languages — bn 242/250 and
te 230/250 traces detected in-language — where the smoke's de/es/fr rows had reasoned in
English. Whether that holds across arms is for the full analysis.

Scheduling reality: the cluster is saturated. All 48 l40 GPUs and all a40 GPUs are allocated,
so `g2`, `g3` and `g6` sit at `Reason=Priority` behind other users rather than behind our QOS
(we hold one free a40 and three free l40 slots by quota). Further partition shuffling cannot
help while no GPU is idle; they will start as capacity frees. `sweep` is running at about 65 s
per layer (roughly 43 minutes for 40 layers) and `sweepmgsm` at about 41 s per layer.

## Extract landed, analysis chain started, cn22-a40 is a suspect node (2026-09-13)

**`extract` 309606 COMPLETED in 49m13s**, well inside its 12-hour ceiling, writing
`acts_GLM-Z1-9B-0414_n7500_stratified-s0.pt` at **54,067,205,473 bytes** plus its 555,960-byte
`.meta.json` sidecar. That is above the 14-43 GB band CLAUDE.md quotes for earlier models,
which is expected: GLM-Z1 carries 40 layers at width 4096. Its `afterok` gates fired as
designed — **`sweep` 309610** started on cn27-a40, and **`sweepmgsm` 309611** followed there
the moment a QOS slot opened. `probe` 309612 remains correctly gated on sweep.

**The chunk-250 relaunch is confirmed working on measured telemetry.** The two A100 splits
(`g4` bn, `g5` te) sit at **69,719 MiB and 96-100% GPU utilisation**, against 39 GB and long
idle stretches under chunk 25. That is continuous batching actually saturating the device, and
it is the direct evidence behind the roughly 8x estimate rather than a projection.

**cn22-a40 should be treated as suspect, alongside the known-bad cn11-dgx.** Split `g6` ran
there for **nineteen minutes with its GPU flat at 15-18 MiB and 0% utilisation**, having
printed its prompt-construction banner and `clean/sw/0: 250 items`, with an empty stderr and
no traceback — so it was wedged inside vLLM engine startup (the `import vllm`, spawn-worker
and safetensors path), never reaching weight load. The two dgx splits cleared that same stage
in about five minutes. This is the same signature CLAUDE.md records for cn11-dgx, where
`import vllm` hung for a full hour on job 301772. `g6` was cancelled with **zero shards lost**
and resubmitted as **309665** on l40. If a third such hang appears, add `--exclude=cn22-a40`
to a40 submissions as a standing rule; one observation is not yet enough to call the node bad,
only to distrust it.

Killing `g6` also unblocked `sweepmgsm`, which had been pending at `QOSMaxJobsPerUser` behind
the a40 cap of three.

Split `g1` (de, es) was moved from l40 to dgx with `scontrol update JobId=309639 Partition=dgx
QOS=dgx` once `extract` freed a dgx slot, and **started immediately**; l40 was congested at
`Reason=Priority` behind other users rather than behind our own QOS. Current placement is
`g1`/`g4`/`g5` on dgx, `g2`/`g3`/`g6` queued on l40, and the analysis chain on a40.

The vLLM smoke 309615 was **not** killed to reclaim its a40 slot: at the moment the question
arose it had already completed 41 of 51 cells, so abandoning roughly fifty minutes of work to
save ten was not worth it. It stays as the matched 102-response HF-vs-vLLM record.

## PC_CHUNK_SIZE is the vLLM throughput throttle; fan-out relaunched at 250 (2026-09-13)

The first fan-out (309619-309624, label base `glm-v1v`, chunk 25) was cancelled about ten
minutes in, before any split had written a single shard, and relaunched as **309639-309644**
under label base **`glm-v2`** with `PC_CHUNK_SIZE=250`. Nothing was lost but startup time.

The reason is that `PC_CHUNK_SIZE` is not only the checkpoint granularity on the vLLM path —
it is the *only* concurrency throttle. `run_eval_vllm` takes no `batch_size` (confirmed in
`src/evaluate.py`: the vLLM branch passes neither, while the HF branch passes `batch_size`),
so a chunk is exactly the request set the engine gets to batch continuously, and the chunk
cannot finish until its **longest** sequence does. That is the same straggler pathology that
ruled HF out, one level up.

The vLLM smoke measured it directly: `clean/bn` took roughly ten minutes for **two items**
because one ran to the full 16,384-token cap — 16384 tokens in about 590 s is ~28 tok/s per
sequence on the A40. With 25-item chunks and a per-chunk truncation probability near 39%
(2% per row, 25 rows), the GPU spends most of each chunk decoding one or two survivors at
~28 tok/s instead of the ~1500 tok/s aggregate continuous batching can sustain. Estimated
cost for the bn split was about **5.2 hours at chunk 25 against roughly 40 minutes at chunk
250** — call it 8x, and the same factor across every split.

Chunk 250 means one shard per `(condition, language)` cell. Resume granularity coarsens from
25 items to 250, which is acceptable against 24-hour walltimes and jobs expected to run one
to two hours; a walltime kill now loses at most one cell. `PC_CHUNK_SIZE` is fingerprinted
into the resume manifest, so this had to be decided before the first shard existed, which is
exactly why the relaunch was cheap.

`glm_campaign.sbatch` gained a seventh positional `chunk` argument (default 25, preserving
every earlier phase's behaviour) and `submit_glm_prompt.sh` a fifth. Splits now request 8 CPUs
and 64 GB rather than 16 and 256 GB: vLLM needs little host memory, and the fat request was
packing badly enough that the l40 splits sat at `Reason=Priority` behind other users.

Note the label change also means the seed-identity check no longer ties these runs to the
`glm-v1v` smoke: `shard_seed(seed, cond, lang, start)` depends on `start`, which changes with
the chunk size. Within the `glm-v2` family the split invariant still holds exactly, and it was
confirmed empirically on the cancelled chunk-25 run, where the bn-only split drew
`clean/bn/0 seed=1852421893` — byte-identical to the same cell in the full eleven-language
smoke.

## vLLM engine accepted on inspected output; fan-out released (2026-09-13)

The vLLM smoke **309615** loaded GLM-Z1 under vLLM 0.8.5.post1 (`Glm4ForCausalLM` -> `glm4`),
sized its window from the data (`longest prompt 5357 tok + 16384 new ->
E5_VLLM_MAX_MODEL_LEN=21869`) and generated. Its first 14 saved responses were read directly
rather than waiting on the tail assertions: engine stamped `vllm` on every row, 14/14 nonempty
with no zero-token rows, 13/14 closing `</think>`, 13/14 correct, answer parsing clean, and
`output_lang` matching the target language in every row. The `reasoning_lang` pattern
reproduces the HF smoke — native for bn/ja/ru, English for de/es/fr — so the engine change does
not disturb the phenomenon the campaign is about.

Every assertion the smoke's own gate block makes was therefore already satisfied on observed
data, and the fan-out was released with `scontrol update JobId=... Dependency=` on that
evidence. **This is an early acceptance on direct inspection, not a bypass:** no gate failed,
and 309615 was deliberately left running to completion so the full 102-response HF-vs-vLLM
smoke pair survives as the record. `scripts/glm_smoke_report.py` gained an `--engine` flag so
the same reviewer can summarise either smoke; it previously hard-asserted `{'hf'}`.

One inspected row is degenerate: `clean/bn/mgsm-bn-0` fell into a repetition loop
("...4টি ডিম বিশ্বাস..." repeated) and ran to the full 16,384-token cap, where the HF smoke
answered the same item correctly in 842 tokens. Under T=0.6 sampling the two engines draw
different trajectories, and per-item agreement is explicitly not a validity metric here
(CLAUDE.md Corrections #2), so this is not evidence against the engine — but it is what made
the first cell take about eight minutes, and it is the mechanism behind the long-tail cost
that ruled HF out. Truncation by arm and language must be inspected in the full run, not
assumed to be rare.

Note the smoke is a **worst case** for vLLM: `PC_N=2` gives it two concurrent sequences, so it
gets no continuous-batching benefit at all. The real phases run `PC_CHUNK_SIZE=25`, giving 25
in flight. That chunk size is fingerprinted into the resume manifest and matches the smoke, so
it was left alone rather than retuned mid-campaign; it does cap concurrency below the ~56
sequences an 80 GB A100 could hold at this window, which is a throughput ceiling worth
revisiting in a later campaign, not this one.

Fan-out state on release: **309622** (g4, bn) and **309623** (g5, te) started on cn12-dgx,
**309624** (g6, sw/en/zh) on cn22-a40; **309619/309620/309621** (g1-g3) are queued on l40
behind other users at Priority, not blocked by our QOS. `extract` 309606 continues on cn12-dgx
past 82,500 prompts at 94-96% utilisation and 63 GB, with `sweep`/`sweepmgsm`/`probe`
(309610/309611/309612) chained behind it.

Two tooling additions support the finish: `hf_sync_results.py --extra-pt` uploads named
tensors at their repo-relative paths, since the folder sync ignores `*.pt` and `--acts` only
knows the one canonical MATH cache — without it the MGSM and boundary captures would silently
never be banked. `tests/test_glm_campaign.py` gained a `LanguageSplitTests` case asserting a
language subset builds byte-identical ids/prompts/golds to the undivided run restricted to
that language, plus `MergeShardsTests` covering the merge tool's refusals.

## GLM fan-out across partitions, and the boundary read-out (2026-09-13)

The user directed that the GLM campaign be finished as fast as possible, authorised using
as many GPUs as needed, and explicitly released job 302725 (the long-dead l40
`DependencyNeverSatisfied` E9 remnant), which was cancelled. Nothing else of theirs was
touched; 308648 and 308650 continue.

**Card speed on this cluster, measured from job headers rather than assumed.** The dgx
partition is `A100-SXM4-80GB`, l40 is **L40S** (46,068 MiB) and a40 is `A40` (46,068 MiB).
Decode here is memory-bandwidth bound, so the useful ordering is A100 ~2039 GB/s >
L40S ~864 GB/s > A40 ~696 GB/s: l40 is roughly a quarter faster than a40, and a dgx card
roughly 2.4x either. Fan-out is placed in that order.

**`boundary` 309608 COMPLETED in 7m37s** on cn12-dgx, far inside its two-hour ceiling,
writing 922,753,724 bytes of fp32 tensors plus `boundary.csv` and `provenance.json` under
`results/GLM/GLM-Z1-9B-0414/glm-v1-boundary/`. The read-out is 440 cells (11 languages x
40 layers, n=64): mean cosine **0.6455** and mean relative change **0.8652** between the
final position before `<think>` and the final position after the forced prefix, reproducing
the 22-item smoke values (0.6460 / 0.8635) closely. The shift is **essentially
language-invariant** — per-language cosine spans only 0.634 (te) to 0.661 (th) — so the
forced thinking prefix moves the residual stream a lot, and moves it by about the same
amount whatever the input language. Treated as a descriptive positional sensitivity
diagnostic, as the plan requires; it is not evidence of a shared causal mechanism and not
a language-erasure result.

**Prompt phase fanned across six language splits.** `shard_seed` is
`shard_seed(seed, cond, lang, start)` and does not depend on which other languages share a
job, so a language-split run is **seed-identical** to one undivided run rather than an
approximation of it. Each split needs its own label because `exclusive_run` holds a
non-blocking `flock` on the shard directory and the resume manifest fingerprints that
split's prompt set. `scripts/prajna/glm_campaign.sbatch` gained an optional sixth
positional `langs` argument for this (env still cannot cross `--export=NONE`), and
`scripts/prajna/submit_glm_prompt.sh` submits the split with `DRYRUN`/`DEPEND` support.
A dry run was inspected before submission. Note for future edits to that wrapper: `GROUPS`
is a bash special array of the caller's group IDs and silently defeats an array of that
name; the splits live in `SPLITS`.

All six are gated `--dependency=afterok:309615` on the vLLM engine smoke, so they start the
instant the gate passes and abort as a body if it fails — no idle GPU between gate and
fan-out, and no compute spent on an unvalidated engine. Seed 0, engine vllm, 24-hour
ceilings, label base `glm-v1v`:

| Job | Split | Partition | Languages | Generations |
|---|---|---|---|---|
| **309619** | g1 | l40 | de, es | 4500 |
| **309620** | g2 | l40 | fr, ja | 4500 |
| **309621** | g3 | l40 | ru, th | 4500 |
| **309622** | g4 | dgx | bn | 2250 |
| **309623** | g5 | dgx | te | 2250 |
| **309624** | g6 | a40 | sw, en, zh | 4750 |

bn and te are isolated on the A100s because they were the longest-output languages in the
smoke. The nine non-pivot languages contribute 2250 generations each and en/zh 1250 each,
totalling the expected 22,750 across 9 conditions (`clean`, `{en,zh}_cot`,
`{en,zh}_question`, `{en,zh}_cot_nativecue`, `{en,zh}_cot_target`), confirmed by a
`PC_DRYRUN` on the login node.

Reassembly is `scripts/glm_merge_shards.py`, which refuses to merge across seeds or
engines, refuses overlapping `(cond, lang)` coverage and checks every cell is 250 items;
the merged per-item CSV then goes back through `e8_prompt_control.py` with `PC_FROM_ITEMS`
so agg/paired/joint come from the same statistics tail the single-job path uses.

The vLLM engine smoke itself is **309615**, a40/cn33-a40, label `glm-v1v`, which keeps the
HF smoke's `glm-v1` artifacts distinct. Whichever engine passes is frozen for every prompt
arm and both seeds.

## GLM smoke acceptance and engine decision (2026-09-13)

Reviewed the actual smoke outputs from **308980** rather than only its structural
assertions, and **accepted the gate**. All 102 saved generations are nonempty, 101 close
their `</think>` trace, two truncate at the 16,384 cap, and the answer parser, script
detection and language identification all behave. Sampled Telugu, Bengali and Thai
completions are coherent step-by-step solutions with correctly extracted finals. The
generation opens inside the thinking block because the GLM template emits `<think>`
itself, so `<think>` appears zero times in saved output and `</think>` 101 times; that
is the template, not a truncated trace. The one pathological row is `zh_cot/sw`
`mgsm-sw-1`, which looped in Chinese to the cap with an unparseable final and an
unidentified output language. That is model behaviour under a Chinese cue on Swahili,
not a broken parser, and it is retained rather than dropped.

**The HF prompt budget does not close, and this is the campaign's binding constraint.**
Smoke generation ran 17:37:38 to 18:55:08, 77.5 minutes for 102 generations and 104,237
tokens: 51 batches of two, 77,756 decode steps, **59.8 ms per decode step** and 33% of
batch slots idle. Because `generate` runs a batch until its longest member stops, the 2%
of rows that reach 16,384 tokens dominate the cost, and larger batches do not help
because the straggler probability per batch rises with batch size. Bootstrapping smoke
lengths over the real 22,750-generation prompt phase gives 305 GPU-hours at batch 2,
269 at 4, 252 at 8 and 251 at 16 — against a 24 GPU-hour planning ceiling, with
`prompt-replicate` adding a further 56%. Raising `E5_EVAL_BATCH` cannot rescue this;
the estimate is flat in batch size. Peak GPU memory was only 31.8 GB of 81,920 MiB and
mean utilisation 70%, so the limit is straggler padding, not capacity.

Elected to move the two prompt phases to **vLLM**, which the campaign plan pre-authorises
on condition of validating GLM loading, the first-token engine gate and a separate
labelled smoke. Continuous batching removes the padding waste entirely. The installed
`.venv-glm` vLLM is **0.8.5.post1**, whose registry maps `Glm4ForCausalLM` to `glm4`;
the config is 40 layers, width 4096, 32 attention heads over **2 key/value heads**, so
the KV cache is about 40 KB per token and roughly 84 concurrent 16k sequences fit in
80 GB. This engine is also the *more* comparable choice, not merely the cheaper one:
the historical Qwen3 thinking reference (job 301968) was itself vLLM 0.8.5.post1 at a
16,384 cap. The HF smoke stays on label `glm-v1`; the vLLM arm takes the distinct label
`glm-v1v`, and whichever engine passes is frozen across every prompt arm and both seeds.
`E5_EVAL_BATCH` is fingerprinted into the resume manifest, so this choice is made before
any full prompt shard exists and is not revisited mid-run.

Submitted three engine-independent GPU phases, all **RUNNING on cn12-dgx**, dgx/dgx,
one A100, 16 CPUs, 256 GB, excluding cn11-dgx, absolute `.venv-glm/bin/python`, seed 0,
label `glm-v1`:

| Job | Phase | Walltime ceiling | Purpose |
|---|---|---|---|
| **309606** | `extract` | 12:00:00 | n=7500 MATH activation cache, batch 16; gates `sweep` |
| **309607** | `mgsmacts` | 02:00:00 | 250 MGSM x 11 languages, zero-shot cache |
| **309608** | `boundary` | 02:00:00 | 64 problems per language, paired prefix diagnostic |

These are forward-pass phases and are unaffected by the engine decision, so they proceed
while the vLLM arm is validated. The smoke's 22 paired boundary forwards took about two
minutes excluding load, so the 704-forward `boundary` phase should sit near an hour
inside its two-hour ceiling and write roughly 0.9 GB of fp32 tensors.

The prefetch check passed on the login node against pinned revision
`b221b06fefb23ca320922cf6e68ab5f2fb82de81`. Queue headroom at submission was one
unrelated running dgx job (308650); l40 jobs 308648 and the long-dead
`DependencyNeverSatisfied` 302725 were left untouched.

## Prajna GLM execution and Qwen3 recovery (2026-09-12)

Fast-forwarded `shaanil` from `b48f16e` to `fb1bd43`, preserving all untracked
local artifacts; no tracked edits were present. The user explicitly authorized the
campaign, recovery, necessary resumptions, artifact banking, Overleaf sync and push.
The queue initially contained unrelated jobs 308640/308648/308650 and old E9 job
302725 (`DependencyNeverSatisfied`); none was changed. No GLM outputs or jobs were
found. `cn11-dgx` remains MIXED with its September 1 boot and no affirmative repair
evidence; retain the campaign's exclusion. Current QOS limits: dgx 4 running/5
submitted, a40 3/6, l40 4/5.

Both historical Qwen3 item CSVs exist under `results/E8/`: think from job 301968
(17,750 generations, vLLM 0.8.5.post1, 16,384 cap) and nothink from 302596.
All four known worktrees and the live exports were searched; these are the only
matching raw files found. Strict recovery validation and private HF inventory are
next; no fresh Qwen3 generations are justified at this point.

Submitted **308965**, `lrd-qwen3-recover`, a40/a40, 2 CPUs, 8 GB, 30-minute
ceiling, no GPU. Interpreter: repository `.venv/bin/python`. It validates each
historical mode separately against both original marginals with the default
250 items/cell, writing only `results/E8/recovered/*_joint.csv` on success.

Recovery **308965 passed both modes**: 71 cells and 17,750 responses per mode,
matching both saved marginals without relaxed tolerances. Submitted **308971**,
`lrd-glm-checks`, a40/a40, 4 CPUs, 16 GB, 30 minutes, `afterok:308965`, for
the response/provenance report and targeted campaign/model/Overleaf tests.
The private HF inventory at `d821b230e698bcc4a88337b91ad7012faf3414e4`
contains thinking items (11,858,088 bytes; SHA256
`db6ec7a10f7af65a0929427b2c6d43033a7a1e33ce0fdd087765af8ad14e94fe`),
but no no-thinking files and no GLM files. Bank the recovered no-thinking originals.
Overleaf `sync` stopped before modifying sources: no cluster shared baseline.
Read-only access to the documented project also failed for lack of credentials;
the Mac's Keychain connection is not available on Prajna.

Check job 308971 failed in 20 seconds on an audit assertion that assumed all
historical saved outputs were nonempty. This is a retention diagnostic, not a
failed marginal match: the report now counts empty outputs and zero-token rows
without discarding them. Resubmission with `afterok:308965` was rejected because
Slurm had purged the dependency record. `sacct` independently confirms recovery
308965 `COMPLETED 0:0`, 51 seconds. Submitted **308974** with the same 4-CPU,
16-GB, 30-minute check allocation after that successful gate was verified.

Job **308974 passed 32 targeted tests**, covering campaign checkpoints, recovery,
model registry/loading kwargs and Overleaf merging. It also
generated `results/E8/recovered/Qwen3-8B_recovered_macro.csv` and a hashed
provenance report. On the shared non-en/zh nine-language pool, thinking joint
accuracy is clean 0.820444, en_cot 0.168000, zh_cot 0.188889; no-thinking is
0.748889, 0.216000, 0.370222 respectively. These are descriptive recovered
historical scores, not a new seed replication or new manuscript claims.
Thinking has 76 empty saved answers, no zero-token generations, and no retained
full traces; the historical saver stripped traces before storing `output`.
No-thinking has no empty outputs. Neither historical CSV has per-shard seeds.
Both raw files and eight recovery/original job artifacts were banked and verified
at private HF revision `afdd4f33a3ef09926ddd545a4afcdea41d9c660d`; raw files
match remote LFS SHA256 and sizes. See `Qwen3-8B_hf_verification.json` for hashes.

The isolated `.venv-glm` clone of `vllm-lrd-qwen3` completed; production environments
are untouched. Added scikit-learn, matplotlib and pytest only to the clone.
Submitted **308978**, `lrd-glm-checks`, a40/a40, 4 CPUs, 16 GB, 30 minutes,
to run the targeted tests under this interpreter (tests-only; no repeated recovery).
Model prefetch is complete at revision `b221b06fefb23ca320922cf6e68ab5f2fb82de81`.
The cloned-interpreter offline check, import/template/revision validation and
`pip check` passed. Frozen runtime: torch 2.6.0+cu124, transformers 4.51.3,
HF engine, bf16, T=0.6/top_p=0.95, inherited HF top_k=50 (not an explicit
registry override), 16,384 generated tokens. Environment lock and full config
are under `results/GLM/GLM-Z1-9B-0414/environment/`.

Submitted **308980**, `lrd-glm-smoke`, dgx/dgx, one A100, 16 CPUs, 256 GB,
4-hour ceiling, excluding cn11-dgx, `afterok:308978`; phase `smoke`, absolute
`.venv-glm/bin/python`, seed 0, HF engine, label `glm-v1`. This runs 22 paired
boundary forwards and 102 prompt generations. No full GLM phases have been
submitted: actual saved outputs, parsing, language labels, trace completion,
context/memory and throughput still require review after this gate.

Environment test gate **308978 failed**: 32 tests passed and the quant4bit-config
test failed because the cloned environment lacked bitsandbytes package metadata.
This is not a GLM inference failure; smoke **308980 never started** and remains
blocked by its failed dependency. Repairing only the isolated environment with
bitsandbytes 0.45.5. Submitted replacement gate **308984** (same a40/a40,
4 CPUs, 16 GB, 30 minutes). The waiting smoke's dependency will be updated
to `afterok:308984` (update succeeded). **308984 passed all 33 tests** in
95.18 seconds of test execution. The repaired environment gate is satisfied;
smoke is the next required gate, with no full-run jobs submitted. Smoke **308980
started at 17:31:41 IST on cn17-dgx**, imports and loading all four weight shards
passed; allocated GPU is an A100-SXM4-80GB. Started from pre-commit tree fb1bd43
with the exact loader/manifest changes subsequently committed as **44c614a**
(pushed to origin/shaanil); model-path source fingerprints are recorded in the
prompt manifest. Submitted **308987**, `lrd-glm-review`, a40/a40, 2 CPUs, 8 GB,
15-minute ceiling, `afterok:308980`, to summarize the actual 102 saved responses
for operator review. This report does not itself authorize full-run acceptance.

Initial GLM planning ceilings total 68 GPU-hours (including 4 for
smoke); full prompt estimates depend on smoke throughput. CPU sweep/probe ceilings
are 12+12+36 hours on 16 cores. Full runs remain gated on reviewed smoke outputs.

## Laptop preparation: GLM campaign (2026-09-12)

The user authorized preparing and pushing a GLM-Z1-9B-0414 campaign and a Prajna handoff.
No cluster jobs have been launched or cancelled from the laptop. See
[the run plan](glm_prajna_campaign.md) and [the user handoff prompt](glm_prajna_prompt.md).
The new positional-interpreter wrapper covers smoke, extraction, both E3 sweeps, E10,
prompt controls, a seed replicate and a descriptive thinking-prefix boundary check.
Prompt controls now optionally checkpoint per 25-item shard with configuration fingerprints,
retain full traces in this campaign, and export strict joint scores. Historical defaults stay
unsharded; new runs are labeled separately. The Qwen3 recovery helper checks ID pairing,
coverage and both original marginals before deriving joint scores. All GPU compatibility and
runtime estimates still need validation on Prajna. The historical cluster state below has not
been refreshed from this Mac.

Last updated: **2026-09-04** (morning), by a Prajna session that confirmed the E10 L21 re-run
(301775) landed `rc=0` overnight and banked it: 36/36 layers, 266 rows, 11 h 24 m on `cn42-l40`.
The read-out is in PICK UP HERE Step 4 — the layer slice reproduces the L20 run **bit-exactly**
across all 180 shared rows, the trough floor moves 0.0935 → 0.0921, and the anchor correction puts
`alg1` at 0.2433 and `pooled` at 0.1858, which inverts their order relative to the L20 run. The
three `fig_e10_*_Qwen3-8B` panels were regenerated at the L21 anchor, the run was synced to the HF
dataset repo, `hf_sync_results.py` was widened so paper figures sync at all, and **`open.md` Q3 was
closed** — both V1 hook-seam holes are fixed in `vllm_backend`, which unblocks intervention arms on
the Qwen3 env. The session also committed the last untracked script
(`vllm_firsttoken_prajna.sbatch`) and pushed everything; it launched and cancelled nothing. Before that, **2026-09-03** (afternoon), by a Prajna session that read out the 14:00 hand-off and found the Qwen3-8B smoke (301772) **hung, not failed**: it printed its banner on `cn11-dgx` and then `import vllm` never returned for the full hour, so 301773/301774 sit at `DependencyNeverSatisfied`. The node is the cause, not the env or the partition — the account's other project had two vLLM servers never come up on cn11-dgx in the hour before, while the same launch came up in ~6 min on cn14/cn17-dgx and cn44-l40. Two facts corrected on the way: **the dgx A100s are 80 GB**, so the 2026-09-01 route-around-dgx rule was built on a false premise (CLAUDE.md Corrections #10), and the smoke sbatch now bounds the import at 15 min and names the node. The E10 L21 re-run (301775) is healthy on `cn42-l40`, 21/36 layers and inside the trough's ladder block; ETA ~18:30–19:00 IST against a 23:20 wall. Nothing was launched or cancelled; the resubmit needs the user's go-ahead and is spelled out in PICK UP HERE. Before that, the same day, by a Prajna session that found both of yesterday's launches dead — the Qwen3-8B smoke (301259) failed at its first MGSM load on a `huggingface_hub` 1.x-only call that the hub-0.36 vLLM envs do not have, so both gated `c3` jobs never ran, and the E10 L21 re-run (301105) timed out at 14 h on an a40 node running 3.5× slower than the l40 it was sized from, with no thread pin in the sbatch — and fixed all three causes without launching anything: the hub guard in `src/extract.py` (verified under the Qwen3 vLLM interpreter), `OMP_NUM_THREADS` pinned to the cgroup in `e10_prajna.sbatch`, and per-layer `_INFLIGHT` checkpointing with resume in `e10_probe_erasure.py`. The lost run's log does answer yesterday's open obligation: the layer slice reproduces 300223 to |Δ| ≤ 0.012 across all 42 cells. Resubmits are blocked on QOS submit caps held by the account's other project; see PICK UP HERE. Earlier the same day, by a laptop session that fixed the workshop paper's venue — **Multi-LLL 2026** (AACL-IJCNLP, archival, double-blind, deadline **2026-09-15**) — put the official ACL template in the tree unmodified, migrated `main.tex` onto it, and added a compliance checker and an `acl-paper` skill so the format is verified rather than remembered. The headline is the page budget: **8 body pages, not four**, with references and appendices unlimited, and the body currently ends on page 4. No cluster state was touched; the three in-flight Qwen3 jobs in the hand-off below are exactly as the Prajna session left them. Before that, **2026-09-02** (later), by a Prajna session that recorded the three morning `c3` launches — R1-Distill (301051) running, both Qwen3-8B arms (301052/301053) **failed at load because the `vllm-lrd` env is vLLM 0.7.3 / transformers 4.49.0, and Qwen3 needs vLLM ≥0.8.5 on torch 2.6** — and, on the user's go-ahead, submitted the Qwen3-8B E10 probe re-run at the corrected **L21** anchor as **301105** (`a40`, 14 h, no `E10_TROUGH`, anchor read from the shared JSON); the L20 run is archived under `superseded/`. Earlier the same day, by a Prajna session that confirmed both new-model E10 probes landed (300223 Qwen3-8B, 300224 R1-Distill, both `rc=0` on `l40`, 7.7 h and 12.0 h) and banked the CSVs, the final job logs, and this entry to `origin/shaanil` so a laptop session can do the read-out. The headline rows already say the two models disagree: at its trough the Qwen3-8B frozen probe falls to **0.112** under `alg1` (floor 0.09) while R1-Distill's stays at **0.946**, so the rank-10 projection removes essentially all linearly decodable language identity on one model and almost none on the other. Nothing else was touched; the analysis belongs to the laptop session. Before that, **2026-09-01**, by a Prajna session that closed out PART C on both models and answered two long-open questions. **Peak GPU memory is measured at last: 31.99 GiB (R1-Distill) and 33.88 GiB (Qwen3-8B) of a 44.40 GiB L40S — 72% and 76% of the card**, against a standing prediction of ~16 GB, so the prediction was low by more than 2x and the headroom is ~11 GiB, not ~30. The work still routes around `dgx` (a 40 GB A100 would in fact be *tighter* than the 46 GB L40S) but the margin is 24%, so batch sizes must not be raised and nothing above 8B may be assumed to fit. The reason no such number ever existed is that the instrumentation was **MPS-only** and returned NaN on CUDA; that is fixed in `b3a57b9`, along with an `nvidia-smi` sampler in both sbatch wrappers, and the two independent instruments agree to 527 MiB (the CUDA context). The E10 probes were also **rescheduled from 24 h to 36 h** — 300223/300224 replaced 300204/300205, started before the old pair was cancelled so no time was lost — because the Qwen3-8B probe scaled to ~23 h against a 24 h wall and does not checkpoint. All three resubmitted sweeps landed `rc=0`, and they carry two findings: **R1-Distill replicates the en/zh pivot reading and Qwen3-8B does not** (gaps of +0.2033/+0.1616 at the trough decaying to +0.0530/+0.0000, against +0.05/+0.04 decaying to *negative* values), and — unprompted — **the committed Qwen3-8B headline CSV is stale**, derived from a pre-`enable_thinking` cache seven hours before commit `0c3ea45` fixed the extraction template. It disagrees with the current cache by a mean of 0.127 growing to 0.31 with depth, while the Qwen2.5-7B control reproduces to 1e-4 on all 28 layers. Three questions are left for the user at the end of that section. Before that, **2026-09-01**, by a Prajna session that found PART C **wiped mid-flight by an administrative cancellation at 16:49** and restarted it. Three of the seven PART C steps had completed before the event — both `mgsmacts` jobs (300106/300107, under six minutes each on an L40S) and R1-Distill's Version-A sweep (300108) — and the other four were `CANCELLED by 0`, uid 0, alongside unrelated jobs across the account and two `NODE_FAIL`s at exactly `16:49:01`. That is an admin `scancel`, not an OOM and not a code error, so every killed step was resubmitted unchanged: **300201–300205**, all on `a40`/`l40`, none on `dgx`, all five RUNNING within ninety seconds. The session also read out R1-Distill's Version A (**trough at layer 16**, rho=0.4586, with a pivot gap of **+0.2033** at the trough collapsing to **+0.0530** at the last layer — the pivot reading replicates on a reasoning-distilled model) and seeded **both** trough JSONs, R1-Distill's via the rank-sweep fallback exactly as the brief predicted. Two things need the user's eye: the Qwen3-8B E10 probe (300204) scales to **~23 h against a 24 h limit** and may time out with nothing written, and **peak GPU memory is still unmeasured** — the samples the previous session took were never written to a file, and `mgsmacts` was the last GPU work in the chain, so it now needs a one-line instrumentation change rather than another job. Before that, **2026-09-01**, by a Prajna session that found both new-model `extract` jobs already **COMPLETE** and published the fact: 299864 (R1-Distill) and 299865 (Qwen3-8B) returned `COMPLETED 0:0` on `cn45-l40` in **21m28s and 24m45s**, and both caches match their predicted byte counts to within 6 kB, so the stratified sample and the layer counts are exactly what we thought. Prefetch verifies clean for both models. The one thing it could not deliver is the peak-GPU-memory number — nothing in the pipeline records it, so the route-around-`dgx` question stays open; see the entry for what is being done about that. With both caches real, the PART C chain was started for both models. Before that, **2026-09-01**, by a Prajna session that established and published the state of the two new-model extractions and changed nothing else: the R1-Distill prefetch is complete and verified, both `extract` jobs went to `l40` as intended but had been `PENDING (Priority)` since last night with no node ever assigned. On the user's go-ahead they were cancelled and resubmitted at `--time=08:00:00` — **299864** (R1-Distill) and **299865** (Qwen3-8B) — and both started within seconds on `cn45-l40`, confirming the 24 h walltime, not fair-share or QOS, was what kept them out of backfill. Both are due to finish by 17:05 today; PART C is unblocked per model as each cache lands. It also validated the cache-size formula against the existing 7B cache to five significant figures, and left one question open — whether to resubmit at a shorter walltime to become backfill-eligible. A laptop session the same day landed the E9 read-out ([`E9_results.md`](E9_results.md) — no dot dominates and there is no frontier) and with it two corrections to numbers quoted below. Before that, **2026-08-31**, by three sessions on the same day. The third (Prajna) read out E10 (298249 — language is displaced, not erased, but `pooled` does not discriminate and the probe is at ceiling), settled the en/zh pivot with jobs 299139/299140, and landed the E9 `lamgrid` clean cell at the 1024 cap. The Prajna session read out E3 Version B (298250 — the trough holds at layer 18 across the corpus swap), banked both sweeps and their job logs to the HF repo, and confirmed E10 (298249) landed. The laptop session pulled those artifacts down, found the L18→L19 recovery to be a 4.1σ *dispersion* discontinuity unique to Qwen2.5-7B, struck the `pooled > alg1` caveat from `paper_outline.md` as an n=512 artifact, and landed the per-pair patch to `e3_rank_sweep.py` (unsubmitted). Earlier the same day, the session that reconciled this branch with the landed `lamgrid` status entry, and recorded the two loose ends the 297712 read-out had left: the job log missing from its export bundle, and the tracked `promptctl_{agg,paired}` aggregates still carrying superseded 295383 numbers. Both are closed; see the `c3` section. Before that, **2026-08-29**: the session that ran the `en`-complete 7B C3 re-run (job 297712) and used its new `en` cells to **correct** the script-family claim written the day before: script gates whether a pivot can beat the Chinese attractor, it does not choose the destination. Earlier the same day: the session that submitted the E9 `lamgrid` asymmetric-λ grid (job 297691, see "Live now"). Before that, **2026-08-28**: the session that read out job 295383, banked its per-item rows into `exports/`, and found both the (now-corrected) script split and the replicate-based decode-noise floor recorded in the `c3` section.

---

## The live campaign

A **workshop paper** (`docs/workshop/`), deadline **2026-09-15**. Its finding is *language
substitution*, not disentanglement: the intervention does not free reasoning from language, it
swaps the output language. The two experiments in flight are the ones that pin that claim down.

- **E8** — the paper's control and replication arms. Phases `c3` (prompt control, §6),
  `d1` (Zhao's 4×4 λ grid, §8), `b2` (fidelity-locked eval, confirms §5), `d2` (layer-permutation
  A/B, §8). Default model set: Qwen2.5-7B, Qwen2.5-3B, gemma-2-2b.
- **E9** — the fidelity/accuracy trade-off grid (Figure 3). One model by design (Qwen2.5-7B;
  rationale in `docs/workshop/design_rationale.md`). Phases `extract → calib → smoke → grid`.

E3–E7 are complete or parked; their read-outs live in `docs/experiments/E<N>_results.md`. Nothing
below re-litigates them.

---

## PICK UP HERE — Qwen3 chain relaunched as 301967→301968 after the in-process fix; the `nothink` arm still needs a dgx slot; E10 (301775) **landed** (2026-09-04 11:00 IST)

Written for the next session. Delete once the chain is relaunched and E10 is read out; the dated
sections below carry the full record.

**What the 14:00 read-out found.** Of the four jobs the noon hand-off left live, one is dead and its
two dependents are stranded; the fourth is healthy.

| job | what | outcome | why |
|---|---|---|---|
| 301772 | Qwen3-8B vLLM smoke, both modes | **TIMEOUT at 1 h on `cn11-dgx`**, nothing after the banner | `import vllm, torch, transformers` never returned (below) |
| 301773 / 301774 | `c3 Qwen3-8B vllm think` / `nothink` | **never ran**, `DependencyNeverSatisfied` | gated `afterok:301772`, as designed |
| 301775 | E10 probe, Qwen3-8B at L21 | **COMPLETED `rc=0`** on `cn42-l40`, 36/36 layers in 11 h 24 m | landed 20:48, well inside the 23:20 wall |

**Why the smoke hung, and why it is the node.** The `.out` stops at the banner; the next line of
the sbatch is the import-and-print-versions probe under the `vllm-lrd-qwen3` interpreter, which on
the a40 yesterday (301259) printed within three minutes and on the login node takes 2 m 42 s wall
for 9 s of CPU (the shared FS, not the code). On cn11-dgx it produced nothing for sixty minutes and
the `.err` holds only SLURM's time-limit line — not one of the hand-off's three cases. The
discriminating evidence is the account's other project: in the hour before our job, its
`m2_mask_transfer_p012` (301548) and `smoke_gprox` (301551) both landed on cn11-dgx and both ended
`server never became healthy` after 30 min of waiting on a vLLM server for Qwen2.5-1.5B, while the
identical launch reported `server up after 71x5s` on cn14-dgx and cn17-dgx (301846/301847) and
`65x5s` on cn44-l40 (301801) the same morning. Three vLLM bring-ups failed on cn11-dgx and none
elsewhere; the node still shows `State=MIXED` with no `Reason` set, so SLURM does not know. Treat
it as wedged (GPU/driver or its FS mount — undiagnosable from user space) and exclude it.

**Two corrections that fell out.** (i) The banner reads `NVIDIA A100-SXM4-80GB, 81920 MiB`, as
does every dgx header in `slurm_logs/` and the other project's logs — **the dgx A100s are 80 GB**.
The 2026-09-01 reasoning that a "40 GB A100 would be *tighter* than the 46 GB L40S", and the
routing of Qwen3-8B around dgx that followed, were built on a wrong number; dgx is the roomiest
card on the box. Recorded as CLAUDE.md Corrections #10 and in the smoke sbatch's header. (ii)
`qwen3_smoke_prajna.sbatch` now wraps the import probe in `timeout 900` and exits 5 with a message
naming the node and the `--exclude` to use, so a repeat costs 15 min, not the hour.

**Step 1c — 301937 FAILED at 15:56 on a third distinct bug; fixed in code (`08a46c7`) and
relaunched as 301967→301968 at 16:30 IST on the user's go-ahead.** The spawn fix worked — the
import probe passed in three minutes on cn41-l40, prefetch verified, and the forked-CUDA error is
gone — but both arms then died at engine construction, after all five weight shards had loaded,
in `resolve_inner_model` (`src/vllm_backend.py:71`): `'SyncMPClient' object has no attribute
'engine_core'`. That is not a missing entry in `_INNER_MODEL_PATHS`. **vLLM 0.8.5's V1 engine runs
`EngineCore`, and therefore the model, in a child process**, behind a ZMQ handle; the `nn.Module`
the hook seam needs is not in our process at all, so no attribute walk can reach it. Every
validated run to date was 0.7.3 running V0 in-process, which is why the V1 branch of the path
table had never actually been exercised.

Fixed by `os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")` before the vLLM import in
`VllmRunner.__init__`, which selects `InprocClient` — whose chain
`engine_core.engine_core.model_executor.driver_worker.model_runner.model` is exactly
`_INNER_MODEL_PATHS[0]`, verified against the installed 0.8.5 source (`InprocClient.engine_core`
→ `EngineCore.model_executor` → `UniProcExecutor.driver_worker`, a `WorkerWrapperBase` whose
`__getattr__` delegates to the real Worker, → `.model_runner.model`). It also **retires** the
301929 fork bug rather than working around it: with no child process there is no fork for
`get_device()` to poison. `setdefault`, so an explicit override still wins and then fails loudly.
`vllm_backend.py` is the only place in the repo that constructs an `LLM`, so the fix covers the
smoke, `e8 c3` and `e9` with no sbatch change — which matters, because **the c3 arms would have
died the same way even if the smoke had passed**: `resolve_inner_model` runs unconditionally in
`VllmRunner.__init__`, so it breaks clean arms too, and `e8_prajna.sbatch` has the same env gap.

**The queue, and why only two jobs went in.** `scancel 301938 301939`, then **301967** (smoke,
`dgx`, 1 h, `--exclude=cn11-dgx`) and **301968** (`c3 think`, `dgx`, 12 h, same,
`afterok:301967`). All three partitions were at their submit cap when this was written — l40 5/5
and a40 6/6, both held by the account's other project — and dgx had exactly **two** free slots
after the cancel (`MaxSubmitPU=5`, three of the other project's jobs running). So the `nothink`
arm could not be submitted yet: **it goes in as soon as the smoke leaves the queue**, with no
dependency needed, as

```bash
sbatch --job-name=e8-c3-qwen3-nothink --partition=dgx --qos=dgx --time=04:00:00 \
  --exclude=cn11-dgx scripts/prajna/e8_prajna.sbatch c3 Qwen/Qwen3-8B vllm nothink
```

Note also `MaxJobsPU=4` on dgx against the other project's three running jobs: only one of our two
c3 arms can *run* at a time until one of theirs ends, so `nothink` will likely pend behind
`think` even once it is submitted. That is queueing, not a fault.

**Step 1b — 301929 FAILED at 15:39 in six minutes; 301930/301931 are `DependencyNeverSatisfied`
again. A new environment bug, and the smoke's own fault, not cn42's.** The import probe passed in
three minutes on the L40S (so the cn11 diagnosis stands), prefetch verified, and both arms then
died at engine start with `RuntimeError: Cannot re-initialize CUDA in forked subprocess`. vLLM
0.8.5's V1 engine forks an EngineCore subprocess; `run_eval` calls `get_device()` →
`torch.cuda.is_available()` before the engine exists, which poisons the fork, and vLLM's own
spawn guard only tests `torch.cuda.is_initialized()`, which stays False. The 0.7.3 env runs V0
in-process and never cared. `e8_prajna.sbatch` and `e9_prajna.sbatch` have exported
`VLLM_WORKER_MULTIPROC_METHOD=spawn` all along; `qwen3_smoke_prajna.sbatch` never mirrored that
block, so the gate was not running under the runtime it gates. Fixed: the smoke now exports the
same three lines as c3 (`VLLM_LOGGING_LEVEL`, `TOKENIZERS_PARALLELISM`, the spawn method). Both
scripts keep `if __name__ == "__main__":` guards, which spawn's re-import needs. **Relaunched at 15:58 IST on the user's go-ahead: 301930/301931 cancelled; the chain is now
**301937** (smoke, `l40` cn41, started at once), **301938** (`c3 think`, dgx, 12 h) and **301939**
(`c3 nothink`, dgx, 4 h), both `afterok:301937` with `--exclude=cn11-dgx`.**

**Step 1 — DONE at 15:37 IST on the user's go-ahead.** 301773/301774 cancelled; the chain went
in as **301929** (smoke, `l40`, 1 h), **301930** (`c3 think`, `dgx`, 12 h, `--exclude=cn11-dgx`,
`afterok:301929`) and **301931** (`c3 nothink`, `dgx`, 4 h, same). The smoke moved to l40 because
it fit l40's last submit slot while dgx, after the cancel, had exactly two — one per arm — and a
46 GB smoke is the stricter gate for an 80 GB run. The original reasoning, kept for the record:

**Step 1 (as planned) — relaunch the chain.** Both dependents must be
cancelled first: they are dead weight and they hold two of the five `dgx` submit slots
(`MaxSubmitPU=5`; the account currently holds 5 on dgx: 301846/301847 running, 301879 pending, and
these two). After the cancel the account is at 3, so **only the smoke and the `think` arm fit**; the
`nothink` arm goes in once the smoke has finished (~20 min) with no dependency needed. From the
repo root:

```bash
scancel 301773 301774
S=$(sbatch --parsable --job-name=lrd-qwen3-smoke --partition=dgx --qos=dgx --time=01:00:00 \
      --exclude=cn11-dgx scripts/prajna/qwen3_smoke_prajna.sbatch Qwen/Qwen3-8B)
sbatch --job-name=e8-c3-qwen3-think --partition=dgx --qos=dgx --time=12:00:00 --exclude=cn11-dgx \
  --dependency=afterok:$S scripts/prajna/e8_prajna.sbatch c3 Qwen/Qwen3-8B vllm think
# after the smoke reports rc=0 (watch slurm_logs/lrd-qwen3-smoke-$S.out for "qwen3 smoke finished rc=0"):
sbatch --job-name=e8-c3-qwen3-nothink --partition=dgx --qos=dgx --time=04:00:00 --exclude=cn11-dgx \
  scripts/prajna/e8_prajna.sbatch c3 Qwen/Qwen3-8B vllm nothink
```

The alternative is `a40`, which has four free submit slots so all three go in at once with the
original dependencies, but `MaxJobsPU=3` with two 47 h jobs already running serialises them
(smoke → think → nothink, ~8–10 h end to end, and the a40 is a 46 GB card). dgx runs the two arms
concurrently once the smoke passes and now has no memory argument against it, so dgx is the
recommendation. Either way `--exclude=cn11-dgx` costs nothing on a40 and is correct on dgx.

**Step 2 — read the smoke** exactly as the noon hand-off said: zero-token generations mean the KV
window (`E5_VLLM_MAX_MODEL_LEN`), a surviving literal `<think>` means the trace is being cut, a
traceback before any `== smoke:` line is an environment bug. A 15-minute `exit 5` with the new
"import hung" message means another bad node: add it to `--exclude` and resubmit.

**The V1 hook seam is fixed — `open.md` Q3 is closed.** Two holes stood between the 0.8.5 env and
any *intervention* arm, and neither announced itself. Prefix caching is now passed as an explicit
`enable_prefix_caching=False`; V1's override is guarded on `is None`, so the explicit value
survives, and this one could never have been masked around, because a cached prefix means the
edited layers never re-run and the edit is *absent* rather than clipped. Chunked prefill cannot be
turned off under V1 at all, so the hook stopped deciding `prompt_only` per forward and now decides
it **per token**: `prompt_token_mask` reads `num_prefill_tokens` on V0, and on V1 buckets tokens by
`query_start_loc` and compares each one's absolute position against its request's
`input_batch.num_prompt_tokens`. Comparing positions rather than query lengths is the part that
matters — a chunked prefill's final chunk can be one token, shaped exactly like a decode step, and
only the position tells them apart. The old rule's real-world failure was simpler: a middle chunk
(positions 4..6 of a 10-token prompt) contains no zero, so the whole chunk was skipped as decode.

Two consequences to know before the next Qwen3 launch. This depends on the in-process fix
(`08a46c7`) — reaching `input_batch` needs the model runner in this process — so the two changes
are a pair. And `interventions()` now **refuses to register a hook** for a `prompt_only` spec if
the built config comes back with prefix caching on, or with chunked prefill on and no exact mask
source; an E9 Qwen3 arm will therefore fail loudly at setup rather than quietly produce a null
result, which is the point, since a dropped edit and a weak edit are indistinguishable in the
output. `tests/test_vllm_prompt_mask.py` (14 cases, no vllm import) pins the mask; the full suite
is green. None of this is exercised against a real engine yet — that needs a GPU job.

**The Qwen3-8B c3 pair is COMPLETE — `nothink` landed as 302596** (`rc=0`, 1 h 20 m on `cn43-l40`),
so `think` (301968) and `nothink` now both exist and all four aggregates are committed. The
contrast reads cleanly and in one direction: **thinking buys the most where the model is weakest.**
On the clean arm, `te` **+0.204** and `sw` **+0.120**, against `zh` +0.016 and `en` +0.024 — close
to monotone in baseline strength. By condition the gain is largest on `en_cot_nativecue` (+0.090)
and smallest on the `en_question` ceiling (+0.015), which is what you would expect if thinking
substitutes for the pivot rather than adding to it. Still to do: add both tags to `RUNS` in
`scripts/e8_promptctl_table.py` and generate the table.

**The E9 smoke gate OOM-thrashed, and the cause is a cap that only bites reasoning models.** Job
302604 sat at **0 of 750 generations for 2 h 15 m** on its HF leg, emitting one
`CUDACachingAllocator ... allocation failed with OOM` warning every 30 s — allocating ~1.6 GB with
~1 GB free on a 46 GB L40S. It was cancelled on the user's go-ahead rather than left to run out its
wall, since `afterok` would have failed either way and taken the grid with it.

`run_eval` defaults to `E5_EVAL_BATCH=16`, and `E5_EVAL_MAX_BATCH_TOKENS` caps **prompt** tokens
only — neither knob knows about `max_new_tokens`. At the reasoning cap of 16384 that asks for 16
concurrent sequences × ~19k positions of KV, roughly 18 GB on top of a 15 GB model, and the
allocator retries rather than failing. The Qwen2.5-7B smoke never saw it because its cap was 512.
This is the same shape as Corrections #4: a default that is correct for non-reasoning models and
silently wrong for reasoning ones. The sbatch now asks the registry and drops the HF leg to
`E5_EVAL_BATCH=4` for a reasoning model, and `E5_EVAL_BATCH` /`E5_EVAL_MAX_BATCH_TOKENS` are
accepted positional knobs so a caller can override. vLLM was never affected — it pages its own KV.

**The first fix was placed wrong and 302692 repeated the failure verbatim** — 0 of 192 generations
in 36 minutes, 28 OOM warnings. The sbatch sets its own `export E5_EVAL_BATCH="${E5_EVAL_BATCH:-32}"`
at line 125, and the fix's `[[ -z "${E5_EVAL_BATCH:-}" ]]` guard sat at line 190, *below* it, so the
value was already `32` and the block never fired. Two corrections fall out of that. The real batch
was **32, not 16**, so the KV ask was ~35 GB rather than ~18 — comfortably past a 46 GB card. And
that guard could never have worked where it stood, for any model: once line 125 runs, a caller's
explicit choice is indistinguishable from the default.

The decision now happens **at line 125 itself**, while the value is still unset, which also covers
an `E5_ENGINE=hf` grid rather than only the smoke. Its fallback is deliberately not permissive: if
the registry cannot be read it **exits 7** rather than defaulting to 32, because on a reasoning
model that path costs a full walltime and presents as a hang, not an error. The smoke phase now only
echoes the value it inherited.

Worth keeping as a check, not just a fix: the diff was correct in isolation and wrong in its
position, so reading it proved nothing. What would have caught it in minutes is that the fix's own
`echo` never appeared in 302692's log. **Confirm a guard fired before trusting it.**

Resubmitted as **302724** (smoke, `E9_N=64` — 192 generations instead of 750, still a real
two-engine comparison) → **302725** (grid, 4 lanes). The partial `e9_grid_smoke_hf` directory was
removed at each attempt; nothing was lost, as no shard ever completed.

**LIVE: 302603 → 302724 → 302725 — the E9 trade-off grid on R1-Distill**, submitted 2026-09-04
~12:25 IST on the user's go-ahead, `l40`/`l40`, chained `afterok`: `calib` (6 h) → `smoke` (3 h) →
`grid` (12 h, **4 GPUs**). **`calib` is DONE** — 302603, `COMPLETED` in 16 m 22 s, well under its
6 h; it froze the per-language dose→λ solve (`diffpca_wiener` centre `lam_mid=+0.300`, off-centre
0.187–0.477 over 11 langs × 3 rungs). The smoke and grid job ids above are the *second* pair: the
grid was first 302605 (single-GPU, swapped for lanes as 302611), and both were resubmitted again
after the smoke OOM — see the entry above. Nothing was lost at either swap. The run spec and the reasoning-model notes are in
[`docs/workshop/tradeoff_grid.md`](../workshop/tradeoff_grid.md).

**No code change was needed for the decode spec, which is the part worth knowing.**
`e9_tradeoff_grid.py` passes no `gen`, no `enable_thinking` and no `max_new_tokens`, and
`run_eval` resolves all three from the registry (`evaluate.py:287-289`). So a reasoning model gets
thinking-ON at a 16384 cap with t=0.6 / top_p=0.95 automatically, Qwen3 additionally gets top_k=20
because that is *its* model card, and Qwen2.5-7B keeps greedy-at-512 so the published grid stays
reproducible. The intervention is `scope="prompt_only"` on both the `AffineSpec` and the
`MaskHolder` (lines 224 and 260), hardcoded, and both `hooks` and `intervention_spec` are passed so
the fail-loud guard rejects a silently-clean "intervened" row.

**The grid now fans out over 4 GPUs in one job.** It was always shardable — one shard per
`(lang, arm)`, written last so a shard on disk is complete, existing shards skipped, plus an
`E9_LANGS` knob — but it had only ever run one engine on one card. `E9_LANES=N` wires that up: N
processes, one per allocated GPU, disjoint languages, then one authoritative `E9_REDUCE_ONLY` pass
after they join. At 24–40 GPU-h single-card, 4 lanes should bring it to **7–11 h**, inside the 12 h
wall rather than across 2–4 resubmissions. It still resumes if killed.

**One job with four GPUs, not four jobs**, because the QOS caps *jobs* (`MaxJobsPU=4`,
`MaxSubmitPU=5`) and the account is shared with the other project — `l40` was at 5 of 5 submitted
when this was decided, so separate one-GPU jobs would have bought nothing. And **data** parallel,
not tensor: `E5_VLLM_TP` is left unset deliberately, since an 8B model fits one card and TP would
pay an all-reduce per layer for nothing *and* move the model out of this process, which is what
broke the hook seam in 301937. The split deals the four low-resource languages out first so each
lane gets exactly one — a plain alphabetical round-robin puts `bn` and `te`, the two longest
generators, in the same lane.

**The `smoke` phase is a gate**, chained `afterok` ahead of `grid`: read its VERDICT line, because a
failure there blocks the grid by design and has once been the gate's own fault rather than the
pipeline's (2026-08-24).

**Qwen3-8B's grid is deliberately NOT submitted.** Its tag routes to `vllm-lrd-qwen3` (0.8.5, V1),
so it would be the first *intervention* workload on the path fixed this morning, and job 302578 —
the first-token gate that validates it — is still `PENDING` behind the other project's dgx jobs.
R1-Distill routes to `vllm-lrd` (0.7.3, V0), the path every validated intervention run to date has
used, which is why it could start now. Launch Qwen3 once 302578 passes.

QOS accounting at submit time, since it decided the partition: `dgx` was at 4 of 5 submitted (the
account's other project holds two, plus our 302578), `l40` at 2 of 5. The chain went to `l40`
because that is where the three slots were, not because the L40S is the better card for it.

**LIVE: job 302596 — the Qwen3-8B `nothink` prompt-control arm**, submitted 2026-09-04 ~12:05 IST
on the user's go-ahead once L40S capacity opened. `sbatch --job-name=e8-c3-qwen3-nothink
--partition=l40 --qos=l40 --time=08:00:00 scripts/prajna/e8_prajna.sbatch c3 Qwen/Qwen3-8B vllm
nothink` — RUNNING on `cn43-l40`. This is the last missing half of the `think − nothink` contrast:
`think` landed as 301968 on 2026-09-03 (`rc=0`, 4 h 07 m on `cn18-dgx`) and `nothink` had never
actually been submitted — 301774 and 301939 both died as `DependencyNeverSatisfied` behind failed
smokes, so no `nothink` job has ever run.

The thinking mode is the **fourth positional argument**, and it is what stamps the output tag
(`964ceac`), so this writes `promptctl_{items,agg,paired}_Qwen3-8B_nothink.csv` and cannot clobber
the `think` run. Walltime is 8 h against an estimate well under that: `think` took 4 h 07 m on an
A100 while generating up to 3742 tokens an item, and `nothink` emits no `<think>` trace at all (the
smoke's longest was 857). The generous margin is because **`c3` does not resume** — it writes
nothing until the end, so a walltime kill costs the whole phase.

Preflight: `e8_prajna.sbatch` and `e8_prompt_control.py` are both unchanged since `think` ran, so
the grid shape is already validated by that run; the `PC_DRYRUN` check agrees exactly — 17,750
generations over 7 conditions, `clean: 2750`, which is what the sbatch header says to expect. The
cap is left at the registry's 16384 because `model_spec('Qwen/Qwen3-8B').is_reasoning` is True;
that is generous for a no-trace run but cannot introduce a truncation confound.

Read out per Step 3 below: add `Qwen3-8B_think` and `Qwen3-8B_nothink` to `RUNS` in
`scripts/e8_promptctl_table.py` before calling it. Note that the `think` aggregates are still
**untracked** in `results/E8/` — bank both arms together.

**LIVE: job 302578 — the first-token gate on the Qwen3 env****LIVE: job 302578 — the first-token gate on the Qwen3 env**, submitted 2026-09-04 ~11:45 IST on
the user's go-ahead. `sbatch --job-name=vllm-ft-qwen3 --exclude=cn11-dgx
scripts/prajna/vllm_firsttoken_prajna.sbatch Qwen/Qwen3-8B` — `dgx`/`dgx`, one A100-80GB, 2 h wall,
n=48 per language on `en,sw`. It is the validation the V1 fixes above have not had: the vLLM leg
runs under 0.8.5, so it exercises the new per-token mask, and it is the first thing to trip
`_assert_prompt_only_seam` if the built config disagrees with what we asked for. Expect well under
the wall — the work is two model loads plus one forward pass per prompt.

Two things had to be fixed before it could be submitted, and both were live traps rather than
tidying. The sbatch **hard-coded the 0.7.3 interpreter** (`envs/vllm-lrd/bin/python`), written in
August before `prajna_env.sh` learned to derive `LRD_VLLM_PY` from the tag; pointed at Qwen3 it
would have died in about a minute with `KeyError: 'qwen3'`, exactly as 301052/301053 did. It now
reads `${E9_VLLM_PY:-$LRD_VLLM_PY}`, which is what e8 and e9 already do. And
`validate_vllm_firsttoken.py` built its runner at **`max_model_len=4096`** while calling no
`check_context_window`, so an 8-shot prompt that did not fit would have come back empty and read as
a validation failure rather than a configuration error (Corrections #4). Raised to 8192, the repo
default; the cap costs no VRAM.

Read it out from `slurm_logs/vllm-ft-qwen3-302578.out`. A pass is the relative verdict in step 3/3
holding within `--max-drop 0.10`; a `RuntimeError` out of `interventions()` is the new guard firing
and means the engine config came back wrong, not that the edit is weak.

**Step 3 — c3 read-out**, unchanged: `promptctl_{items,agg,paired}_Qwen3-8B_{think,nothink}.csv`
land in `results/E8/`; sync from the login node (`hf_sync_results.py --tag Qwen3-8B`); add
`Qwen3-8B_think` and `Qwen3-8B_nothink` to `RUNS` in `scripts/e8_promptctl_table.py` (job id,
date, bundle dir, decode string `sampling per model card (temperature 0.6, top_p 0.95, top_k 20)`)
**before** calling it; bank a bundle like `exports/e8c3_promptctl_DeepSeek-R1-Distill-Qwen-7B_2026-09-02/`,
whitelist it in `.gitignore`, commit. The contrast that matters is `think − nothink`; use each run's
`{p}_question` replicate spread as its noise floor. `c3` does not resume — a `think` arm killed at
12 h is resubmitted at `--time=20:00:00`.

**Step 4 — E10 read-out: done, and the run is banked.** 301775 finished `rc=0` at 20:48 on
`cn42-l40`, 36/36 layers in 41 040 s (11 h 24 m) against the 14 h wall, and wrote 266 rows to
`results/E10/Qwen3-8B/E10_probe_erasure_Qwen3-8B.csv` — the `_INFLIGHT` file is gone, layers 0..35
are contiguous, and the projection above was close (it predicted ~18:30–19:00; layer 35's floor
permutations cost 7 569 s rather than 300223's 4 753 s). The CSV, the job log, and this entry are
committed and pushed to `origin/shaanil`.

The superseded README's prediction holds exactly, not approximately: **all 180 rows the two runs
share are bit-identical** in `acc`, so the layer slice is anchor-independent as claimed, and the 86
rows that differ per side are precisely the rank and dose ladders, which exist only at each run's
own anchor. The floor did move, in the direction and by the magnitude the README anticipated —
measured at {0, trough, 35}, the trough cell reads **0.092145 at L21** against **0.093527 at L20**,
while the L0 and L35 floors are byte-identical (0.088945, 0.092).

**The anchor change moves the headline, and it moves the two controls in opposite directions.** At
rank 10, λ=1, frozen: `alg1` **0.112 → 0.2433** and `diffpca` **0.3705 → 0.2964** — but those two
numbers were already visible in the L20 run's own L21 layer slice, so they are the anchor being
corrected, not a new measurement. What is genuinely new is `pooled`, an anchor-only probe with no
layer slice to check it against: **0.3364 at L20 → 0.1858 at L21**, now *below* `alg1` rather than
three times it. `random` stays pinned at 1.0000 on both, so the control that should not move does
not. The cross-model conclusion is untouched: Qwen3-8B's frozen probe still collapses toward its
0.09 floor where R1-Distill's holds at 0.946.

**Figures regenerated and the run synced.** The three `fig_e10_*_Qwen3-8B` panels are rebuilt from
the new CSV (`d5e4cab`); the trough rule moves to L21 and the two ladder panels take the numbers
above, while the layer panels are unchanged in substance because the shared rows are bit-identical.
They were also the last figures predating the `paperstyle` font fix — the other two models were
regenerated on 2026-09-03 — so they come across from DejaVu Sans/Type 3 to the paper's serif at the
same time, which is the whole reason their PDFs shrink by about a quarter. The CSV and the job log
are on the HF dataset repo as of the `sync Qwen3-8B artifacts` commit at 2026-09-04T05:34Z, verified
by blob id against the local files rather than by the script's exit code.

One thing to know about that sync, because it looks like a fault and is not: `hf_sync_results.py`
prints `No files have been modified since last commit` **before** its own `uploading …` banner. That
is stderr overtaking block-buffered stdout through a pipe — run it under `python -u` and the line
falls where it belongs, after the `provenance:` line, because it is the separate `meta.json`
`upload_file` at the end that had nothing to do. The folder upload committed.

**`hf_sync_results.py` now syncs paper figures too**, which it did not before: its `allow_patterns`
covered `figs/*<tag>*` but not `paper/workshop/figures/**`, so the dataset repo held every
intermediate figure and none of the ones actually in the paper. Three things had to be handled
rather than just adding a path. The E8 figures are stamped with a **shortened tag** —
`fig_dose_response_Qwen2.5-7B.pdf` for what everything else calls `Qwen2.5-7B-Instruct` — so the
figure patterns are emitted once per alias (`tag` and `tag` minus `-Instruct`). The cross-model
panels (`fig_rho_cross_model_*`, `fig_frontier`, `fig_joint`, `fig_tradeoff{,_low}`) carry **no tag
at all**, because they plot every model at once, so no per-tag sync would ever have picked them up;
they are now sent on every sync, which costs nothing since `upload_folder` skips them unchanged.
And the pattern for those is `fig_tradeoff.*`/`fig_tradeoff_low.*`, not `fig_tradeoff*`, because the
greedy form also swallows `fig_tradeoff_grid_Qwen2.5-7B` into other models' syncs. Verified on the
Qwen3-8B sync: 26 paper figures on the hub, byte-identical to local. Note that a `.png` there is
stored in **LFS**, so its `blob_id` is the pointer's sha1 — compare `lfs.sha256` against the file's
sha256, or every PNG will look like a mismatch. The `.pdf`s are plain blobs and compare by
`blob_id`.

One question is left for whoever does the analysis: `pooled` inverting its relation to `alg1` under
a one-layer anchor shift is worth a sentence of scrutiny before either number goes in the paper —
2026-08-31 already struck a `pooled > alg1` claim from `paper_outline.md` as an n=512 artifact, and
this is the same probe behaving unstably again.

The working tree is clean and `origin/shaanil` is level with it. The last untracked file,
`scripts/prajna/vllm_firsttoken_prajna.sbatch` — the first-token gate owed before any *E9* arm on
the Qwen3 env, not needed for c3 — is committed as `b3f1c17`, so the gate CLAUDE.md Correction #2
names is now reproducible from a clean checkout rather than living in one working tree.

---

## Both 2026-09-02 launches died — causes, fixes, and the relaunch (2026-09-03)

Written by a Prajna session that read out yesterday's hand-off. Delete this section once the resubmits
are in flight; the `c3` and E10 sections below carry the full record.

**What happened overnight.** Neither of the two things left running on 2026-09-02 produced a result.

| job | what | outcome | why |
|---|---|---|---|
| 301259 | Qwen3-8B vLLM smoke, both thinking modes | **FAILED rc=1 at 7m57s**, before the engine loaded | `huggingface_hub` API mismatch in `src/extract.py` (below) |
| 301260 / 301261 | `c3 Qwen3-8B vllm think` / `nothink` | **never ran**, still queued as `DependencyNeverSatisfied` | gated on 301259, as designed |
| 301105 | E10 probe, Qwen3-8B at the corrected L21 anchor | **TIMEOUT at 14 h** on `cn39-a40`, nothing written | ran 3.5× slower than 300223 on the l40 (thread oversubscription, below) |
| 301051 | `c3 R1-Distill think` | COMPLETED rc=0, 3 h 35 m | already read out and banked yesterday (`01bdf7d`) |

**Why the smoke died, and the fix.** The traceback is not one of the smoke's four checks; it is the
first MGSM load: `AttributeError: module 'huggingface_hub.utils._http' has no attribute
'set_client_factory'`. `_configure_hf_http` in `src/extract.py` (from `4f60fd8`, laptop-side
corporate-proxy support) swaps in an httpx client via a **hub 1.x** API. The repo `.venv` has hub
1.24 and is fine. Both vLLM conda envs pin hub **0.36.2**, which is requests-based and has no such
call. The old `vllm-lrd` env never hit it because it lacks `truststore`, so `verify` stays `None` and
the function returns early; `vllm-lrd-qwen3` *has* `truststore`, so it reached the call and died.
Any Qwen3 `c3` would have died the same way at its first item. Fixed this morning: the function now
returns before the swap when the hub has no `set_client_factory` (requests already honours the CA
env vars on its own). Verified on the login node under the `vllm-lrd-qwen3` interpreter:
`_configure_hf_http()` returns and `load_benchmark("mgsm", "en", ...)` loads offline.

**Why E10 timed out, and what survived.** Same script, same caches, same 16-CPU request as 300223,
which took 7.7 h on `cn44-l40`. On `cn39-a40` every layer took ~3.5× longer (L0 6562 s vs 1888 s;
mid-stack layers ~1000 s vs ~300 s), so the layer slice alone took 6.8 h, the trough's floor and
clean fit another 6.8 h, and the kill landed at arm 2 of 45. The trough block was 3.7 h on the l40
and would have been ~13 h here: 14 h was never enough on this node. The cause is not a slower CPU:
`e10_prajna.sbatch` set no thread limits, so OpenBLAS and torch sized their pools from the node's
visible cores — 64 on an a40 node against 32 on an l40 — inside a 16-core cgroup. Two fixes are
committed: the sbatch now pins `OMP/OPENBLAS/MKL_NUM_THREADS` to `SLURM_CPUS_PER_TASK`, and
`e10_probe_erasure.py` **now checkpoints per layer** to `E10_probe_erasure_<tag>_INFLIGHT.csv` and
skips completed layers on resubmit (`E10_RESUME=0` disables; a changed trough invalidates the file).
Round-trip tested on synthetic rows; not yet exercised by a real job.

The obligation yesterday's entry left — *does the anchor-independent layer slice reproduce
300223 row for row?* — is answered from the log even though no CSV was written: **yes**. Over the 42
`(layer, subspace)` cells at L0–L20 the max |Δ| in frozen accuracy is 0.012 (L16 alg1), the rest
under 0.006 and most under 0.002, and L20 at rank 10 reads 0.1131 against 300223's 0.112. So the
L21 re-run will change only the trough block, as expected, and the cross-model reading (Qwen3-8B
frozen ≈ 0.24 at L21 vs R1-Distill 0.946) is not in doubt.

**The queue is the constraint now, not the code.** This account's other project holds the GPU QOS
caps: `a40` has `MaxJobsPU=3 / MaxSubmitPU=6` and the user has 3 running + 3 pending there
(301681, and the two dead-dependency c3 jobs); `l40` has `MaxSubmitPU=5` and the user has 3 running
+ 2 pending. So nothing new can be *submitted* to l40 and only two slots open on a40 once
301260/301261 are cancelled. `dgx` has room (`MaxJobsPU=4`, 2 running). The E10 probe needs no GPU
and could go to `dgx` with `--qos=dgx` and no `--gres` — untested whether the partition admits a
job without one; the sbatch will say immediately.

**Launched 2026-09-03 ~11:30 IST, on the user's go-ahead.** 301260/301261 cancelled. The chain went
out on `a40` as below: smoke **301770** (1 h) and `c3 think` **301771** (12 h, `afterok:301770`).
The **`nothink` arm was refused** — `QOSMaxSubmitJobPerUserLimit`, the sixth a40 slot is 301681 from the
other project — and is **not submitted**. Both live jobs are `PENDING (QOSMaxJobsPerUserLimit)`:
the three running `m2_mask_*` jobs fill a40's `MaxJobsPU=3`, each on a 47 h wall and ~10 h in, so
nothing here starts until one of them ends. Once a submit slot opens, the nothink arm is the third
command in Step 2 with `--dependency=afterok:301770`; if 301770 has already completed by then, drop
the dependency. E10 (Step 3) is not submitted either.

**Moved to `dgx` at ~11:40 IST, on the user's go-ahead**, because a40 could neither accept the third
arm nor start the first two. 301770/301771 cancelled; the whole chain resubmitted with
`--partition=dgx --qos=dgx`: smoke **301772** (1 h, started within seconds on `cn11-dgx`), `c3 think`
**301773** (12 h), `c3 nothink` **301774** (4 h), both `afterok:301772`. This is the first Qwen3-8B
vLLM work on a 40 GB A100; the campaign had routed Qwen3 around dgx on the strength of the HF-path
peak (33.88 GiB at the 16384 cap), and the smoke is the test of whether vLLM's own KV budgeting fits
the thinking window there. If it fails on zero-token generations, that is the window, not the model.

**E10 resubmitted at ~11:50 IST, on the user's go-ahead, as 301775** — `l40`, 14 h, no anchor argument
(JSON reads L21), fresh run (no `_INFLIGHT` present), started within seconds on `cn42-l40` once the
account's own l40 jobs had cleared the submit cap. First job to run with the thread pin and the
per-layer checkpoint; L0 on this partition took 1888 s in 300223, and a comparable figure here is the
check that the pin did no harm. If it is killed, resubmit the same command and it resumes.

---

## Venue fixed, and the ACL template is in the tree (2026-09-03)

The workshop paper has a venue: **Multi-LLL 2026** — the Workshop on Multi-modality and
Multi-lingual Language Learning, in conjunction with **AACL-IJCNLP 2026** (Hengqin/Zhuhai,
2026-11-09), **archival** to the ACL Anthology, **double-blind**, deadline **2026-09-15**, dual
submission not allowed. That settles the two things the paper skeleton had been hedging since
2026-08-18, and one of them in our favour: the body limit is **8 pages**, not four, with references
*and* appendices unlimited. The current body ends on page 4, so there are roughly four pages of
headroom — the probe section (beat 3 of `docs/workshop/paper_outline.md`) and the prompt control
both fit without cutting anything already drafted.

The official ACL template is vendored unmodified at `paper/workshop/acl.sty` and `acl_natbib.bst`
(upstream commit `d5adc82`, checksums and the "may not modify" rule in
`paper/workshop/aclref/PROVENANCE.md`), with the formatting guidelines beside them at
`aclref/formatting.md`. `main.tex` now builds on it in `[review]` mode — anonymised and
line-numbered, as double-blind requires — and compiles clean: 8 pages total, A4, no undefined
references, no overfull boxes. Migration cost one real fix: `acl.sty` already issues
`\bibliographystyle{acl_natbib}`, so the old `plainnat` line had to go or BibTeX dies with
*"Illegal, another \bibstyle command"*. `main_long.tex` is deliberately left on plain `article` —
it is the arXiv/long-form draft, not the submission.

Compliance is now checkable rather than remembered:
`python3 .claude/skills/acl-paper/scripts/check_acl.py --build`. It gates on modified style files,
illegal preamble packages, body pages past the budget (measured at `\label{end:body}`, which must
stay the last line of the conclusion), wrong page size, text in the margin, unembedded figure fonts
and missing DOIs. The rules behind it are written up in the `acl-paper` skill.

It surfaced two things, one now closed. **Every figure PDF was Type 3**, matplotlib's default,
with the E3 and E10 scripts setting no font family at all so those figures rendered in DejaVu Sans
against the paper's Times. That is fixed: `figures/paperstyle.py` now owns `pdf.fonttype: 42` and
the serif stack for all three scripts, and refuses to run rather than let matplotlib fall back
silently to a sans default. **24 figure PDFs regenerated clean.** Five did not, and none can be
fixed by the font change alone — `fig_tradeoff` and `fig_tradeoff_low` need `results/E8/items/`,
which is not on the laptop, and the three `fig_e10_*_Qwen3-8B` files are output of the archived
**L20-anchored** run, so they are wrong in the anchor and not merely in the font. They should be
regenerated from **301105** when it lands, not patched. None of the five is in the paper.

Still open: **10 of 16 `references.bib` entries carry neither a DOI nor a URL**, which the
guidelines call mandatory where available. Three entries also abbreviate author given names to
initials. Both are camera-ready blockers rather than submission blockers.

---

## The new-model `c3` prompt-control runs: R1-Distill is in flight, Qwen3-8B cannot run on this vLLM (2026-09-02)

Three E8 `c3` jobs went out at 11:35 today, before this session started, and none had been recorded
here; this entry is the record. All three took the vLLM engine, which on this box means the
`vllm-lrd` conda env, not the repo `.venv`.

| Job | Model | Mode | Node | Outcome |
|---|---|---|---|---|
| 301051 | DeepSeek-R1-Distill-Qwen-7B | thinking, cap 16384 (registry), sampling per model card | `cn44-l40` | RUNNING, 10 h wall |
| 301052 | Qwen3-8B | thinking, cap 16384, out tag `Qwen3-8B_think` | `cn39-a40` | **FAILED** rc=1 at 6m49s |
| 301053 | Qwen3-8B | non-thinking, cap 1024, out tag `Qwen3-8B_nothink` | `cn44-l40` | **FAILED** rc=1 at 6m29s |

**Both Qwen3-8B jobs died at model load, on the same line, and it is an environment ceiling rather
than a bug in ours.** The `vllm-lrd` env is vLLM **0.7.3** on transformers **4.49.0** (torch 2.5.1,
xformers 0.0.28.post3, Python 3.11), and neither knows the `qwen3` architecture:

    ValueError: The checkpoint you are trying to load has model type `qwen3` but Transformers
    does not recognize this architecture.

The prefetch is fine — the snapshot resolves and `prefetch ok` prints — and the E3 extraction and
both E10 probes ran Qwen3-8B without complaint because they use the repo `.venv`, whose transformers
is 5.14.1. Only the vLLM path is blind to it. Qwen3 support arrived in **vLLM 0.8.5** ("Day 0
support for Qwen3 and Qwen3MoE", released 2025-04-28), which pins `transformers>=4.51.1`,
`torch==2.6.0` and `xformers==0.0.29.post2`. So the fix is not a package bump inside the existing
env but a new env — a torch 2.6 build under a fresh prefix — and every E7/E8/E9 vLLM number in hand
was produced on 0.7.3, so a 0.8.x env should be validated with `scripts/validate_vllm_firsttoken.py`
on Qwen2.5-7B before it is trusted for a Qwen3 arm (Correction #2 applies: first-token match, not
`pred` agreement, is the gate). The alternative is the HF engine in `.venv` for the Qwen3-8B arm,
which runs but is roughly 10× slower, and at a 16384-token thinking cap that is a multi-day job.
**Not decided here; the user's call.**

**301051 (R1-Distill) is alive and on its second condition**, but it deserves an eye. Its `clean`
condition (2750 items) took about 64 minutes, from 11:43 to 12:47, and there are seven conditions of
that size, which projects to 7.5–8 h against a 10 h wall. vLLM is logging KV-cache preemptions
(`Sequence group ... preempted by PreemptionMode.RECOMPUTE`), which is the 16384-token window on a
46 GB card and a slowdown rather than a fault. The real exposure is that `e8_prompt_control.py`
writes `promptctl_{items,agg,paired}_<tag>.csv` only at the end, so a walltime kill at hour ten
loses all seven conditions. Nothing was changed; it is not at risk yet.

## E10 Qwen3-8B re-run at the corrected L21 anchor — job 301105 (2026-09-02)

Job 300223 was anchored at **L20**, the stale pre-`enable_thinking` trough (CLAUDE.md Correction
#8); the honest current-cache trough is **L21**, which `bed5ae6` seeded into
`results/shared/trough_Qwen3-8B.json`. That is not a relabelling problem: `e10_probe_erasure.py`
computes the `rank` and `dose` ladders only at the anchor, so they exist at L20 and nowhere else,
and the headline moves — `alg1` frozen at rank 10, λ=1 is 0.112 at L20 against **0.243 at L21**, a
factor of two (still far below R1-Distill's 0.946, so the cross-model reading stands). The laptop
session archived the L20 run to `results/E10/Qwen3-8B/superseded/` with a README (`855eea1`) so the
live path can be overwritten.

On the user's explicit go-ahead, **301105** was submitted at 12:50 from the repo root:

    sbatch --partition=a40 --qos=a40 --time=14:00:00 scripts/prajna/e10_prajna.sbatch probe Qwen/Qwen3-8B

No anchor argument and no `E10_TROUGH` — the script falls back to the shared JSON, which now reads
21, so the `--export=NONE` trap does not arise. Two deliberate departures from the sbatch header:
`a40` rather than `l40`, because E10 requests no `--gres` (CPU-only linear algebra and logistic
fits) and the user may hold up to three GPU `c3` jobs across `l40`/`a40`; and 14 h rather than
24 h, because the 36 h hedge was against a ~23 h estimate that 300223's actual 7.7 h showed to be
badly wrong — 14 h is ~1.8× measured and short enough to stay backfill-eligible. The startup gate
**passed** within two minutes of start on `cn39-a40`: the log reads `tag=Qwen3-8B d=4096 layers=36 trough=L21` and `floor measured at layers [0, 21, 35] x 5 perms`, so the anchor came from the JSON by design and the job was left to run.

**When it lands, the read-out has one extra obligation**: say whether the `layer` slice reproduced
300223's. It is anchor-independent and should match row for row; only `acc_floor` should shift,
because the floor is measured at {first, trough, last} and the trough moved one layer. A mismatch
there is a finding, not noise to smooth over.

---

## Both new-model E10 probes landed — pushed for the laptop read-out (2026-09-02)

The 36 h resubmissions finished with room to spare: **300223** (Qwen3-8B) wrote its 266-row CSV at
02:40 after 7.7 h, and **300224** (R1-Distill) its 226-row CSV at 07:01 after 12.0 h, both `rc=0`.
The `WARN: HF results sync failed` line in each is the expected air-gapped-node failure, not a fault.
Both CSVs and the final job logs (renamed from the `_INFLIGHT` snapshots, `.out` only, matching the
E3 pattern) are committed and pushed with this entry, so a session without cluster access can pull
`origin/shaanil` and read them out. Note the R1-Distill wall time: layer 27 alone took 2.4 h on a
job whose 26 earlier layers averaged four minutes, and Qwen3-8B's layer 35 likewise took 1.3 h — the
last layer measures its permutation floor rather than inheriting it, and that floor is the slow part.

Two caveats travel with the Qwen3-8B file. Its `trough_layer` column says **20**, the anchor it was
launched with from the stale headline CSV; the honest current-cache trough is L21 (see the 2026-09-01
entry below), and because the probe sweeps every layer the fix is to read L21 from the same file, not
to re-run. And the file has 266 rows against R1-Distill's 226 because it has 36 layers to 28, not
because it ran more arms.

The headline rows are enough to say the two models do not agree, and the read-out should start
there. At the trough, rank 10, λ=1, the *frozen* probe under `alg1` scores **0.112** on Qwen3-8B
(floor 0.089) and **0.946** on R1-Distill (floor 0.090); under `diffpca` it is 0.371 against 0.926;
`pooled` is 0.336 against 0.992; `random` is at ceiling on both, and the *retrained* probe recovers
1.000 everywhere. So on Qwen3-8B the projection takes the frozen probe to chance — language identity
is displaced out of the subspace the probe learned, and a retrained probe finds it again, the same
"displaced, not erased" shape Qwen2.5-7B showed on 2026-08-31 but far stronger. On R1-Distill a
rank-10 projection at L16 barely moves the frozen probe at all, and the gap only opens past L20 (to
+0.24 at L23) before closing again to +0.007 at L27. That is the same split PART C found in the
en/zh pivot gaps, with the sign reversed — the model that *replicated* the pivot reading is the one
whose language subspace the probe cannot see — and whether that is a rank-10 story or a real
difference in where R1-Distill keeps language is the question for the laptop session. No
interpretation beyond that was attempted here.

## Peak GPU memory, finally measured — 72–76% of an L40S, not the predicted ~16 GB (2026-09-01)

The question is answered, and the answer is **not** the comfortable one. Peak usage for a 7B/8B
extraction is **31.99 GiB (R1-Distill) and 33.88 GiB (Qwen3-8B) of a 44.40 GiB L40S — 72% and 76% of
the card**. The standing prediction was ~16 GB against 48 GB, i.e. roughly a third of the card. It is
low by **more than a factor of two**, and the headroom is 10.5–12.4 GiB rather than the ~30 GiB the
prediction implied.

```
$ sbatch scripts/prajna/measure_gpu_peak.sbatch <model>      # 300235, 300237 — l40/l40, 1 GPU

--- Qwen/Qwen3-8B (300235, COMPLETED 0:0, 4m26s) ---
card: NVIDIA L40S  44.40 GiB total
after weight load: allocated 15.26 GiB, reserved 15.26 GiB
corpus: 82500 prompts over 11 langs | longest 5545 tok (te), median of selection 1385 tok
ran 256 worst-case prompts at bs=128
PEAK GPU: allocated 21.30 GiB, reserved 33.88 GiB of 44.40 GiB (76.3% of card), headroom 10.52 GiB
  of which weights ~15.26 GiB, transient ~18.62 GiB
peak GPU memory (nvidia-smi, 35211 MiB of 46068 MiB) = 76% of card

--- deepseek-ai/DeepSeek-R1-Distill-Qwen-7B (300237, COMPLETED 0:0, 3m20s) ---
card: NVIDIA L40S  44.40 GiB total
after weight load: allocated 14.19 GiB, reserved 14.19 GiB
corpus: 82500 prompts over 11 langs | longest 5538 tok (te), median of selection 1378 tok
ran 256 worst-case prompts at bs=128
PEAK GPU: allocated 18.81 GiB, reserved 31.99 GiB of 44.40 GiB (72.0% of card), headroom 12.41 GiB
  of which weights ~14.19 GiB, transient ~17.80 GiB
peak GPU memory (nvidia-smi, 33275 MiB of 46068 MiB) = 72% of card
```

**The two instruments agree, which is why these numbers can be trusted.** Torch's
`max_memory_reserved` and the independent `nvidia-smi` sampler are separate mechanisms — one counts
the caching allocator, the other asks the driver — and they differ by **527 MiB (Qwen3-8B) and
522 MiB (R1-Distill)**. That is the CUDA context, which torch cannot see, and it is the size the
context is expected to be. Two independent measurements landing half a gigabyte apart, in the
direction predicted and by the predicted amount, is a much stronger result than either alone.

**Read `reserved`, not `allocated`.** Live tensor bytes peak at only 21.30 / 18.81 GiB, but the
allocator holds 33.88 / 31.99 GiB from the driver, and it is the reserved figure that has to fit on
the card. The ~13 GiB gap is caching and fragmentation across wildly uneven batch shapes. Quoting
`allocated` here would understate the requirement by 40% and is probably how the ~16 GB estimate
arose in the first place.

**Where the transient comes from.** It is ~18 GiB, larger than the weights, because extraction runs
`output_hidden_states=True` — every one of 36 layers' hidden states is materialised for the batch,
and `torch.stack(hs[1:])` builds the full `(L, B, S, d)` tensor before slicing to the last token.
The longest prompt in the corpus is **5545 tokens, in `te`**, which exceeds the 4096
`max_batch_tokens` cap and therefore gets a batch to itself — the worst case is a single very long
Telugu prompt, not a full batch of short ones. This is the same over-long-`te`-prompt population
behind Corrections #4 in `CLAUDE.md`, showing up again in a different guise.

### What this means for routing around `dgx`

**It still works, but the margin is 24%, not 65%, and that changes the advice.**

- **An L40S is enough for 7B/8B at `batch_size=128`, and is the right card.** Note the irony: a
  **40 GB A100 would be *tighter* than the 46 GB L40S**, and at 33.88 GiB reserved a 40 GB card
  leaves only ~6 GiB. Routing this work to `l40` is not a compromise forced by the `dgx` QOS
  ceiling — for extraction it is the better hardware.
- **Do not raise `batch_size` or `max_batch_tokens` on this path.** The 24% margin is the whole
  safety budget, and the peak is driven by the long-prompt tail rather than by the batch count, so
  the usual "we have headroom, raise the batch" reasoning does not apply.
- **Do not assume a larger model fits.** Weights scale roughly linearly (14.19 GiB at 7B, 15.26 GiB
  at 8B) while the transient is set by depth x width x sequence length. A 14B model would exceed a
  46 GB L40S at these settings. Anything above 8B needs this measured, not extrapolated — which is
  now a four-minute job rather than an open question.

### Why the number did not exist until today

Not because nobody looked. **The instrumentation was MPS-only.** `src/extract.py`'s `_mps_mem_gb`
and `_mps_empty_cache` were written on the Mac this project started on; on CUDA `_mps_mem_gb`
returns `(nan, nan)`, so the per-batch `profile` line rendered `mps_live=  nan` and told nobody
anything. `sacct`'s `MaxRSS` is host RAM. Both sbatch wrappers ran
`nvidia-smi --query-gpu=name,memory.total` — the card's *capacity*, never its usage. So every
component that looked like instrumentation silently degraded to nothing the moment the work moved
off a laptop, and the failure was invisible because NaN prints without complaint.

Fixed in `b3a57b9`: device-generic `_dev_mem_gb` / `_dev_reset_peak_mem` / `_dev_peak_mem_gb`
alongside the MPS originals, a CUDA branch in the profile timer's synchronise, and a peak-memory
line that `load_or_extract_acts` now prints **unconditionally** rather than behind `profile` —
on the cluster that line is the only record that survives the job. Both sbatch wrappers gained an
`nvidia-smi` sampler that reports the high-water mark in the epilogue, so the figure is banked with
the job log from now on whether or not anyone thinks to ask.

Re-running the `extract` phase could not have produced this, which is worth recording so nobody
tries: `load_or_extract_acts` returns early once the cache is on disk, and deleting a 33–46 GB cache
to force a re-extraction is expensive and unsafe while E10 probes are reading it. Hence
`scripts/measure_gpu_peak.py`, which runs **only the longest-prompt batches**. That detail is the
method, not an optimisation: the peak is set by the worst-case batch, so a random subsample would
never approach the token cap and would report a comfortable, wrong number.

---

## PART C landed on both models — and it exposed a stale Qwen3-8B cache (2026-09-01)

All three resubmitted sweeps returned `COMPLETED 0:0` (300201 in 20m35s, 300202 in 22m39s, 300203
in 31m13s), so Version A and Version B now exist for both new models. Two of the three read out
cleanly. The third did not, and what it exposed matters more than the sweep itself.

### The read-outs

| model | Version A (MATH held-out) | Version B (MGSM cross-corpus) | pivot gap A, trough → last | pivot gap B, trough → last |
|---|---|---|---|---|
| `DeepSeek-R1-Distill-Qwen-7B` | **L16** (59% depth), rho=0.4586 | **L17** (63% depth), rho=0.2397 | **+0.2033 → +0.0530** | **+0.1616 → +0.0000** |
| `Qwen3-8B` | L1 (3% depth), rho=0.5431 ⚠ | **L21** (60% depth), rho=0.4481 | +0.0513 → −0.0099 | +0.0422 → −0.0587 |

**R1-Distill replicates the campaign's core reading, and cross-corpus.** The trough sits mid-band in
both protocols and the two agree to a single layer (16 vs 17) despite Version B never letting the
subspace see MATH at evaluation time. The pivot test is the cleaner result: the `en`/`zh` advantage
is **+0.2033** at the Version-A trough and **+0.1616** at the Version-B trough, and it decays to
**+0.0530** and **exactly +0.0000** at the last layer. A gap that is large in the mid-band and
identically zero at the output layer is the shape the test was designed to detect, and getting it on
a reasoning-distilled model — trained on long English chains of thought, i.e. the model most likely
to pivot through English — is an independent replication rather than a restatement.

**Qwen3-8B does not replicate the pivot reading.** Its gaps are small at the trough (+0.05, +0.04)
and *negative* at the last layer (−0.01, −0.06), i.e. `en`/`zh` pairs are slightly *worse* than the
rest by the output. On the pivot question Qwen3-8B is a genuine negative, and the paper should say so
rather than average it away: the mechanism that is loud on Qwen2.5-7B and R1-Distill is absent here.

### The Version-A trough for Qwen3-8B is layer 1 — and chasing that down found a stale artifact

A trough at 3% depth is not a trough, and the sweep's own gate says to stop and compare against the
committed headline CSV before believing anything. Doing that comparison is what found the real
problem. Against the committed `E3_headline_by_layer_Qwen3-8B_n7500.csv`, the fresh Version-A sweep
disagrees by a **mean of 0.127 and a max of 0.309**, and the disagreement is not noise — it is
**monotone in depth**, near zero at L0–L3 and growing steadily to +0.31 by L35.

The control settles what that means. Running the identical comparison on Qwen2.5-7B, the sweep
reproduces its committed headline to **1e-4 on every one of 28 layers** (trough L18, rho 0.4311 vs
0.4312). The sweep code is not the problem.

```
### Qwen3-8B            headline trough: L20 rho=0.4963 | sweep trough: L1 rho=0.5431
  mean |diff| = 0.1271   max |diff| = 0.3085
  L0 +0.0117   L3 +0.0144   L6 -0.0751   L18 +0.0993   L20 +0.1037   L27 +0.2430   L35 +0.3085

### Qwen2.5-7B-Instruct headline trough: L18 rho=0.4311 | sweep trough: L18 rho=0.4312
  mean |diff| = 0.0001   max |diff| = 0.0001
```

The cause is in the git history, and the commit message spells out the mechanism:

```
0c3ea45  2026-07-12 12:22:25 +0000  Fix extraction template: route through build_chat_inputs (enable_thinking=False)

    Extraction had its own inline apply_chat_template lacking enable_thinking=False,
    so Qwen3 caches were captured at the thinking-ON generation boundary (assistant\n)
    while eval used thinking-OFF (</think>). Reroute extract_last_token_per_layer
    through corpus.build_chat_inputs for train/test template consistency. No-op for Qwen2.5.
```

The committed Qwen3-8B trough JSON records `"created": "2026-07-12T05:12:52+00:00"` — **seven hours
before that fix landed**. So the committed Qwen3-8B headline CSV was derived from a *pre-fix* cache,
captured at the thinking-ON boundary, while the cache extracted on 2026-09-01 is post-fix. They are
not measurements of the same quantity. "No-op for Qwen2.5" is exactly why the 7B control agrees to
1e-4 and Qwen3-8B does not: the fix changes Qwen3 and nothing else.

**What this invalidates, and what it does not.** The stale artifact is
`results/E3/Qwen3-8B/E3_headline_by_layer_Qwen3-8B_n7500.csv` and anything derived from it —
including `results/shared/trough_Qwen3-8B.json`, whose L20 is therefore *provenance-wrong* even
though it is nearly right by luck. It does **not** invalidate the new caches, the new sweeps, or any
Qwen2.5 number. And the mid-band structure survives: Version A still has a local minimum at L21
(0.5916) and Version B's global minimum is **L21** (0.4481), so the honest current-cache trough for
Qwen3-8B is **L21**, one layer from the stale L20.

That one-layer offset is why **E10 probe 300223 was left running rather than cancelled**: it is
anchored at L20, the probe sweeps all 36 layers anyway, and re-running it to move the anchor one
layer would cost 20+ hours to buy nothing. Its `trough` label needs a footnote, not a re-run.

**The layer-1 result is also a warning about `extract_trough.py`.** It takes a global argmin over the
rank sweep, and on this model the global argmin is an early-layer edge artifact rather than the
language subspace the campaign is about. Had R1-Distill's Version A landed the same way, C4 would
have silently seeded a layer-1 trough and E10 would have measured the wrong band. The rule wants a
mid-band restriction (or at least an explicit guard against the first and last few layers). **Not
changed here** — it is a scientific convention, not a bug fix, and it belongs to the user.

### Open questions this leaves — for the user, not for a session to decide

1. **Regenerate the Qwen3-8B headline CSV from the post-fix cache?** The data already exists in
   `E3_rank_sweep_math_Qwen3-8B_n7500.csv`; nothing needs recomputing. Until it is regenerated, the
   committed headline is pre-`enable_thinking` and should not be quoted.
2. **Are other Qwen3-8B artifacts pre-fix too?** `results/E5/Qwen3-8B/` dates to the same era and
   was not audited here.
3. **Should `extract_trough.py` restrict to a mid-band?** See above.

---

## An administrative cancellation at 16:49 wiped PART C mid-flight — what survived, and the resubmit (2026-09-01)

PART C went out at 15:03 and was **not** allowed to finish. Three of its seven steps completed
normally; the rest were destroyed at 16:49 by something outside this project entirely. The
accounting record is unambiguous about what happened and about whose fault it was not, so it is
worth stating precisely before anything else: at **2026-09-01T16:49:01**, to the second, two
long-running jobs belonging to other work on this account (`pol_FSQ1000_s44`, 299306, on `dgx`;
`rmimic-mt3-policy`, 299505, on `a40`) went `NODE_FAIL`, and our three still-live E3/E10 jobs were
**requeued with a fresh `Submit` stamp of that same second** — which is why their `Submit` times in
the block below are *later* than the timestamps in their own logs, and why `Elapsed` reads
`00:00:00` for jobs that demonstrably ran for twenty minutes. Two to three minutes later, at
16:51:11 and 16:52:40, uid 0 cancelled every pending job in the account — ours and unrelated ones
alike, `FedProx_AGCL` (296631) among them. `CANCELLED by 0` is the accounting database's way of
recording an administrative `scancel`. It is not an OOM, not a non-zero exit, and not a code error:
all three killed logs simply stop in the middle of a progress line, with no traceback and no
`rc=` epilogue. By the brief's own test this is the textbook transient failure, so every killed
step was resubmitted unchanged; see the resubmit table below.

**The raw record**, since the requeue makes the `sacct` columns misleading if quoted second-hand:

```
$ sacct -j 300106,300107,300108,300109,300120,300123,300125 -X --format=JobID,Partition,QOS,State,ExitCode,Elapsed,Submit,Start,End,NodeList
   JobID Partit  QOS                State ExitCo   Elapsed               Submit                Start                  End  NodeList
-------- ------ ---- -------------------- ------ --------- -------------------- -------------------- -------------------- ---------
  300106    l40  l40            COMPLETED    0:0  00:05:57  2026-09-01T15:03:24  2026-09-01T15:03:42  2026-09-01T15:09:39  cn44-l40
  300107    l40  l40            COMPLETED    0:0  00:05:15  2026-09-01T15:03:24  2026-09-01T15:05:42  2026-09-01T15:10:57  cn45-l40
  300108    a40  a40            COMPLETED    0:0  00:14:44  2026-09-01T15:03:36  2026-09-01T15:03:36  2026-09-01T15:18:20  cn39-a40
  300123    a40  a40       CANCELLED by 0    0:0  00:00:00  2026-09-01T15:10:58                 None  2026-09-01T16:52:40 None ass+
  300109    a40  a40       CANCELLED by 0    0:0  00:00:00  2026-09-01T16:49:01                 None  2026-09-01T16:52:40 None ass+
  300120    a40  a40       CANCELLED by 0    0:0  00:00:00  2026-09-01T16:49:01                 None  2026-09-01T16:52:40 None ass+
  300125    l40  l40       CANCELLED by 0    0:0  00:00:00  2026-09-01T16:49:01                 None  2026-09-01T16:51:11 None ass+

$ sacct -j 300106,300107,300108 --format=JobID,MaxRSS | grep batch
  300106.batch   1885992K
  300107.batch   2495100K
  300108.batch  54209076K

$ du -hL data/activations/{acts,mgsm_acts}_*.pt   (both new models)
31G     data/activations/acts_DeepSeek-R1-Distill-Qwen-7B_n7500_stratified-s0.pt
46G     data/activations/acts_Qwen3-8B_n7500_stratified-s0.pt
1.1G    data/activations/mgsm_acts_DeepSeek-R1-Distill-Qwen-7B_nshot0.pt
1.6G    data/activations/mgsm_acts_Qwen3-8B_nshot0.pt

$ ls -la data/activations/*.pt   (symlink check)
-rw-r--r-- 1 33116165899 Sep  1 09:25 acts_DeepSeek-R1-Distill-Qwen-7B_n7500_stratified-s0.pt
-rw-r--r-- 1 24330245187 Jul 18 16:31 acts_Qwen2.5-3B-Instruct_n7500_stratified-s0.pt
lrwxrwxrwx 1         112 Aug 24 13:28 acts_Qwen2.5-7B-Instruct_n7500_stratified-s0.pt -> ~/shaanil/LRD-mmlu/data/activations/acts_Qwen2.5-7B-Instruct_n7500_stratified-s0.pt
-rw-r--r-- 1 48660485128 Sep  1 09:29 acts_Qwen3-8B_n7500_stratified-s0.pt
-rw-r--r-- 1  1103876983 Sep  1 15:08 mgsm_acts_DeepSeek-R1-Distill-Qwen-7B_nshot0.pt
-rw-r--r-- 1  1103876783 Aug 29 20:18 mgsm_acts_Qwen2.5-7B-Instruct_nshot0.pt
-rw-r--r-- 1  1622020596 Sep  1 15:10 mgsm_acts_Qwen3-8B_nshot0.pt
```

Every row reads `Partition=l40 QOS=l40` or `Partition=a40 QOS=a40`. **Nothing in PART C touched
`dgx`**, before the cancellation or after it. Both MATH caches are still on disk at the byte counts
verified this morning and both are real local files, not symlinks — only the old Qwen2.5-7B cache
still links into `LRD-mmlu`, as it always has.

### What survived, per model

| step | model | job | outcome |
|---|---|---|---|
| C1 `mgsmacts` | R1-Distill | 300106 | **done**, `rc=0`, 5m57s on `cn44-l40` |
| C1 `mgsmacts` | Qwen3-8B | 300107 | **done**, `rc=0`, 5m15s on `cn45-l40` |
| C2 `sweep` (Version A) | R1-Distill | 300108 | **done**, `rc=0`, 14m44s on `cn39-a40` |
| C2 `sweep` (Version A) | Qwen3-8B | 300109 | killed at layer 29 of 36, ~22 min in |
| C3 `sweepmgsm` (Version B) | R1-Distill | 300120 | killed at layer 11 of 28, ~8 min in |
| C3 `sweepmgsm` (Version B) | Qwen3-8B | 300123 | never started — pending 1h42m, then cancelled |
| C4 `extract_trough` | both | — | **done this session**, on the login node |
| C5 E10 `probe` | Qwen3-8B | 300125 | killed ~2 min in, during the permutation floor |

Nothing partial was written by the three killed jobs: `sweep` and `sweepmgsm` hold their results in
memory and write one model-stamped CSV at the end, and `results/E3/Qwen3-8B/` still contains only
its August files. Neither phase resumes mid-run — the sbatch header says so explicitly — so each
killed step is a clean re-run from scratch, overwriting its own stamped artifact. Nothing was
clobbered and nothing needs repair.

The one number worth keeping from the wreckage is the **memory profile of the sweep**: 300108 peaked
at `MaxRSS 54209076K`, i.e. **51.7 GiB of host RAM** for the 28-layer / d=3584 cache. That is the
fp32 cache being held resident, so Qwen3-8B (36 layers, d=4096, a 46 GB cache) should want roughly
77 GiB. Both fit the 192 GB the sbatch requests, but the margin is smaller than the header's
generosity suggests, and a 70B-class model on this path would not fit at all.

### The R1-Distill Version A read-out — the trough is layer 16, and the pivot reading holds

300108 is the first real science on a new model since the extractions landed, and it behaves the way
the 7B did. The `alg1 r=10` trough sits at **rho=0.4586 @ layer 16**, which is **59% depth** on a
28-layer model — the same mid-band location the whole campaign has been reading, not an edge effect.
The rank ladder at that layer shows the usual saturating curve with a negligible permutation floor,
so the subspace is real and not a dimension-counting artifact:

```
diffpca at the trough layer (16) — how much each rank buys:
   rank      rho    floor   excess
      1   0.1879   0.0002   0.1877
      2   0.2821   0.0005   0.2816
      3   0.3373   0.0007   0.3366
      5   0.3942   0.0012   0.3930
     10   0.4936   0.0023   0.4913
     20   0.5755   0.0048   0.5707
     50   0.6632   0.0127   0.6505
    100   0.7249   0.0263   0.6987

pivot test at the trough (alg1 r=10, layer 16) — pivots=en,zh:
  layer  pivot-pairs  other-pairs      gap  n_piv
     16       0.5917       0.3883  +0.2033     19
     27       0.9320       0.8790  +0.0530     19
  a gap that is large at the trough and small at the last layer supports the pivot reading; a flat gap does not. Per-language detail is in the side file.
```

That is the shape the test was built to detect: a **+0.2033** pivot gap at the trough collapsing to
**+0.0530** at the last layer. On a reasoning-distilled model, trained on long English chains of
thought, an `en`/`zh` pivot advantage that is concentrated in the mid-band and gone by the output
layer is a genuinely independent replication of the pivot reading rather than a restatement of it.
The artifacts are `E3_rank_sweep_math_…` (952 rows) and the per-pair side file
`E3_pairrho_math_…` (52,360 rows, 55 pairs), both under `results/E3/DeepSeek-R1-Distill-Qwen-7B/`.

### Both trough JSONs now exist, and the fallback path worked exactly as predicted

E10 exits 3 without `results/shared/trough_<tag>.json`, so this was the real gate on C5. Both are now
seeded, by the two different routes the brief anticipated:

```
[extract_trough] DeepSeek-R1-Distill-Qwen-7B: trough layer 16 (rho=0.4586, n=7500, rank 10) from E3_rank_sweep_math_DeepSeek-R1-Distill-Qwen-7B_n7500.csv -> results/shared/trough_DeepSeek-R1-Distill-Qwen-7B.json
```

R1-Distill has no headline CSV, so it fell back to the Version-A rank sweep 300108 had just
produced — which is precisely why the brief ordered C4 behind C2 — and the layer it resolves,
**16**, is the same one the sweep printed, with `"rank": 10` recorded to mark the fallback provenance.
Qwen3-8B resolved the ordinary way, from its committed headline CSV, to **layer 20** at
`rho_min=0.4963`; its JSON is modified in the tree only because the rewrite added the now-standard
`"rank": null` field and a fresh timestamp. **The layer did not move**, so nothing downstream of the
old file is invalidated.

### The MGSM caches are sound

Both `mgsmacts` jobs wrote their cache and passed the massive-activation guard with a wide margin —
worst layer 27 at 127x for R1-Distill, worst layer 5 at 152x for Qwen3-8B, against the 1000x
threshold. The shapes printed per language are `(250, 28, 3584)` and `(250, 36, 4096)`, which are the
layer counts and widths the MATH caches already agreed on. At 1.1 GB and 1.6 GB these are trivial
next to the MATH caches, and both jobs ran in **under six minutes on an L40S**, which retires any
worry that Version B needed A100s: the sbatch header comment still claims `mgsmacts` "needs the dgx
partition/QOS for an A100", and that claim is now **wrong by measurement** — it is a six-minute L40S
job. Worth correcting in the header the next time that file is touched.

### The resubmit — five jobs, all `a40`/`l40`, none on `dgx`

Every killed step was resubmitted unchanged, and the two remaining C5 probes went out with them,
since both models now have a trough JSON and both caches verify real by `du -hL`:

| # | phase | model | job | partition/QOS | limit | state |
|---|---|---|---|---|---|---|
| C2 | `sweep` (Version A) | Qwen3-8B | **300201** | `a40` / `a40` | 06:00:00 | RUNNING, `cn21-a40` |
| C3 | `sweepmgsm` (Version B) | R1-Distill | **300202** | `a40` / `a40` | 06:00:00 | RUNNING, `cn22-a40` |
| C3 | `sweepmgsm` (Version B) | Qwen3-8B | **300203** | `a40` / `a40` | 06:00:00 | RUNNING, `cn22-a40` |
| C5 | E10 `probe` | Qwen3-8B | **300204** | `l40` / `l40` | 24:00:00 | RUNNING, `cn43-l40` |
| C5 | E10 `probe` | R1-Distill | **300205** | `l40` / `l40` | 24:00:00 | RUNNING, `cn43-l40` |

All five were dispatched within ninety seconds of submission — the cluster came back healthy
(15 idle `a40`, 2 idle `l40`) and the account's queue was empty. The three sweeps take the
`e3_prajna.sbatch` header defaults, which is where their `a40` comes from; the two probes take the
`e10_prajna.sbatch` defaults, which are already `l40`/`l40`. No flag in any of the five names `dgx`.

From the killed jobs' own pacing the sweeps should be short: 300109 was averaging **41 s/layer** over
36 layers and 300120 **37 s/layer** over 28, so 300201 and 300203 should land in roughly 25–35 minutes
and 300202 in about 20, all far inside the 6 h limit.

**The E10 probe for Qwen3-8B is the one job at genuine walltime risk, and it deserves a warning.**
The committed 7B probe (298249) took **17h24m** for **99 arm cells over 28 layers** at d=3584. Qwen3-8B
is **115 arm cells over 36 layers** at d=4096 — about 1.16x the cells and 1.14x the width, so a naive
scaling puts it near **23 hours against a 24 h limit**. It may well finish; it may equally be killed
at 99% with nothing written, because the probe does not checkpoint. If 300204 dies on `TIMEOUT`, that
is not a transient to be blindly resubmitted at the same limit — it needs either a longer walltime
(the `l40` partition caps at 2 days, so `--time=40:00:00` is available and is the obvious fix) or
checkpointing. R1-Distill's probe, 300205, is the same shape as the 7B (28 layers, d=3584) and should
land near 17–18 h with comfortable margin.

### Peak GPU memory is still unmeasured — and the chain has now run out of GPU work

The route-around-`dgx` question the user wants settled is **still open, and got harder today**. The
previous session identified the fix — sample `nvidia-smi --query-gpu=memory.used` via
`srun --jobid=<id> --overlap` while a GPU job runs — and did fire those samples against 299864/299865
and 300106/300107 (they appear in `sacct` as `nvidia-smi` job steps). But their output went to that
session's terminal and was never written to a file, so **it is lost**, and this session cannot recover
it: `mgsmacts` was the **last GPU work in the entire PART C chain**. The three sweeps and the two E10
probes are all CPU-only. There is nothing left running with a GPU to sample.

So the honest bound is unchanged from this morning and cannot be tightened without new work: both
`extract` jobs and both `mgsmacts` jobs completed without OOM on a 46,068 MiB L40S, which bounds peak
usage below ~45 GiB and says nothing more. The ~16 GB prediction remains untested. The permanent fix
is a one-line instrumentation change rather than another job — have `src/extract.py` print
`torch.cuda.max_memory_allocated()` at the end of the phase, or background a sampling loop inside
`e9_prajna.sbatch` so the number lands in the job log where it can be banked. **That is a code change,
which is outside what this session was authorized to do**, so it is recorded here rather than done.
It costs nothing and should be folded into the next touch of either file.

### Queue, headroom, and what this session did beyond the brief

At the time of writing our five jobs are the account's entire `squeue`: three on `a40` and two on
`l40`, nothing on `dgx`. That puts us **exactly at the `a40` ceiling** (`MaxJobsPU=3`, `MaxSubmitPU=6`)
and at 2 of 4 running on `l40`. Anything further on `a40` will pend until a sweep finishes, which is
fine given they are half-hour jobs, but it means the `a40` QOS is the constraint to watch for the rest
of the evening. `dgx` sits at 5 mixed and 4 idle nodes; the brief says stay off it and this session
stayed off it entirely.

**Beyond the brief, this session did nothing to the science.** No sweeps or probes beyond the five
resubmissions the brief authorizes, no `mgsmacts` re-run, no `dgx`, no retuned batch size, no code
changes. `extract_trough.py` for R1-Distill was run on the login node — it is PART C step 4, it reads
one CSV and writes a 300-byte JSON, and it is the same class of work as the prefetch and sync the
login node is sanctioned for. The six job logs from 300106–300125 were banked under
`results/E3/<tag>/logs/` and `results/E10/Qwen3-8B/logs/` following the pattern PART A step 3
specifies, with `_CANCELLED` in the filename for the three that were killed, since
`hf_sync_results.py` globs `results/` and never sees `slurm_logs/`.

---

## Both extractions landed — and the whole thing took 25 minutes (2026-09-01)

The overnight brief is **complete on both models**. 299864 (R1-Distill) and 299865 (Qwen3-8B) both
returned `COMPLETED / ExitCode 0:0` on `cn45-l40`, and both caches are on disk at exactly the
predicted byte count. The 8 h walltime that bought us into backfill turned out to be more than an
order of magnitude more than the phase needed: **21m28s and 24m45s**. That is the number to carry
forward — a 7B/8B `extract` at n=7500 over 11 languages is a *sub-half-hour* job on an L40S, not a
multi-hour one, and every future `extract` should be submitted at `--time=02:00:00` or so, which
makes it eligible for essentially any backfill window this partition ever opens.

**The raw record**, since it settles the l40-not-dgx question, the exit status and the sizes in one
place:

```
$ sacct -j 299864,299865 -X --format=JobID,JobName,Partition,QOS,State,ExitCode,Elapsed,NodeList,Submit,End
     JobID    JobName  Partition    QOS        State ExitCode    Elapsed   NodeList               Submit                  End
---------- ---------- ---------- ------ ------------ -------- ---------- ---------- -------------------- --------------------
    299864     lrd-e9        l40    l40    COMPLETED      0:0   00:21:28   cn45-l40  2026-09-01T09:04:47  2026-09-01T09:26:36
    299865     lrd-e9        l40    l40    COMPLETED      0:0   00:24:45   cn45-l40  2026-09-01T09:05:16  2026-09-01T09:30:23

$ sacct -j 299864,299865 --format=JobID,MaxRSS | grep batch
  299864.batch    37966324K
  299865.batch    56015356K

$ sacct -j 299864,299865 -X --format=JobID,SubmitLine%140
    299864 sbatch --partition=l40 --qos=l40 --gres=gpu:1 --time=08:00:00 scripts/prajna/e9_prajna.sbatch extract deepseek-ai/DeepSeek-R1-Distill-Qwen-+
    299865 sbatch --partition=l40 --qos=l40 --gres=gpu:1 --time=08:00:00 scripts/prajna/e9_prajna.sbatch extract Qwen/Qwen3-8B

$ du -hL data/activations/acts_DeepSeek-R1-Distill-Qwen-7B_n7500_stratified-s0.pt \
         data/activations/acts_Qwen3-8B_n7500_stratified-s0.pt
31G     data/activations/acts_DeepSeek-R1-Distill-Qwen-7B_n7500_stratified-s0.pt
46G     data/activations/acts_Qwen3-8B_n7500_stratified-s0.pt

$ du -bL <same two>
33116165899     data/activations/acts_DeepSeek-R1-Distill-Qwen-7B_n7500_stratified-s0.pt
48660485128     data/activations/acts_Qwen3-8B_n7500_stratified-s0.pt
```

`Partition=l40 QOS=l40` on both rows, from the accounting database rather than from anyone's
recollection: **neither job touched `dgx`.** `MaxRSS` is host RAM, not GPU — 36.2 GiB for
R1-Distill and 53.4 GiB for Qwen3-8B, against the 192 GB the sbatch requests, so the CPU-side
request is generous but not wrong (it has to hold the whole fp32 dict before `torch.save`).

**The sizes are exact, not merely close.** The prediction in the section below was
`11 x 7500 x L x d x 4` bytes plus pickle framing:

| tag | L x d | predicted | actual | excess |
|---|---|---|---|---|
| `DeepSeek-R1-Distill-Qwen-7B` | 28 x 3584 | 33,116,160,000 | 33,116,165,899 | 5,899 B |
| `Qwen3-8B` | 36 x 4096 | 48,660,480,000 | 48,660,485,128 | 5,128 B |

Both land inside 6 kB of prediction — a relative error of 2e-7, not the 1% that would have meant
trouble. The extractor confirms the shapes it wrote (`acts bn (7500, 28, 3584)` and
`acts bn (7500, 36, 4096)`, all 11 languages present in both), and each `.meta.json` sidecar carries
`n=7500` with an `indices` list of length 7500, so no language came up short and the layer counts
are the ones the config advertises. Neither file is a symlink: both are real local files in this
worktree's `data/activations/`, unlike the 7B cache which still links into `LRD-mmlu`. The
massive-activation guard passed on both (worst layer 27, 164x for R1-Distill; worst layer 35, 166x
for Qwen3-8B, against a 1000x threshold).

**Prefetch: verified again, after the fact, for both models.** `prefetch_prajna.py --model <id>
--check` exits 0 for `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B` and for `Qwen/Qwen3-8B`, each
printing `prefetch ok: corpus + MGSM(train,test)x11 + model snapshot all local`. Snapshots are 15
GiB (R1-Distill, `916b56a4…`) and 16 GiB (Qwen3-8B, `b968826d…`); a `find` for `*.incomplete` under
both model directories returns nothing. The job logs corroborate independently — both jobs printed
`prefetch ok` from the compute node under `HF_HUB_OFFLINE=1`, which is a stronger check than the
login-node one, because a compute node cannot paper over a missing file with a download.

**The peak-GPU-memory number does not exist, and that is a gap worth naming.** The user's
~16 GB-against-48 GB prediction is still untested, because nothing in the pipeline records it:
`e9_prajna.sbatch:73` runs `nvidia-smi --query-gpu=name,memory.total`, i.e. the card's *capacity*
(`NVIDIA L40S, 46068 MiB`), and never samples `memory.used`; `src/extract.py` never calls
`torch.cuda.max_memory_allocated`. `sacct`'s `MaxRSS`/`TRESUsageInMax` are host-side only — SLURM
here does not account GPU memory. So the honest statement is: **both jobs completed without OOM at
`batch_size=128` on a 46,068 MiB L40S, which bounds the peak below ~45 GiB and says nothing more.**
Do not read the silence as a small number, and do not treat the route-around-`dgx` question as
settled by it. What *is* settled by these two runs is the cheaper half of that question: the phase
fits an L40S at the batch size we use, in 25 minutes. The measurement is recoverable at zero cost on
the next GPU job — `srun --jobid=<id> --overlap nvidia-smi --query-gpu=memory.used` from the login
node while it runs — and that is being done against the `mgsmacts` jobs described below.

**Queue and headroom at the time of writing.** Nothing of ours is on `l40`; the account's own
`squeue` shows only unrelated work — `rmimic-mt3-policy` (299505, RUNNING, `a40`),
`rmimic-mt3-eval` (299506, PENDING on Dependency, `a40`), and `pol_FSQ1000_s44` (299306) plus
`FedProx_AGCL` (296631) on `dgx`. QOS ceilings are `MaxJobsPU / MaxSubmitPU` of 3/6 on `a40`,
4/5 on `l40`, 4/5 on `dgx`. So `dgx` is down to 2 running of 4 — it has drained since last night,
but the brief says stay off it and this session stayed off it. `l40` is **completely free: 4 running
and 5 submit slots**. `a40` has 1 running and 1 pending, so 2 running slots and 4 submit slots,
which is the tight one, and worth watching because taking all of it would leave `rmimic-mt3-eval`
blocked at the QOS ceiling the moment its dependency clears.

**Beyond the brief, this session did nothing to the science.** No sweeps, no `mgsmacts`, no E10, no
`dgx`, no retuned batch size, no code changes before this entry was published. PART B was a no-op by
its own terms — the prefetch was already complete and neither extraction failed, so the
"resubmit only if transient" clause never fired. The two job logs were banked to
`results/E9/<tag>/logs/e9_extract_<jobid>_<tag>.log` as the brief specified, since
`hf_sync_results.py` globs `results/` and `figs/` and never sees `slurm_logs/`.

### PART C started for both models — four jobs out, none on `dgx`

With both caches verified real (local files in this worktree, not symlinks, byte-exact), the PART C
chain was started for **both** models at once rather than one behind the other, because the two
models share no artifact and the QOS had room for it.

| # | phase | model | job | partition/QOS | limit | state at submit |
|---|---|---|---|---|---|---|
| C1 | `mgsmacts` | `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B` | **300106** | `l40` / `l40`, 1 GPU | 04:00:00 | PENDING (Priority) |
| C1 | `mgsmacts` | `Qwen/Qwen3-8B` | **300107** | `l40` / `l40`, 1 GPU | 04:00:00 | PENDING (Priority) |
| C2 | `sweep` (Version A) | `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B` | **300108** | `a40` / `a40`, no GPU | 06:00:00 | RUNNING, `cn39-a40` |
| C2 | `sweep` (Version A) | `Qwen/Qwen3-8B` | **300109** | `a40` / `a40`, no GPU | 06:00:00 | RUNNING, `cn36-a40` |

The two `sweep` jobs were dispatched **within five seconds** of submission — they are CPU-only
linear algebra over an existing cache and take the `e3_prajna.sbatch` header defaults, which is
where the `a40` in that column comes from rather than any flag. That fills the account's `a40`
running slots (3 of 3, counting `rmimic-mt3-policy`), which is worth knowing but not a problem:
`rmimic-mt3-eval` is held on a dependency behind a job with two and a half days left, and the sweeps
are 15–40 minute work. The two `mgsmacts` jobs went out with the GPU flags on the command line, to
`l40` and not `dgx` — the brief's hard constraint, and the same route the extractions took.

C2 was **not** made to wait for C1. They are independent: Version A fits and evaluates inside the
MATH cache, while `mgsmacts` builds the separate MGSM cache that only Version B (`sweepmgsm`, C3)
consumes. Running them concurrently costs nothing and shortens the chain by one queue wait.

Steps C3 (`sweepmgsm`), C4 (`extract_trough.py`) and C5 (the E10 `probe`) are held behind these,
and for the reason the brief gives: R1-Distill has no headline CSV, so `extract_trough.py` must fall
back to its Version-A rank sweep, which is exactly what 300108 is producing.

**Taking the GPU-memory measurement this time.** Since nothing in the pipeline records peak GPU
memory (see above), a read-only sampler was started on the login node against 300106/300107:
`srun --jobid=<id> --overlap nvidia-smi --query-gpu=index,memory.used,memory.total` every 20
seconds for as long as either job is RUNNING. It changes nothing about the jobs and costs nothing;
it is the same mechanism that leaves the stray `nvidia-smi` job steps visible in `sacct`. The number
it returns is `mgsmacts` at 0-shot over MGSM, not `extract` at `batch_size=128` over MATH, so it is
a *lower* bound on the extraction peak rather than the number itself — but it is a real measurement
on the real card, and it is the first one this line of work has.

## The two new-model extractions — prefetched, queued, not started (2026-09-01)

The overnight brief was: prefetch `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B`, then submit two E9
`extract` jobs on `l40`. **Both halves happened, and neither extraction has run.** The prefetch is
complete and verified for both models; the two jobs were submitted to `l40` (not `dgx`) at
23:19 and 23:24 last night and have sat `PENDING (Priority)` ever since — about nine hours as of
this entry, with no node ever assigned. Nothing downstream of them has been attempted, because
everything downstream needs a cache that does not exist yet.

**Prefetch — done, both models, no partials.** `prefetch_prajna.py --model <id> --check` exits 0
for both, reporting "corpus + MGSM(train,test)x11 + model snapshot all local". R1-Distill's
snapshot is 15 GiB (two safetensors shards, 8.61 GB + 6.62 GB, written 2026-08-31 23:03–23:09),
Qwen3-8B's is 16 GiB and predates last night. A `find` for `*.incomplete` under both model
directories returns nothing, so neither download was truncated. `/home` has 567 TB free and the
user has no Lustre quota, so the ~82 GB the two caches will want is not a constraint.

**The two jobs — right partition, right QOS, right models, wrong luck.** Raw `sacct`, which also
carries the submit line and so settles the l40-not-dgx question at source:

```
JobID          JobName    Partition   QOS     State    ExitCode  Elapsed   NodeList        MaxRSS  Submit               SubmitLine
299653         lrd-e9     l40         l40     PENDING  0:0       00:00:00  None assigned           2026-08-31T23:19:38  sbatch --partition=l40 --qos=l40 --gres=gpu:1 --time=24:00:00 scripts/prajna/e9_prajna.sbatch extract deepseek-ai/DeepSeek-R1-Distill-Qwen-7B
299658         lrd-e9     l40         l40     PENDING  0:0       00:00:00  None assigned           2026-08-31T23:24:31  sbatch --partition=l40 --qos=l40 --gres=gpu:1 --time=24:00:00 scripts/prajna/e9_prajna.sbatch extract Qwen/Qwen3-8B
```

`scontrol` agrees: `Partition=l40 QOS=l40`, `Reason=Priority`, `RunTime=00:00:00`, `NodeList=`
empty, `StartTime=Unknown`. The sbatch's own `#SBATCH --partition=dgx --qos=dgx` defaults were
overridden on the command line, which is the thing to confirm and it is confirmed. `MaxRSS` is
blank because no step ever ran. **There is therefore no peak-GPU-memory number this session**, and
that is the one measurement the whole route-around-dgx question hangs on — the ~16 GB-against-48 GB
prediction remains untested. Do not read the absence as a small number.

**Why they are pending, which is not a QOS problem.** The `l40` QOS allows 4 running / 5 submitted
per user and these are the only two `l40` jobs on the account, so the QOS ceiling is not biting;
`Reason=Priority` is literal. The jobs sit 11th and 12th of thirteen pending `l40` jobs, at
priority 2621 and 2620 against 10997 at the head of the queue — the account's fair-share is spent,
largely by the unrelated `pol_*` / `fedGA` / `rmimic` / `FedProx` work that has been running on
`dgx`, `a40` and `l40` continuously for days. Meanwhile `l40` does have idle silicon: `cn40-l40`
and `cn42-l40` are `down*` (16 GPUs offline), and of the rest `cn45-l40` has 2 free GPUs with 32
idle CPUs and 379 GB free memory — enough for this job, which wants 1 GPU, 16 CPUs and 192 GB.

The reason backfill is not placing us on it is the **24 h walltime**. The head-of-queue job 299583
holds a resource reservation with `StartTime=2026-09-01T10:08:42` for a 2-day 4-GPU allocation, and
four more 3-GPU jobs queue behind it; a 24 h job started now cannot finish before that reservation
opens, so it is ineligible for every backfill window on the partition. A materially shorter
`--time` would very likely start almost immediately. **That is the decision this session cannot
take** — see the question at the end.

**QOS headroom right now, for the record.** `dgx` is `MaxJobsPU=4 / MaxSubmitPU=5` and the account
is at 4 running + 1 pending — completely full, which is exactly why this line of work moved to
`l40` in the first place. `a40` is `MaxJobsPU=3 / MaxSubmitPU=6` with 1 running + 1 pending, so two
running slots free. `l40` is `MaxJobsPU=4 / MaxSubmitPU=5` with 2 pending and nothing running, so
two running slots and three submit slots free. (A stale `sacct` row for job 110216 `Ours_Nova`
claims to be RUNNING on `l40` since April; `squeue -j 110216` returns "Invalid job id", so it is an
accounting ghost and consumes nothing.)

**The size predictions are right, and they can be checked without running anything.** The extractor
stores, per language, an fp32 `(n, layers, d)` tensor with the embedding layer dropped
(`torch.stack(hs[1:], …)` in `src/extract.py:211`), so the payload is exactly
`11 langs x 7500 x num_hidden_layers x hidden_size x 4 bytes`. That formula reproduces the existing
Qwen2.5-7B cache to five significant figures — predicted 33,116,160,000 bytes against an actual
33,116,165,187 on disk, the 5,187-byte excess being pickle framing:

```
$ du -hL data/activations/acts_Qwen2.5-7B-Instruct_n7500_stratified-s0.pt
31G     data/activations/acts_Qwen2.5-7B-Instruct_n7500_stratified-s0.pt
$ stat -Lc "%s bytes  %n" data/activations/acts_Qwen2.5-7B-Instruct_n7500_stratified-s0.pt
33116165187 bytes  data/activations/acts_Qwen2.5-7B-Instruct_n7500_stratified-s0.pt

Qwen2.5-7B-Instruct              L= 28 d= 3584  33,116,160,000 bytes = 33.12 GB = 30.84 GiB
DeepSeek-R1-Distill-Qwen-7B      L= 28 d= 3584  33,116,160,000 bytes = 33.12 GB = 30.84 GiB
Qwen3-8B                         L= 36 d= 4096  48,660,480,000 bytes = 48.66 GB = 45.32 GiB
```

R1-Distill is architecturally *identical* to Qwen2.5-7B for this purpose — `model_type=qwen2`,
`hidden_size=3584`, `num_hidden_layers=28` — so its cache should land within a few kilobytes of the
33,116,165,187 already on disk, and `du -hL` should print `31G`. Qwen3-8B is `qwen3`, 4096 x 36, so
48.66 GB / 45.32 GiB and `du -hL` should print `46G`. **A miss of more than ~1% on either means the
stratified sample or the layer count is not what we think** — the two candidate causes being a
short language (fewer than 7500 parallel prompts survived for some `lang`) or a config whose
`num_hidden_layers` differs from the one read here. Check the `.meta.json` sidecar's `indices`
length first; it is the cheaper of the two.

**One thing to expect from R1-Distill that is not a bug.** Its chat template unconditionally emits
`<｜Assistant｜><think>\n` under `add_generation_prompt=True`, and it rejects the `enable_thinking`
kwarg, so `build_chat_inputs` falls through to the two-argument call (`src/corpus.py:136`, whose
docstring already names the R1 case). The last-token residual for R1-Distill is therefore captured
at the newline *after* `<think>`, one position further along than Qwen2.5-7B's. That is the
position the model actually generates from, so it is the defensible choice, but it is not the same
token as the existing 7B cache and any cross-model claim at the trough should say so.

**Nothing was done beyond the brief.** No sweeps, no `mgsmacts`, no E10, no HF sync, no
resubmission, nothing on `dgx`. The only writes this session are this entry and the job-log
directories described next. PART B was a no-op by its own terms: the prefetch was already complete,
and the two extractions are queued rather than failed, so the "resubmit only if transient" clause
does not fire. PART C is blocked on both models — `data/activations/` holds only the 3B cache
(24 GB, local) and the 7B cache (a symlink into `LRD-mmlu`, 33.1 GB, real) plus the 7B MGSM
activations, and neither new model has a cache to check.

**Job logs: there are none to bank.** `slurm_logs/lrd-e9-299653.{out,err}` and `-299658.{out,err}`
do not exist, because sbatch only creates them when the job starts. `results/E9/<tag>/logs/` has
been created for both tags with a `.gitkeep`, so the copy is a one-liner the moment they run:

(299653/299658 were later cancelled and resubmitted as **299864**/**299865** — see the closing
subsection; those are the job ids whose logs will actually exist.)

**Publishing, so the next session does not have to re-derive any of this.** The state above was
committed and pushed to `origin/shaanil` before anything else was attempted, which turned up a
divergence: a laptop session had pushed the E9 read-out (`6286d77`) after this session's opening
`git pull` reported "Already up to date", so this entry sits rebased on top of it. The
`results/E10/…/E10_probe_erasure_*.csv` file the pull was expected to trip over was already tracked
and clean — no deletion was needed. `hf_sync_results.py --tag` was then run from the login node for
both new tags against `MO-AI-Research/LRD-E7-prajna`; both uploaded, and both printed
`acts_<tag>_n7500_stratified-s0.meta.json not found yet (extract not run?) — skipping`, which is
the same fact this entry opens with, observed from the other end.

### The walltime was the whole problem — resubmitted at 8 h, both started in seconds

**Should 299653 and 299658 be cancelled and resubmitted with a shorter `--time`?** They are
ineligible for backfill at 24 h and are ranked near the bottom of the `l40` queue on fair-share, so
on the current trajectory they may not start for a long time — possibly not before the 2-day
reservation at the head of the queue clears. Dropping to, say, `--time=08:00:00` would make them
backfill candidates against the free GPUs on `cn45-l40` immediately. The cost of being wrong is a
walltime kill with a partial cache, and `extract` does **not** resume mid-phase (only `e9 grid` and
`e8 d1` shard-skip), so a kill means starting over. There is no measured precedent for how long the
extract phase takes on an L40 — no prior `extract` log exists in any worktree, and the H100-era
caches were built elsewhere — so the 24 h was a guess. But the repo had already made this judgement
once: `submit_e9.sh:42` budgets `extract` at **06:00:00**, under a comment calling its walltimes
"generous, since a kill costs a resubmit". 8 h is therefore *above* the repo's own considered
number, not a gamble below it.

**Answered, and the diagnosis was right.** With the user's explicit go-ahead, 299653 and 299658
were cancelled (`CANCELLED`, `ExitCode 0:0`, nothing written — they had never started) and
resubmitted identically except for `--time=08:00:00`:

| phase | model | old job | new job | state | node | limit | ends |
|---|---|---|---|---|---|---|---|
| `extract` | `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B` | 299653 | **299864** | RUNNING | `cn45-l40` | 08:00:00 | 2026-09-01T17:05 |
| `extract` | `Qwen/Qwen3-8B` | 299658 | **299865** | RUNNING | `cn45-l40` | 08:00:00 | 2026-09-01T17:05 |

Both were dispatched **within about thirty seconds of submission**, backfilled onto the two free
GPUs on `cn45-l40` — the same two that had been sitting idle in front of the 24 h jobs for nine
hours. So the pending was never fair-share in any deep sense and never QOS: a 24 h request simply
cannot fit in front of a 2-day reservation, and an 8 h one can. **Keep `extract` walltimes at or
below 8 h on `l40` from now on**; the partition's reservations are routinely 2 days long and the
backfill window is the only way onto it at this account's priority.

Both logs confirm the positional model argument survived `--export=NONE` — `model=deepseek-ai/DeepSeek-R1-Distill-Qwen-7B tag=DeepSeek-R1-Distill-Qwen-7B` and `model=Qwen/Qwen3-8B tag=Qwen3-8B`. One
correction to the hardware assumption while we are here: the card is an **NVIDIA L40S with 46,068
MiB**, i.e. ~45 GiB usable, not the 48 GB the ~16 GB prediction was framed against. The prediction
still has ample headroom, but the margin is 45 − 16, not 48 − 16.

Log copies, once they finish:

```
cp slurm_logs/lrd-e9-299864.out results/E9/DeepSeek-R1-Distill-Qwen-7B/logs/e9_extract_299864_DeepSeek-R1-Distill-Qwen-7B.log
cp slurm_logs/lrd-e9-299865.out results/E9/Qwen3-8B/logs/e9_extract_299865_Qwen3-8B.log
```

Once a cache lands, check it against the predicted byte count above before anything reads it, then
the PART C chain is unblocked for that model: `mgsmacts` (l40, 4 h), E3 Version A `sweep` (a40),
E3 Version B `sweepmgsm` (a40, after `mgsmacts`), `extract_trough.py` to seed the JSON E10 exits 3
without, then the E10 `probe`. Qwen3-8B should resolve to layer 20 from its existing headline CSV;
R1-Distill has no headline CSV and must fall back to the Version-A rank sweep, so its `sweep` has
to finish first.

---

## Landed, awaiting read-out

### E10 read out, and the en/zh pivot settled with a number (2026-08-31)

Three things closed this session: E10 (job 298249) got its first read-out, the E3 rank sweeps were
re-run to emit per-pair rho and the pivot test that comes with it (jobs **299139** `sweep` and
**299140** `sweepmgsm`, both `COMPLETED rc=0`, 20m24s on `cn39-a40` and 19m49s on `cn36-a40`), and
the E9 `lamgrid` clean cell that the section below is blocked on is finally in hand.

**E10 — the subspace displaces language, it does not erase it.** Full read-out with every table is
in [`E10_results.md`](E10_results.md); the headline at the trough, rank 10, λ=1, against a measured
floor of 0.0861 and clean 1.0000, is that `alg1` frozen falls to **0.3575** while `alg1` retrained
sits at **1.0000** — a gap of 0.6425, with `diffpca` at 0.5593. At λ=1 the projection zeroes the
in-subspace component exactly, so everything the retrained probe recovers is provably from outside
the subspace, and it recovers all of it. Neither arm is near the floor, so the "both at floor =
erased" branch of the design did not happen. `random` is the control that behaves: a random rank-10
projection leaves the frozen probe at exactly 1.0000, and still does at rank 100.

**But E10 does not yet license beat 3's "language-specific".** Two problems, both worth
understanding before the phrase goes in the paper. First, `pooled` fails to discriminate — it posts
a 0.6360 gap against `alg1`'s 0.6425 and tracks it across the whole rank ladder, so on this evidence
the frozen collapse is a property of removing ten structured high-variance directions rather than
ten *language* directions. **This is not the `pooled > alg1` caveat struck from the outline today,
and must not be quoted as reviving it**: that one was about E3's *rho* at n=512 and is 0/28 at
n=7500, the strike stands, and here `pooled` is duly *below* `alg1` — just by 0.0065, which is far
too small a margin for a control meant to show the language subspace does something generic
directions cannot. Part of that may be the control's own fault, since PCA over eleven translations
of the same problems will load heavily on language, making `pooled` a poor content-only foil.
Second, the probe is pinned at ceiling — clean is 1.0000 at **all 28 layers, including layer 0**,
and retrained is ≥0.9993 in all 127 of its cells. A task perfectly solvable at the embedding layer
is being solved off script identity (six of the eleven languages share no script with the others),
so "retrained recovers" is close to tautological and the whole gap rides on the frozen arm.

Also missing, and worth fixing before the run is quoted: the design asks for per-language accuracy
in as many words and **none was emitted** — no language column, no side file, no write in
`scripts/e10_probe_erasure.py`. `random` and `pooled` were run only at L18, so the L27 table has no
control. And the five folds are averaged into a point estimate with no dispersion retained. All
three are re-emissions of quantities the job already computed; none needs the 17 hours repeated.

**The pivot test — the bright cross in the E3.2 heatmap is real, and it replicates.** Both sweeps
reproduced their committed primary CSVs **byte-identically** (`git diff --stat` empty on both
`E3_rank_sweep_{math,mgsm}_*_n7500.csv`), so the protocol has not drifted and the new per-pair side
files can be trusted against the old numbers. At the trough, pairs touching `en` or `zh` are far
better captured than pairs between two other languages, and the gap closes by the last layer:

| corpus | L18 pivot | L18 other | L18 gap | L27 pivot | L27 other | L27 gap |
|---|---|---|---|---|---|---|
| math (299139) | 0.6127 | 0.3354 | **+0.2774** | 0.8486 | 0.8692 | −0.0206 |
| mgsm (299140) | 0.4548 | 0.2137 | **+0.2411** | 0.7549 | 0.8449 | −0.0900 |

That is exactly the shape the test was built to distinguish: large at the trough, gone by L27 — and
in both corpora it does not merely close but crosses slightly negative. A flat gap would have meant
the cross was something about that one layer's rendering. It is not; it is a property of the trough,
and it survives the corpus swap Version B exists to make. Per-pair detail is in
`E3_pairrho_{math,mgsm}_Qwen2.5-7B-Instruct_n7500.csv` (52,360 rows, 55 pairs each).

**E9 `lamgrid` clean at the 1024 cap is in: acc 0.6560, fidelity 0.9978** (11 languages, n=250
each, engine `vllm`; mean truncation 0.0269, nearly all of it `te` at 0.216 and `sw` at 0.056).
This unblocks the gain phrasing flagged in the `lamgrid` entry below — and it shrinks the result.
Against clean, Zhao's `alg1` (0.3, −0.3) buys **+0.0113** accuracy for −0.223 fidelity; the
no-ablation cells sit inside the 0.0074 noise floor (`alg1` (0,−0.3) at +0.0036, (0,−0.2) at
−0.0015); and the grid's accuracy maximum, `diffpca` (0.1, −0.4), is **+0.0302 — at fidelity
0.355**. The honest sentence is that the best cell in the entire grid buys three points of accuracy
by giving up two-thirds of the fidelity, and everything gentler is indistinguishable from not
intervening at all.

One custody note: `make_figs_e10.py` writes to `paper/workshop/figures/`, and `hf_sync_results.py`
covers `results/*<tag>*` and `figs/*<tag>*` but **nothing under `paper/`**. The E10 figures
therefore reach the laptop through git only, never through the HF dataset repo — unlike every CSV
above, and the same is already true of the E3 rank-curve figures committed in `e4000af`.

### E9 `lamgrid` — the asymmetric λ grid, Qwen2.5-7B ✅ job 297691

**Submitted 2026-08-29, landed 2026-08-30 02:10.** `COMPLETED`, `ExitCode 0:0`, **09:46:54** on
`cn18-dgx`, MaxRSS 2.2 GB. **539/539 shards**, 134,750 generations, engine `vllm`. All three
reductions written: `E9_lamgrid_{items,agg,dots}_Qwen2.5-7B-Instruct.csv` (the items dump is
119 MB and gitignored). The trailing `WARN: HF results sync failed` is the air-gap, not a fault.

**First-pass read — the ablation is doing nothing, and E9 could not have seen it.** Pooled over
11 languages, n=2750 per cell. The `λ_mid = 0` column is a schedule with **no mid-band ablation
at all** — only the high band fires, which with `lam < 0` *amplifies* the language component
rather than restoring an ablated one. It is unreachable from E9's uniform rescale, where
`α·(0.3, −0.3)` keeps both bands non-zero forever.

| cell | alg1 acc / fid | diffpca acc / fid |
|---|---|---|
| (0.3, −0.3) — **Zhao's** | 0.667 / 0.775 | 0.585 / 0.570 |
| (0, −0.3) — no ablation | **0.660 / 0.998** | **0.648 / 0.965** |
| (0, −0.2) — no ablation | 0.655 / 0.999 | 0.657 / 0.993 |

For `alg1`, dropping the ablation entirely costs **0.007 accuracy and buys back 0.223 fidelity**.
For `diffpca` the no-ablation cell **dominates outright** — better on both axes, +0.063 acc and
+0.395 fid. Zhao's mid-band ablation, the part Algorithm 1 exists to construct, is paying its
entire fidelity bill for nothing.

Two more shapes worth carrying:

- **A trade-off does exist, but only along the asymmetric axis E9 could not move.** At fixed
  `λ_mid`, deepening re-injection raises accuracy and drops fidelity monotonically — `diffpca`
  at `λ_mid=0.4`: 0.480@0.709 → 0.526@0.495 as `λ_high` goes −0.1 → −0.4. E9's slope of +0.080
  (axes falling *together*) was partly an artifact of only ever sampling the diagonal.
- **The substitution story in one cell.** `diffpca (0.1, −0.4)` is the grid's accuracy maximum,
  **0.686 — at fidelity 0.355.** The gain is bought by leaving the target language.

**⚠ Pending before any of this is quotable: this run's own `clean` cell.** Every comparison
above is cell-to-cell, which is safe; anything phrased as a *gain* is not, until clean at the
1024 cap is in hand. E9's 0.628 clean is at 512 and cannot be differenced against these
(Corrections #5, #7). The number is in `E9_lamgrid_dots_*.csv`; it was above the log tail read.
Also still to do: per-language cells, CIs against the 0.0074 noise floor, and the (+0.3, −0.3)
vs `e9_*_proj_r10_d100` cross-check the reducer printed (advisory at this cap — E9 ran at 512).

**Why it exists.** The completed `grid` below moved λ as a *dose ladder* — one α scaling both bands
through `dose.scale_schedule` — so the ablate:re-inject ratio is pinned at −1:1 in all 407 of its
cells. Every asymmetric schedule is therefore unreachable from it: ablate hard at mid and re-inject
gently, or either band alone, have no counterpart anywhere in E9. Zhao's selection rule sweeps the
two bands independently, so the arm we are replicating was never actually replicated. This phase
sweeps them raw: **λ_mid ∈ {0, 0.1, 0.2, 0.3, 0.4} × λ_high ∈ {0, −0.1, −0.2, −0.3, −0.4}**, on the
projection arms only, at rank 10, bands fixed at 10–19 / 20–27.

**No dose calibration on this path, deliberately.** Dose earns its keep across operators (unit-λ
edit energies differ 10–40×) and across languages. Within one operator it is just λ, and it costs
the asymmetry that is the whole point. The leace/wiener arms keep their dose-calibrated dots; only
projection is re-swept.

| | |
|---|---|
| shards | 539 = 25 cells × 2 bases (`alg1`, `diffpca`), `clean` shared, × 11 langs |
| generations | 134,750 at 250 items/lang, 8-shot, engine `vllm` |
| cap | **1024**, not the repo's 512 — see below |
| inputs | the frozen `e9_specs/{alg1,diffpca}_proj_r10.pt` from job 293923. **No cache read, no dose solve, no re-extraction.** |
| artifacts | `results/E9/Qwen2.5-7B-Instruct/E9_lamgrid_{items,agg,dots}_*.csv`, shards under `e9_lamgrid/` |
| code | `scripts/e9_lambda_grid.py`, phase `lamgrid` in `e9_prajna.sbatch` (commit `8c81b7d`) |

Three things to know when the read-out comes:

- **The (+0.3, −0.3) cell is the E9 dose-grid centre.** Same frozen edits, same bands, same λ —
  the bands are read off the spec blob's own `lam_zhao` rather than recomputed, so it is bit-
  comparable to `e9_{basis}_proj_r10_d100` and the reducer prints both side by side. **At the 1024
  cap this is advisory, not a gate**, since the E9 grid ran at 512.
- **The cap is 1024 on purpose.** At 512 clean `te` truncates 0.788 and `bn` 0.368 — confounded
  before any intervention lands, which is why those panels in Figure 3 are hollow. C3 moved to 1024
  for the same reason. The cost is the cross-check above; a readable `te` is worth more.
- **Ordering is cell-major**, so a walltime kill leaves *complete cells across all 11 languages*
  rather than a ragged edge. Anything on disk is a usable figure.

`scripts/e7_lambda_grid.py` is the same sweep on paper and was **not** used: it is HF-only at
~16.5 s/gen (600+ GPU-h for this spec) and reads `E7_fixedhth_subs_*.pt`, which the E9 calib run
never wrote. Left in place; it is now the HF-path fallback, not the live tool.

---

## State as of 2026-08-24

### E9 — trade-off grid, Qwen2.5-7B ✅ complete

| phase | job | outcome |
|---|---|---|
| `calib` | 293923 | rc=0, 14:01. 407 rows = 37 arms × 11 langs. Dose solve exact to 4.6e-16; 19 edit-sets frozen to `e9_specs/` (82 MiB). |
| `smoke` | 293924 | **rc=1, VERDICT FAIL — and the failure was the gate's, not the pipeline's.** See the decision below. |
| `grid`  | 293992 | rc=0, 5h11m on one A100-80GB. 418/418 shards (38 conds × 11 langs), 104,500 generations, engine `vllm`. |

Artifacts: `results/E9/Qwen2.5-7B-Instruct/E9_grid_{items,agg,dots}_*.csv` and
`results/E9/items/Qwen2.5-7B-Instruct__all.csv` (104 MB — this last one is what the figure reads).

First-pass read: clean pools to 0.628 acc / 0.998 fidelity. **No arm buys accuracy.** The flattest
are `alg1_proj_r10_d050` (0.657 @ fid 0.806) and `alg1_leace_r10_d050` (0.631 @ 0.961); the diffpca
family trades accuracy away monotonically down the dose ladder (`leace_r10`: 0.625@0.956 →
0.481@0.441); rank-32 collapses everything to 0.107–0.229. Consistent with the earlier ceiling
result — the last-token mid-band linear-edit family is bounded near zero.

**Next:** generate Figure 3 (`fig_tradeoff_grid()` in `paper/workshop/figures/make_figs_e8.py`,
reads `E9_ITEMS_DIR`, default `results/E9/items` — the input is in place). Not yet run; `figs/` has
no E9 output.

### E8 — prompt control (`c3`)

| model | job | outcome |
|---|---|---|
| DeepSeek-R1-Distill-Qwen-7B | **301051** | ✅ **2026-09-02, COMPLETED rc=0, 03:26 on `cn44-l40`.** The first C3 on a *reasoning* model, and the first replication of the finding on a second architecture. 71 cells / 17,750 generations, all present. Decoded per the registry for a reasoning model: `max_new_tokens=16384` with sampling (`temperature=0.6, top_p=0.95`), **not** the 1024-greedy the 7B run used — so the two tables share a design, not an axis. Banked as `exports/e8c3_promptctl_DeepSeek-R1-Distill-Qwen-7B_2026-09-02/`; table in `docs/experiments/E8_promptctl_table_DeepSeek-R1-Distill-Qwen-7B.md`. |
| Qwen3-8B (think) | 301052 | ❌ rc=1 on 2026-09-02, ~1 min in, before a token was generated. `KeyError: 'qwen3'` inside `VllmRunner.__init__`. See the env note below. |
| Qwen3-8B (nothink) | 301053 | ❌ rc=1 on 2026-09-02, same failure, same minute. The `PC_MAX_NEW=1024` non-reasoning path never got far enough to matter. |
| Qwen2.5-7B | **297712** | ✅ **2026-08-29, COMPLETED rc=0, 00:42:55.** The `en`-complete re-run: `PC_LANGS` now carries all 11 languages (`47834be`), so 71 cells / 17,750 generations against 295383's 67 / 16,750. The four new cells are clean/en, zh_cot/en, zh_cot_nativecue/en, zh_question/en. **Supersedes 295383** — it overwrites `results/E8/promptctl_*_Qwen2.5-7B-Instruct.csv` unconditionally; the 16,750-row predecessor survives only in `exports/`. Unlike 295383 this exited rc=0 — the HF-sync WARN is printed but no longer sets rc. Read out and re-banked as `exports/e8c3_promptctl_Qwen2.5-7B-Instruct_2026-08-29/`. |
| Qwen2.5-7B | **295383** | ✅ 2026-08-26, 11:53. The full run: 7 arms, all 250, `PC_PIVOTS=en,zh`, 1024-token cap. **Supersedes 294096.** The `rc=1` is the in-job HF sync on an air-gapped node (`httpx.ConnectError`); all 16,750 generations landed. |
| Qwen2.5-7B | ~~294096~~ | superseded — 3 arms, en pivot only, frozen 125, 512-token cap. Its numbers are truncation-confounded (item 5) and must not be quoted. |
| Qwen2.5-3B | 290723 | ❌ rc=1 on 2026-08-21 — `TypeError: load_model_and_tokenizer() missing 1 required positional argument: 'device'`. **Fixed in `f59ccd9`; never resubmitted.** |
| gemma-2-2b | — | never launched. |

7B read — **restated 2026-08-31 from 297712, which is what the tracked CSVs hold**; every figure
below used to be 295383's and drifted by up to 0.02 when the superseding run overwrote the files.
Means are over each arm's *own* languages, which is not the same denominator for every arm: `clean`
covers 11, the pivot arms 10 (an arm has no cell for its own pivot language). Against `clean`
restricted to the matching set: clean 0.635 acc / 0.998 fidelity; `en_cot` 0.653 / 0.408; `zh_cot`
0.670 / 0.044; `en_cot_nativecue` 0.630 / 0.815; `zh_cot_nativecue` 0.648 / 0.307; `en_question`
0.886 / 0.000; `zh_question` 0.810 / 0.000. **The CoT arms buy essentially nothing in accuracy** —
`en_cot` +0.018 [+0.002, +0.034], `zh_cot` +0.027 [+0.006, +0.047] pooled.

Per language, `en_cot − clean` has a CI excluding zero in **2 of 10** (es +0.064, te +0.060) and
`zh_cot − clean` in **4 of 10** (es +0.072, te +0.072, ru +0.068, fr +0.056); sw goes the wrong way
in both. **`te` is significant in both and should be discounted in both**: its clean arm truncates
on 21.6% of items against 3.6% (`en_cot`) and 0.0% (`zh_cot`), the Correction #7 confound rather
than a gain. The old run's bn +0.168 / te +0.088 do not survive the 1024-token cap — they were the
truncation artifact item 5 called, and `bn` duly falls to +0.028 [−0.036, +0.088]. The
`{p}_question` ceiling arms behave like ceilings (en: all 10 positive, sw +0.676, te +0.612; zh:
7 up and `en` −0.088 down), fidelity 0 by construction.

**What the prompt actually buys is language substitution, and its destination is Chinese.** `en_cot`
is off-target on 59.2% of items and **63% of that off-target mass is `zh`, not `en`** (37%);
`zh_cot` is off-target on 95.5%, 99% of it `zh`. So the zh attractor is not an artifact of
representation surgery — it appears when the language signal is disturbed by *prompting alone*,
which is the deflationary result C3 was posed to get and the one to put next to E9's 96–100%.
`{p}_cot_nativecue` separates cue from exemplars and confirms the cue is the dominant signal:
holding it native lifts fidelity 0.408 → 0.815 (en, both over 10 languages) and 0.045 → 0.238 (zh,
over the 9 excluding `en`; 0.044 → 0.307 if you keep `en` in, where nativecue scores 0.928 — quote
the basis, the two look like a discrepancy otherwise), with accuracy flat.

**Read as a paired contrast this is the sharpest result in C3 (2026-08-31).** Because the exemplars
are held fixed and only the cue moves, `cot − cot_nativecue` is a one-factor experiment, and both
pivots return the same number independently: **+0.022 accuracy** ([+0.007, +0.037] en, [+0.009,
+0.035] zh) bought for −0.406 / −0.262 fidelity and −0.246 / −0.183 joint. Pivot exemplars with a
native cue buy nothing — `en_cot_nativecue − clean` is −0.004 [−0.021, +0.012] with no language
significant either way. So the entire accuracy gain of the prompt control is the cue flip, and the
cue flip is the language substitution. That is the same mechanism the E9 grid shows, obtained with
no representation claim in the argument, and it is what beat 5 of the workshop outline now leads
with.

**Script gates whether a pivot can beat the Chinese attractor — it does not choose the destination
(found 2026-08-28, corrected 2026-08-29 by job 297712's `en` cells).** The first form of this claim
was "every Latin-script language drifts to English, every non-Latin one drifts to Chinese," read off
`en_cot` alone. The `zh_*` arms refute the generalisation: under a Chinese pivot **everything** goes
to Chinese, 97–100%, Latin or not. English itself lands 100% in `zh` under `zh_cot`, exactly like
Russian. Script does not determine the destination.

What the data support is narrower. Chinese is the **default attractor**: displaced output goes there
unless something outcompetes it. A pivot can outcompete it **only when pivot and input share a
script**:

| arm | pivot | Latin input | non-Latin input |
|---|---|---|---|
| `en_cot` | en | **66% en** / 34% zh | 16% en / **83% zh** |
| `zh_cot` | zh | 98–100% zh | 98–100% zh |
| `zh_cot_nativecue` | zh | 97–98% zh | 98–100% zh |

The `zh_*` arms cannot discriminate the two hypotheses at all — pivot and attractor are the same
language there, so they were never the test they were proposed as. `en_cot` is the only arm where
the two compete, and there script decides who wins.

**English's resistance is real but shows up in the rate, not the destination.** Under
`zh_cot_nativecue`, English goes off-target on **7%** of items; the next lowest is `ja` at 37% and
`bn` reaches 99%. English resists displacement far harder than anything else and still goes to
Chinese on the rare occasions it loses. Clean `en` is 0.892 — the model's best language — and
`zh_cot` pulls it **down 0.040** (CI [−0.080, 0.000]), the only language that significantly loses.
Substitution damages the strongest language, which is the cleanest support yet for decision 4:
collapse toward a pretraining prior, not discovery of a language-neutral reasoning space.

The sharpened claim is still more falsifiable than "collapse toward the dominant pretraining
language" — it predicts a Cyrillic or Devanagari pivot would fail to attract Latin-script inputs,
which no run has yet tried. Caveat unchanged: one 7B checkpoint. The 3B and gemma re-runs are the
test, gemma's mirror case sharpest.

**The `{p}_question` arms are accidental cross-language replicates, and they hand us a decode-noise
floor for free.** MGSM is parallel, so the English translation of problem *i* is the same string
whatever the source language — `en_question` is therefore one identical 250-prompt English workload
run ten times under a `lang` label that changes nothing about the prompt. 82.8% of its generations
are byte-identical across the ten "languages"; the rest differ only through vLLM's nondeterministic
batching. Two consequences, both worth carrying:

- **An empirical floor below which nothing is real.** Same prompts, same weights, only the
  scheduler varying: accuracy SD **0.0021** across the 10 `en_question` replicates and **0.0034**
  across the 10 `zh_question` ones, with correctness flipping on 2.0% of problems in both. This does
  not replace the rank-1 family spread (SD 0.0074) that decision 3 uses as E9's noise floor — that
  number is the right one for comparing arms that actually differ. It isolates the *engine*
  component of it, independently measured, and the two are consistent.
- **`en_question`'s "10 of 10 languages significant" is one treatment measurement reused ten
  times.** The per-language deltas do differ, because the `clean` arms differ — but there is no
  independent variation on the treatment side, so the ten CIs are not ten confirmations. Phrase it
  in the paper as a single translate-test ceiling read against ten baselines, which is what it is.

Truncation is no longer a confound at 1024 except on `te`, and there it now bites. On 297712 `te`'s
clean arm truncates **0.216** against `en_cot`'s 0.036 and `zh_cot`'s 0.000 — an 18- to 22-point gap
— and `te`'s delta no longer crosses zero in either arm (+0.060 [+0.004, +0.108] and +0.072 [+0.020,
+0.120]). On 295383 it did, which is why the earlier note could wave it off. It cannot be waved off
now: `te` is a significant gain manufactured by a truncation gap, so exclude it from any claim about
which languages the prompt helps and say why.

**The per-item rows are banked off-cluster.** `results/E8/promptctl_items_*.csv` is gitignored and
the 7B file lived on one filesystem, so the output-language breakdown above was reachable only from
Prajna. `75e159e` commits it gzipped (3.4 MB) with the job log, the script as run, sha256s and a
pandas-only reader, under `exports/e8c3_promptctl_Qwen2.5-7B-Instruct_2026-08-26/` — a `git pull`
now gets you the whole experiment. Do the same for 3B/gemma when they run.

#### DeepSeek-R1-Distill-Qwen-7B (301051) — the finding replicates, the attractor does not

Read 2026-09-02 from the tracked CSVs. Arm means over each arm's own languages, against `clean`
restricted to match: clean 0.548 acc / 0.982 response fidelity; `en_cot` 0.532 / 0.777;
`en_cot_nativecue` 0.536 / 0.814; `zh_cot` 0.548 / 0.619; `zh_cot_nativecue` 0.547 / 0.788;
`en_question` 0.822 / 0.000; `zh_question` 0.781 / 0.000. **The headline holds**: against the
matched `clean` cells the four CoT arms move fidelity by −0.17 to −0.36 and accuracy by only +0.009
to +0.022 — none of it clearing this run's noise floor — while translating the question moves accuracy
+0.299 (`en`) and +0.256 (`zh`), concentrated on the low-resource four (`sw` +0.760, `te` +0.600,
`bn` +0.360, `th` +0.316). Two orders of magnitude between what a prompt moves and what it buys,
now on a second architecture.

**Nothing in the CoT arms clears this run's noise floor, and the floor is five times the 7B's.**
This run samples where 297712 was greedy, so the `{p}_question` replicate trick returns a much
larger number: accuracy SD 0.0097 (`en_question`) / 0.0088 (`zh_question`), with **10.8%** and
**6.8%** of problems not unanimous across the ten replicates, against 2.0% on the greedy run. The
`en_cot` mean delta is +0.009 — inside that. Per language `en_cot − clean` is significant in 2 of
10 and they point *opposite ways* (`ru` +0.096, `es` −0.056), which is what noise looks like;
`en_cot_nativecue − clean` is 0 of 10. **Do not quote a CoT-arm gain from this model.**

**The Chinese attractor is a Qwen2.5-7B property, not a property of the manipulation.** This is the
sharpest disagreement between the two runs and it forces a hedge on the claim above. Under `en_cot`
here, off-target output lands in **English 87%** of the time and Chinese 6% — where the same arm on
Qwen2.5-7B sent **63% of its off-target mass to Chinese**. The script-gating table does not
reproduce either: Latin inputs go 97% `en`, non-Latin inputs 81% `en` / 11% `zh` — the same winner
with a mild rate difference, against the 66/34 vs 16/83 split that made script look decisive on the
7B. Off-target rates are also far lower throughout (`en_cot` 23.2% here against 59.2%). So "displaced
output goes to Chinese unless a same-script pivot outcompetes it" must be restated as a claim about
Qwen2.5-7B until a third model arbitrates. What survives across both models is the weaker and more
important claim: **the prompt buys language substitution, not reasoning.**

**The cue contrast goes to zero here.** `cot − cot_nativecue`, the one-factor experiment that
returned a clean +0.022 on both pivots for the 7B, returns `en` **−0.004** and `zh` **+0.000** on
this model (for −0.037 and −0.169 fidelity). The 7B's "the entire accuracy gain is the cue flip" is
therefore also model-specific — here there is no accuracy gain for the cue flip to account for.

**`reasoning_lang` is the column this model adds**, and it is worth a look because it is separately
measurable only on a reasoning model. Under `zh_cot` the chain of thought follows the pivot further
than the answer does (reasoning fidelity 0.545 against response fidelity 0.620). The standing
oddity is `th`: its *clean* reasoning fidelity is 0.613 against a clean response fidelity of 0.899,
so the model answers in Thai without thinking in it before any manipulation is applied.

**Truncation is not a confound here** — the 16384 cap sees a worst-case 9.6% (`te` clean) and
nothing else above 5%, so the Correction #7 artifact that forced `te` out of the 7B table is gone.
That is also why a `clean` accuracy difference between the two tables is not a model comparison:
cap and decode both moved. Worth flagging separately, because it is not explained by either:
**clean `sw` is 0.064 here against the 7B's 0.208** — the lowest clean cell in either table.

#### Qwen3-8B c3 re-run — 301259 (gate) → 301260 (think) / 301261 (nothink), launched 2026-09-02

On the user's explicit go-ahead. All three on `a40`, **not** `dgx` — Qwen3-8B peaked at 33.88 GiB
of a 44.40 GiB L40S, so a 40 GB A100 is the tighter card, and `l40` was at its
`MaxSubmitJobsPerUser=5` cap with the user's own dora/rft jobs.

| job | what | wall | depends on |
|---|---|---|---|
| **301259** | `qwen3_smoke_prajna.sbatch` — GPU smoke, both modes, 8 items x {en,sw} | 01:00:00 | — |
| **301260** | `c3 Qwen/Qwen3-8B vllm think` → `promptctl_*_Qwen3-8B_think.csv` | 12:00:00 | `afterok:301259` |
| **301261** | `c3 Qwen/Qwen3-8B vllm nothink` → `promptctl_*_Qwen3-8B_nothink.csv` | 04:00:00 | `afterok:301259` |

**Why a gate at all, when the c3 phases would fail fast anyway.** The `KeyError` class of failure
does surface in minutes — but the failures a fresh engine actually costs you are the *quiet* ones:
a KV window that returns zero tokens with `finish_reason="length"` instead of erroring
(Correction #4, which floored `te` for a month), or a thinking template whose `<think>` never
closes, so `strip_reasoning` returns `""` and every item scores WRONG rather than truncated. c3
writes nothing until the end and does not resume, so either of those costs the whole 12 h arm.
`scripts/qwen3_vllm_smoke.py` runs the *same* seam c3 does — `run_eval` with `model=None` under
`E5_ENGINE=vllm`, window sized from the actual longest prompt — over 8 items x {`en`, `sw`}, and
fails on zero-token generations, a surviving literal `<think>`, or `en` accuracy under 0.5. `en`
is the ceiling check and `sw` the floor check.

This is **not** `vllm_firsttoken_prajna.sbatch`. That gate validates the *intervention* seam
(vLLM/HF first-token equivalence under an `InterventionSpec`), which c3 never touches — c3 is
prompt-only, `hooks=None`. The first-token gate is still owed before any **E9** arm runs on this
env, and that remains open along with the V1-multiprocessing question.

Preflight, all clean before submitting: prefetch verified (corpus + MGSM(train,test)x11 + snapshot
all local); `PC_DRYRUN` for **both** modes returns 17,750 generations over 7 conditions with
`clean: 2750` (so `PC_LANGS` took) and, critically, **distinct output tags** — `Qwen3-8B_think`
and `Qwen3-8B_nothink`, `max_new` 16384 vs 1024, `reasoning=True` vs `False`. Without that stamp
the two runs would overwrite each other, and run concurrently they would interleave into one
corrupt file; `E5_ENABLE_THINKING` is passed **positionally** (4th arg) for the same
`--export=NONE` reason the model is.

#### Qwen3-8B c3 (301052 / 301053) — blocked on the vLLM env, not on the science

Both died in ~1 minute with `KeyError: 'qwen3'` raised from
`transformers/models/auto/configuration_auto.py`, inside `VllmRunner.__init__` → `LLM(...)` →
`get_config`. Cause confirmed by direct probe on 2026-09-02: the `vllm-lrd` conda env carries
**transformers 4.49.0** with vLLM 0.7.3, and `'qwen3' in CONFIG_MAPPING` is `False` there —
Qwen3 support landed in transformers 4.51. It is specifically the *vLLM* env: the repo's own
`.venv` has transformers 5.14.1, which is why the Qwen3-8B E3 sweep (300201–300203) and the E10
probe (301105) run fine on the HF path. Nothing about the runs was wrong; they cannot load the
model. The tails of both `.err` files show only the expected air-gapped `HF results sync failed`
traceback, which is *not* the cause — read further up for the real one.

**Resolved the same day by a second env, not by upgrading the first.** `vllm-lrd-qwen3` is
vLLM 0.8.5.post1 / torch 2.6.0 / **transformers 4.51.3**, built by
`scripts/prajna/setup_vllm_qwen3_env.sh` (login node, ~15 min, 8.4 GB). `vllm-lrd` is untouched:
upgrading in place would move the engine under every other model at once and put every committed
vLLM number back in question, so Qwen2.5, gemma, Mistral and the R1-distills stay on 0.7.3 until
each is separately re-gated. Selection is by `LRD_TAG` in `prajna_env.sh`, which exports
`LRD_VLLM_PY`, and **that is where it has to live**: jobs run `--export=NONE`, so an
`E8_VLLM_PY=... sbatch ...` from the submitting shell is dropped in silence — the same trap
CLAUDE.md documents for `LRD_MODEL`. `e8_prajna.sbatch` and `e9_prajna.sbatch` now read
`$LRD_VLLM_PY` instead of a hardcoded path.

**The transformers pin is load-bearing and cost a debugging pass.** vLLM 0.8.5.post1 declares
`transformers>=4.51.1` with no upper bound, so a plain install resolves to 5.x — which imports
fine and resolves Qwen3 configs fine, then dies at tokenizer construction for *every* model with
`AttributeError: Qwen2Tokenizer has no attribute all_special_tokens_extended`
(`vllm/transformers_utils/tokenizer.py:84`), because transformers 5.x dropped that attribute and
vLLM 0.8.5 still calls it. Measured here on 5.16.1. Anyone rebuilding this env must pin 4.51.3
and install it *after* vllm.

What is validated is CPU-side only, all of it on login2: vLLM `get_config`, `get_tokenizer` and
`ModelConfig` for Qwen3-8B; the same two for Qwen2.5-7B as a regression check; the c3 import
surface; and `enable_thinking=False` producing its empty `<think></think>` block, which
Correction #8 depends on. **A forward pass is still ungated** — that needs a GPU job. Gate it with
`scripts/validate_vllm_firsttoken.py`, *not* end-to-end `pred` agreement (Correction #2), before
quoting any number out of this env.

Package diff against `vllm-lrd`, for anyone chasing a discrepancy later: everything the scoring
path touches is identical (`langdetect` 1.0.9, `pandas` 3.0.3, `datasets` 5.0.0, `tokenizers`
0.21.4, `scipy` 1.17.1, `accelerate` 1.14.0). Only the engine stack moves — vllm 0.7.3→0.8.5.post1,
torch 2.5.1→2.6.0, xformers 0.0.28.post3→0.0.29.post2 — plus **numpy 1.26.4 → 2.2.6**, which vLLM
0.8.5 requires and which is the one difference not deliberately held constant. Scoring is
string/exact-match rather than float-sensitive, so this is expected to be inert; confirm it when
the first Qwen3 numbers land.

**Two open items before a Qwen3 c3 is worth submitting.** First, the forward-pass gate above.
Second, **interventions need an engine flag in this env**: vLLM 0.8.5 defaults to the V1 engine,
whose engine core runs in a *separate process*, where the in-process forward hook
`src/vllm_backend.py` installs cannot reach the model. `_INNER_MODEL_PATHS` already carries the V1
layouts, so the fix is `VLLM_ENABLE_V1_MULTIPROCESSING=0` (in-process V1) or `VLLM_USE_V1=0` (the
V0 path 0.7.3 used) — untested either way. c3 itself is prompt-only (`hooks=None`) and needs
neither, so the Qwen3 c3 re-run is not blocked on this; E9 on Qwen3 is.

**The 297712 bundle was completed on 2026-08-30, and the tracked aggregates were stale until
then.** Two gaps, both worth knowing about because both recur. First, provenance:
`hf_sync_results.py` carries `results/scaleout_logs/<tag>.log` but **not** `slurm_logs/`, so a job's
own `.out`/`.err` stay on the cluster until copied across by hand — `e8-c3-7b-297712.{out,err}` are
now in the 08-29 bundle's `provenance/` and the MANIFEST covers them, but every future bundle needs
that same manual step. Second, and the sharper trap: `results/E8/promptctl_{agg,paired}_Qwen2.5-7B-Instruct.csv`
are **tracked**, and they still held 295383's 67 rows for a day after 297712 superseded it. They now
carry 297712's 71. Anything read off those two files before `fb19110` is the superseded run, not the
`en`-complete one.

**Next:** resubmit `c3` for Qwen2.5-3B and gemma-2-2b, now that the fix is in —
`sbatch --job-name=e8-c3-3b --time=08:00:00 scripts/prajna/e8_prajna.sbatch c3 Qwen/Qwen2.5-3B-Instruct`
(model **positional**; ask the user before submitting).

### E8 — the remaining phases

`d1`, `b2`, `d2` have **not run for any model**. `submit_e8.sh` defaults to `c3,extract,d1`, and its
comments still flag `b2,d2` as pending entry points — verify whether those landed before planning
around them.

**`d1`'s scientific content is now largely covered by the E9 `lamgrid` job above**, which sweeps the
same two λ bands independently, on more languages (11 vs `d1`'s default 6), more items (250 vs 100)
and a 10× faster engine. What `lamgrid` does **not** do is apply Zhao's *selection rule* —
`argmax 2·Δacc + Δfidelity` over the grid, (0,0) excluded — which is `d1`'s actual deliverable and
the thing that makes their 91.20% AVG fidelity comparable to ours. That rule is a pure reduction
over cells, so once 297691 lands it can be run on `E9_lamgrid_dots_*.csv` on CPU rather than as a
second GPU job. Decide before re-queueing `d1`: it may only need its selection step, not its sweep.
When reporting whatever it picks, label it selection-on-test — it is an oracle upper bound and must
not sit on an axis with a clean baseline as if it were held out. `d1`/`b2`/`d2` all need the n=7500 activation cache; `b2` additionally needs
`results/E8/lambda_reselect_<tag>.csv` from the CPU-only `scripts/e8_lambda_reselect.py`.

Cache availability: Qwen2.5-7B ✅ (symlinked from `LRD-mmlu`), Qwen2.5-3B ✅ (local, 23 GB),
gemma-2-2b ✅ in the `LRD-vllm` worktree but **not linked into this one** — link or re-extract.

---

## Decisions taken since the last `decisions.md` commit

### 2026-08-24 — the E9 engine gate moved off end-to-end agreement

**What happened.** The `smoke` phase failed (job 293924) and the grid was launched anyway. That is
not a bypass; the gate was measuring the wrong thing.

The old gate, inherited from `scripts/validate_vllm_vs_hf.py`, required ≥0.95 per-item `pred`
agreement between HF and vLLM and ≤0.02 accuracy delta. On Qwen2.5-7B/sw the **clean** arm — no
intervention on either engine — agreed on **0.324**. Greedy decode is chaotic: one token flipped by
a bf16 kernel difference changes the entire continuation, and on a benchmark where most answers are
wrong, the wrong answers are near-arbitrary strings. Agreement conditioned on correctness shows the
mechanism directly: 0.706 on items HF got right, 0.226 on items it got wrong. The inherited
thresholds were also calibrated in a different regime (256 tokens, `en,sw` pooled, n=32/lang, 1.5B).
The `--max-acc-delta 0.02` had the same defect in the other direction: at n=250 and acc≈0.2 one
run's standard error is ~0.025, so the tolerance was ~0.55 SE of the thing it bounded — it fired on
noise, and got *tighter* the more data you gave it.

**The arbiter used instead** was `scripts/validate_vllm_firsttoken.py` (job 293967): one forward
pass per prompt, no decode chaos to amplify. Result — 0.9792 argmax match on clean, 0.9375
intervened, HF's top-1 inside vLLM's top-5 on **100%** of prompts, `pass: true`. The engines do not
disagree about what is likely; they break near-ties differently.

**The change.** `scripts/e9_smoke_compare.py` was rewritten to gate on (a) McNemar exact test on the
discordant pairs — the correct paired instrument, since both engines score the same items — with
`--max-acc-delta` retained only as a large-magnitude backstop (0.15), (b) a fidelity delta, fidelity
being the axis E9 actually plots and far more stable across engines, and (c) the pre-existing
non-no-op check. `pred` agreement is still printed, as a diagnostic. Re-run against the same smoke
shards: **VERDICT PASS** on all three cells. Weakest cell is `alg1_proj_r10_d150`, McNemar p=0.0241
(b/c 21/8) — clears the configured α=0.01, would not clear 0.05.

**Status: the rewrite is uncommitted** (+122/−30 in the working tree). The grid's engine choice
rests on it, so it needs to land.

---

## Artifact custody — where the results actually live

Recorded 2026-08-25, on leaving Prajna. There are three copies now; none of them is Prajna alone.

| copy | holds | how to get it back |
|---|---|---|
| **HF dataset** `MO-AI-Research/LRD-E7-prajna` (private) | 710 files, 462 MB — all 8 model tags, the 418 E9 shards, both 104 MB per-item files, the 19 `e9_specs` edit-sets, and each tag's `acts_*.meta.json` provenance | `huggingface_hub.snapshot_download(repo_id=..., repo_type="dataset")` |
| **GitHub** `origin/shaanil` | all code, docs, and the small analysis CSVs, through `dab343b` | `git clone` / `git pull` |
| **local machine** | whatever the `rsync` of `results/ figs/ slurm_logs/` pulled | — |

Three traps found while doing this, all worth knowing before the next sync:

1. **`hf_sync_results.py --tag` defaults to `LRD_TAG`, which `prajna_env.sh` sets to the 3B model.**
   Run it bare after a 7B campaign and it silently syncs the wrong model and reports success. Always
   pass `--tag` explicitly.
2. **Its `ignore_patterns` carries a blanket `*.pt`.** That keeps the scanner out of the 31 GB
   activation caches, but it also silently drops `e9_specs/*.pt` — the frozen edit-sets, 86 MB. They
   were uploaded separately with an explicit `upload_folder`. Any other `.pt` that matters needs the
   same treatment, and the sync will not tell you it skipped them.
3. **The tag list cannot be derived from `results/E*/<tag>/` subdirs alone.** The gemma / Llama /
   Mistral / Phi E8 artifacts are *flat files* in `results/E8/`, so a subdir-based loop misses four
   models outright.

Expect transient `BrokenPipeError: [Errno 108] transport endpoint shutdown` from the shared FS
mid-upload (it hit Phi-3.5 once). That is the filesystem, not the hub — just re-run that tag.

**Not evacuated, by decision:** the activation caches (7B 31 GB, 3B 23 GB). Re-deriving one is a
multi-hour GPU job and Prajna has no S3 to restore from, so a future E8 `d1`/`b2`/`d2`, or any
re-run of the E9 grid, starts with a re-extraction wherever it lands. The `acts_*.meta.json`
sidecars ARE banked, so the exact stratified problem selection survives even though the tensors do
not.

## E3 rank sweep — two launch failures, both fixed (2026-08-29)

Neither was in the science; both were latent in the repo's cluster plumbing and only surfaced
because these are the first jobs here ever submitted off `dgx`.

| job | phase | what happened |
|---|---|---|
| **297761** | `sweep` (a40) | FAILED in **2 s**, `ExitCode 1:0`, **empty stdout log**. `prajna_env.sh` reads `$HOME` for `~/.lrd_secrets`, and under `--export=NONE` HOME is **not** guaranteed to be set — the dgx nodes populate it, `cn22-a40` does not. Every sbatch here runs `set -u`, so the job died at the `source` line before any header was echoed, which reads exactly like the script never ran. |
| **297782** | `mgsmacts` (l40) | FAILED after ~5 min with `httpx.ConnectError`. `prajna_env.sh` does **not** set the HF offline vars — every *other* sbatch in `scripts/prajna/` exports them itself, and the new `e3`/`e10` files were written without that line. MGSM loaded fine from the local dataset cache (`250 parallel problems per language` is in the log); it died at `AutoTokenizer.from_pretrained`, reaching for a hub that is not there. |

Fixes: the HOME rescue went into **`prajna_env.sh`** rather than the two new sbatch files, because
that is the file that needs HOME and the bug is latent in every other job here the moment one is
submitted off dgx. It recovers HOME from the passwd database, with a `|| true` that is
load-bearing — the callers set `pipefail`, so a missing `getent` would return 127 and kill the job
at the line meant to rescue it. The offline exports went into `e3_prajna.sbatch` and
`e10_prajna.sbatch`, matching what `e7`/`e8`/`e9` already do.

**Neither failure wrote anything**, so both phases resubmit clean.

## E3 rank sweep — Version A ⏳ job 297761 (failed, see above)

**Submitted 2026-08-29**, `sbatch scripts/prajna/e3_prajna.sbatch sweep Qwen/Qwen2.5-7B-Instruct`
— a40 partition/QOS, no GPU, 6 h walltime. Log: `slurm_logs/lrd-e3-297761.out`.

Fails in the first minute if the activation cache is a dangling symlink (the phase prints
`ls -la` of it before doing anything), so an early tail is worth more than a late one. Otherwise
the per-layer timing line tells you the pace: 28 layers, and the read-out prints at the end.

**The gate PASSED — 2026-08-29, job 297809, 16m21s, rc=0.** `alg1 r=10 trough: rho=0.4312 @
layer 18 (67% depth)`, against a committed n=7500 value of **0.4311**. `diffpca` r=10 at L18 came
back 0.4790 against a committed 0.4789. Four decimals on both.

**Correction to the gate as it was first written here:** it said the target was 0.337, which is the
**n=512** figure — the one `E3_results.md` H2 quotes. At n=7500 the committed CSV says 0.4311, and
the sweep runs at n=7500. Always take the gate from
`results/E3/<tag>/E3_headline_by_layer_<tag>_n<N>.csv` at the matching `n`, never from the prose.

### Version A read-out — rank is not marginal, and it does not saturate (2026-08-29)

`results/E3/Qwen2.5-7B-Instruct/E3_rank_sweep_math_Qwen2.5-7B-Instruct_n7500.csv`, 952 rows, 13 min
of compute on a40 (the prefix-sum trick did its job — a naive per-rank refit would have been hours).

`diffpca` at the trough (L18), captured fraction against the measured random floor:

| rank | 1 | 2 | 3 | 5 | 10 | 20 | 50 | 100 |
|---|---|---|---|---|---|---|---|---|
| ρ | 0.1816 | 0.2584 | 0.3264 | 0.3873 | **0.4790** | 0.5652 | 0.6685 | 0.7402 |
| floor | 0.0003 | 0.0005 | 0.0008 | 0.0014 | 0.0028 | 0.0058 | 0.0140 | 0.0280 |

Two things follow, and the first kills a hypothesis we were carrying.

- **r=1 → 10 is not marginal.** It nearly triples capture, 0.18 → 0.48. The idea that a single
  direction might already do most of the work is dead at 7B.
- **There is no elbow at L−1, or anywhere below 100.** Capture keeps climbing well past rank 10
  and reaches 0.74 at rank 100, with the floor still only 0.028 — so this is real structure, not
  dimensionality. This is E4's heavy-tailed, elbow-free layer-14 scree (1.5B, n=512) confirmed at
  7B on *held-out capture* rather than on explained variance, and it is the H5 answer E4 Phase 4
  was pending for. **The rank-10 subspace every intervention in this repo uses covers roughly two
  thirds of what rank 100 reaches.**

Also worth carrying: the DiffPCA−Alg1 gap at L18 is **+0.048** here (0.4790 vs 0.4312), against the
**+0.100** that `E3_results.md` reports at n=512. The gap narrows substantially with estimation
sample size, so the "Alg1 leaves a lot on the table at 7B" claim is weaker at the n the paper
actually uses.

### Version B — cross-corpus ✅ job 298250, and E10 ✅ job 298249 (2026-08-30)

- **298249** `e10 probe` on l40: the frozen-vs-retrained probe sweep, 5–11 h. Unblocked by the
  MGSM cache (job 297810, 1.1 GB). No read-out yet.

**Both landed; B's claim holds. Read out 2026-08-31.** `298250` COMPLETED rc=0 in **41m23s** on
`cn36-a40` — slower than the 25–30 min guessed above, which is the whole-MATH fit being paid for.
The read-out is the one the phase was built to get:

    alg1 r=10 trough: rho=0.2970 @ layer 18 (67% depth)

Against Version A's `rho=0.4312 @ layer 18 (67% depth)`. **The level drops by a third and the layer
does not move at all** — which is exactly the shape the design predicted, and the reason the note
above says to read the layer and ignore the level: MGSM vectors are out of the fitting domain, so
the offset is uninformative and only the argmin carries the claim. The trough surviving a corpus
swap is now measured, not assumed.

`298249` (E10) also COMPLETED rc=0, **17h24m** on `cn41-l40` — at the top of the 5–11 h estimate,
so budget accordingly next time. It wrote `results/E10/Qwen2.5-7B-Instruct/E10_probe_erasure_*.csv`.
**Its read-out has not been done** — nothing in this repo yet says what the probe sweep found.

**All four E3 artifacts are off the cluster** in the HF dataset repo (`MO-AI-Research/LRD-E7-prajna`,
private): both rank-sweep CSVs and both job logs. The logs needed a manual copy under
`results/E3/<tag>/logs/` first — `hf_sync_results.py` globs `results/*<tag>*` and `figs/*<tag>*` and
never touches `slurm_logs/`, the same gap the E8 c3 bundle hit. Note also that
`LRD_HF_RESULTS_REPO` is **unset** in `~/.lrd_secrets`; the repo id comes from the script's
`LRD-E7-prajna` default resolved against the `MO-AI-Research` namespace.

**Reconciling the two timings above:** `41m23s` is the SLURM `Elapsed` for the whole job; the
sweep's own timer reports `1114.8 s` for the linear algebra. The ~23 min difference is loading the
31 GB fit cache and the 1.1 GB MGSM cache over the shared FS. Quote the wall-clock when budgeting,
the internal timer when comparing phases.

**The trough holds at every rank, not just at rank 10.** This is more than the phase was run to
show. In *both* modes the trough sits at L18 for **every rank ≥ 2** on the `1,2,3,5,10,20,50,100`
ladder. Only `r=1` wanders (L3 in MATH), and that is itself the finding: at rank 1 the curve is
nearly flat over depth, so the depth-dependence of language encoding is not in the top direction at
all — it lives in the tail. L18 is a property of the model, not an artifact of Zhao's rank-10 choice.

**Version A's gate is tighter than "it passed."** The `r=10` slice reproduces the committed n=7500
headline on **all 28 layers to four decimals** (max abs diff 0.0002, across `alg1`, `diffpca`,
`pooled`, `random`), and `none` is identical to `alg1` as the algebraic identity requires. The
protocol did not drift anywhere, not only at the trough.

**Cross-corpus the trough gets DEEPER, which is the opposite of the register objection.** Peak-to-
trough as a fraction of peak, `diffpca`:

| rank | 1 | 2 | 3 | 5 | 10 | 20 | 50 | 100 |
|---|---|---|---|---|---|---|---|---|
| MATH | 28.3% | 28.3% | 27.9% | 35.1% | **44.5%** | 38.0% | 28.9% | 22.6% |
| MGSM | 38.9% | 45.2% | 50.4% | 50.4% | **56.8%** | 50.0% | 41.6% | 34.8% |

A math-register artifact should *attenuate* off-corpus; this sharpens. That does a real part of the
FLORES construction-corpus job (`paper_outline.md` beat 7) without the unbudgeted GPU spend —
worth reconsidering whether FLORES stays on the slate. Second shape: **contrast is maximised at
rank 10 in both corpora** and decays either side, so Zhao's rank is, accidentally, the rank at which
the trough is most visible. A nice line, and also a caution — some of the figure's drama is a rank
choice.

Figures regenerate from the two CSVs with `python paper/workshop/figures/make_figs_e3rank.py`:
`fig_rho_rank_{math,mgsm}_*` and `fig_rank_curve_{math,mgsm}_*`, committed under
`paper/workshop/figures/`.

### The L18→L19 step — what it is, and what it is not (2026-08-31)

The trough is not a smooth U at 7B. It is a **step**: `alg1` r=10 jumps **+0.163 (MATH)** and
**+0.226 (MGSM)** in one layer, **4.1σ and 5.3σ** against the other 26 layer transitions. The only
comparable move anywhere is L1→L2, which is embedding-settling at the bottom of the stack.

- **The step is Qwen2.5-7B's alone.** Δ into the layer after the trough: 1.5B +0.064 (1.7σ), **7B
  +0.163 (4.1σ)**, 3B +0.005 (0.1σ), Qwen3-8B +0.000 (0.0σ). 3B and Qwen3-8B have genuinely smooth
  U-shapes. So "the trough is a step" is a statement about the paper's operating point, and the 3B
  control does **not** replicate this particular shape. Say so before a reviewer finds it.
- **The trough is dispersion, not direction — and that is provable, not interpretive.** `alg1`'s
  `rho_meanvec` is **exactly 1.0000 at every layer** in both modes, by construction: the subspace is
  built from the 11 language means, so a mean translation vector lies exactly in its span. Therefore
  *all* of the trough and *all* of the step live in the per-prompt scatter around an axis captured
  perfectly throughout. `diffpca` corroborates — its mean-vector capture moves only 0.89 → 0.97
  across the step while per-prompt moves 0.48 → 0.62. **The claim is not "the language direction
  moves"; it is "individual translations stop agreeing on it, then abruptly re-agree at L19."**
  That is the explicit inferential step `paper_outline.md` §2 says is owed to the reader, and a
  stronger sentence than E3's H2 currently makes.
- **L19 is inside the ablation band.** Mid is 10–19, high is 20–27, so the ablate band spans the
  discontinuity: nine layers of the dispersed regime plus one of the recovered one. Not
  invalidating, but if L19 is where the model commits to output language, an ablation band
  containing it is doing two things at once — and the paper's finding is language *substitution*.

**Open, and the reason for the patch below: the collapse is not language-uniform.** The committed
E3.2 pair heatmap shows a bright **cross** at the trough — pairs touching `en` or `zh` stay well
captured while pairs between two other languages collapse; at L4 and L23 the matrix is flat. The
obvious artifact story is ruled out: `build_language_subspace` anchors on `W @ ones / 11`, the
**uniform** mean over all 11 languages, so no language is privileged by construction, and `diffpca`
has no anchor at all. The `zh` half would corroborate the **Chinese attractor** found independently
in the C3 script-family analysis above — two unrelated experiments pointing at Qwen2.5-7B pivoting
through English *and* Chinese.

⚠ **This one is read off PNGs at fixed rank 10, with the pair matrix sampled at L14, not L18. It is
not quotable yet.** `scripts/e3_rank_sweep.py` computed the 55 per-pair values and averaged them
away before writing, so the numbers never reached disk.

**Patch landed 2026-08-31 (commit `7883736`), unsubmitted.** The sweep now also writes
`E3_pairrho_<mode>_<tag>_n<N>.csv` — one row per (layer, subspace, rank, pair), ~52k rows, **same
compute** — and prints a pivot-vs-other gap at the trough and at the last layer (`E3R_PIVOTS`,
default `en,zh`; `E3R_PAIRS=0` disables). The primary CSV keeps its exact shape and the side file is
deliberately *not* named `E3_rank_sweep_*`, because `make_figs_e3rank.py` globs that prefix; a guard
there now skips any file whose mode does not parse. Re-running is the same ~13 min (`sweep`) /
~19 min (`sweepmgsm`) of linear algebra against the cache already on disk, plus the cache-load
overhead noted above. **Nothing has been submitted — ask before sbatch.**

### Original staging note — Version B (2026-08-29)

Built this session, committed, **nothing submitted**. It exists because the paper wants the
entanglement trough as a *claim* rather than as the plumbing that places the intervention band
(`scripts/extract_trough.py` reduces the curve to an argmin and throws the rest away), and because
the committed rho curve fixes rank at `cfg.rank` = L-1 = 10 — rank has never been an axis anywhere
in this repo. E4 Phase 4 (H5, the rank sweep) has been PENDING since the 1.5B era and was never run.

New entry point `scripts/prajna/e3_prajna.sbatch`, three phases:

| phase | what | resources |
|---|---|---|
| `sweep` | **Version A** — fit on the TRAIN half of the n=7500 MATH cache, evaluate held-out MATH translation vectors, over a rank ladder | a40, no GPU |
| `mgsmacts` | **Version B step 1** — `scripts/e3_mgsm_acts.py`, the MGSM activation cache in all 11 langs, 0-shot | dgx + `--gres=gpu:1`, small |
| `sweepmgsm` | **Version B step 2** — fit on ALL of MATH, evaluate MGSM translation vectors | a40, no GPU |

Four things to know before reading any of it:

- **Prajna has no CPU-only queue, and QOS must name the same thing as the partition.** Submitting
  with neither set fails immediately with `Invalid qos specification` (found 2026-08-29: the default
  partition is `l40` and its default QOS is not in this account's list, which is `a40, debug, dgx,
  dgx-mpi, gh200, interactive, l4, l40, normal`). The header therefore pins **`a40` + `a40`** and
  requests **no `--gres`**: the sweep phases want cores and RAM only, and a40 keeps them off `dgx`
  where the E9 work runs. `mgsmacts` takes `--partition=dgx --qos=dgx --gres=gpu:1` on the command
  line instead.
- **`sweep` has a built-in correctness gate.** It is a strict extension of the committed E3
  protocol — same 50/50 problem split, same seed — so its rank-10 slice has to reproduce the
  committed headline (7B n=7500: **rho 0.337 @ L18**). The script prints the trough for exactly
  that comparison. If it does not match, the protocol drifted and nothing downstream is usable.
- **The rank axis is nearly free, but only for three of the five subspaces.** `diffpca`, `pooled`
  and `random` are nested in rank, so one fit at the top rank plus a prefix sum gives every smaller
  rank. `alg1` and `none` are **not** nested (the anchor refinement runs through a rank-r truncation
  of W) and are refit per rank — which costs nothing, an SVD of a (d, 11) matrix. More importantly
  they are **structurally capped at L-1 = 10**, so the sweep stops reporting them past 10 rather
  than plotting numerical noise beside a real diffpca curve.
- **The random floor rises with rank** (~r/d: 0.003 at r=10 but 0.028 at r=100 for d=3584), so raw
  rho-vs-rank flatters high rank for free. Every row carries `rho_floor` and `rho_excess`; the
  excess is the readable column.

Version A and Version B are **not on a common y-axis**. MGSM vectors are out of the fitting domain
and a different register, so B's absolute level will sit lower and that offset means nothing. What
transfers is the shape over depth and the ordering across ranks — and if the trough holds at the
same relative depth in both, the entanglement claim is about Qwen2.5-7B rather than about our
parallel MATH set. That is the sentence the paper wants and the reason B is worth the GPU.

Recommended order: **A alone first.** It gates on reproducing a committed number, and its read-out
sizes B's rank ladder before B costs anything. Artifacts land at
`results/E3/<tag>/E3_rank_sweep_{math,mgsm}_<tag>_n7500.csv`.

## Todo — queued 2026-08-25 from the E8-c3 / E9 analysis pass

Raised by the first real read of the E9 per-item file and the C3 artifacts (both pulled off the HF
dataset repo; the Prajna rsync never reached the laptop worktree — see the custody correction
below). Ordered by what blocks the paper.

1. **Re-run `te` and `bn` at a 1024-token cap.** Clean `te` is now acc 0.136 / fid 1.000 — the
   zero-token bug really is gone — but `trunc` is **0.788** at a mean of 490 tokens against a 512
   cap, and `bn` is 0.368 at 424. Both languages are truncation-confounded *at baseline*, before any
   intervention, so every `te`/`bn` delta in E9 is currently measuring the token cap as much as the
   edit. This also finishes `open.md` Q1.2: the floor was a pipeline bug **and** te is still
   confounded. Correction #7's "512 is the repo default; err high" does not hold for these two.

2. ~~**Generate Figure 3.**~~ **Done 2026-08-25** — `paper/workshop/figures/fig_tradeoff_grid_Qwen2.5-7B.{pdf,png}`.
   `fig_tradeoff_grid()` had never been executed; it ran clean first time, 407 placed cells, 0
   unplaced, no arm-name parsing failures. Three changes went in with it:

   - **Hollow marker = truncation-confounded** (`E9_TRUNC_EPS`, default 0.05 to match
     `e8_joint_metric.py`). Fires on **112 of 407 cells**, concentrated in bn/sw/te/th — those
     panels are mostly hollow, which is the honest picture given their baseline truncation.
   - **Shaded band = the decode-chaos floor**: ±1.96 SD of the rank-1 arms that are no-ops in that
     language (fidelity within 0.02 of clean), drawn where ≥3 survive — 10 of 11 panels, `sw`
     excluded with only 2. A dot inside the band has not been shown to differ from clean.
   - **Reads the committed 69 KB `E9_grid_dots` CSV**, falling back to the per-item dump. The figure
     now regenerates from a clean clone; before, it needed the gitignored 104 MB file. Verified the
     dots file's `family`/`rank`/`rung` agree with `e9_grid.parse_arm` on all 37 arms.

   Two things the figure surfaced. **The `zh` panel is a degenerate vertical line** — Chinese
   fidelity never drops below 0.996 across all 38 arms, while German reaches 0.000 and English
   0.012. Chinese is never substituted away because it is what everything else is substituted into;
   item 4's mechanism is visible as a panel where nothing moves horizontally. And **zero cells
   clamped** (all 418 `clamped=False`), against the pilot-based prediction in `tradeoff_grid.md`
   that `diffpca × wiener`/`bn` would — so the ringed-marker convention never fires. Both are now
   written into `tradeoff_grid.md`, along with its stale Runs table (every row said "to run") and
   the dropped tuned-point overlay.

3. **Pre-empt the falsifier dot in the paper text.** `e9_alg1_proj_r1_d100` gains on the joint
   metric — +0.0160, CI [+0.004, +0.027] — which is precisely the refutation `paper_thoughts.md`
   names. It dies under correction (bootstrap p=0.0060, McNemar p=0.0086, Holm across 37 arms needs
   p<0.00135) and it churns 294 items to net 46, while its four sibling rank-1 arms churn the same
   8.8–12.3% and net ±0.003. But a reviewer with the CSV will find it, so it must be addressed in
   the text rather than left to be discovered. Related methodological note worth making: the
   problem-cluster bootstrap does **not** capture decode chaos, so near-no-op arms have wider real
   uncertainty than their CI admits; the rank-1 family spread (SD 0.0074) is the better noise floor.

4. **Reframe the mechanism claim: the substitution target is Chinese, not English.** Tracing
   `output_lang` on off-target responses, `alg1_leace_r10_d100` loses fidelity on **English only**
   (0.144) and sends it to `zh` 100%; `alg1_proj_r10_d050` sends bn/ru/sw/ja to `zh` at 96–100%
   (`de` is the exception, → `es` 91%); `diffpca_proj_r10_d200` sends everything to `zh` at 90–100%.
   Qwen2.5-7B's clean `zh` accuracy is 0.812, second only to `en` — which is *why* accuracy rises.
   The claim sharpens from "language substitution" to **collapse toward the model's dominant
   pretraining language**, which also predicts gemma's mirror case instead of excepting it. The
   sharpest form of the argument, and it favours us: **the substitution target is not even the
   model's best language.** Clean `en` is 0.872 against `zh` 0.812, so if ablation were uncovering a
   language-neutral reasoning space it should land in English, where the model is strongest. It
   lands in the pretraining prior instead — evidence of a collapse, not a discovery. Do not
   overstate it as "always Chinese": the E8 A1 arms on this same model split between `en`
   (alg1_tuned, 55%) and `zh` (wiener_tuned, 62%), with an undetectable fraction inflated by te's
   truncation. The safe form is *never the target language, always a dominant pretraining language*.

5. ~~**Correct the C3 read: `en_cot`'s low-resource gains are truncation artifacts.**~~ **Confirmed
   and discharged by the re-run, 2026-08-26.** Job 295383 decodes at 1024 and the two gains
   evaporate exactly as predicted: `bn` +0.168 → +0.028 (CI [−0.036, +0.088]), `te` +0.088 → +0.040
   ([−0.016, +0.092]). Nothing survives except `es` +0.064. The diagnosis below was right; it is
   kept for the record because the paper has to explain why the earlier number was retracted.
   **These digits are 295383's and stop there — on 297712 `te` climbs back to +0.060 [+0.004,
   +0.108] and is significant again, on a truncation gap rather than a gain. See the c3 read-out
   above; do not carry "nothing survives except es" forward from here.**
   `bn` +0.168 comes
   with truncation 0.384 → 0.000 and `te` +0.088 with 0.784 → 0.240 — gaps 8–11× the gate. The only
   clean significant `en_cot` gain is **German, +0.088** (0.048 → 0.008). The "helps low-resource"
   headline largely dissolves. Separately worth reporting: `en_cot` instruction-following is itself
   language-dependent (fid zh 0.896, ja 0.824, but bn 0.064, ru 0.080, th 0.136).

6. ~~**Re-run C3 — code is ready, needs a `sbatch` (2026-08-25).**~~ **Run 2026-08-26 as job
   295383, 00:47:06 wall** (11:08:01 → 11:55:07; `sacct` says FAILED 1:0, which is the sync, not the
   science). Well under the 1.5–2.5 h budgeted and the 8 h allowance — vLLM on one A100 does 16,750
   generations at a 1024 cap in under an hour, so size the 3B and gemma re-runs accordingly.
   All seven arms landed, no walltime trouble; post-processing
   raised on the pivot arms and was fixed in `7d1487a`, then re-entered over the existing per-item
   CSV via `PC_FROM_ITEMS` — no regeneration. Read-out is in the `c3` section above. The knob
   rationale below stands as the spec for the 3B and gemma re-runs, which still have to happen.
   Original entry: `PC_SPLIT`, `PC_PIVOTS` and
   `PC_NATIVE_CUE` have landed in `scripts/e8_prompt_control.py`, and the shape of the run is wired
   into the `c3` case block of `e8_prajna.sbatch` — **not** exportable from the submitting shell,
   because that job is `--export=NONE`. Seven conditions: `clean` + {en,zh} × {cot, cot_nativecue,
   question}. The zh arms skip `zh` itself (a pivot arm on its own language is byte-identical to
   `clean`), so 2500×4 + 2250×3 = **16,750 generations** at a 1024-token cap. Budget 1.5–2.5 h
   against the 17:54 the old 3,750-at-512 run took; `c3` does **not** shard or resume, so a
   walltime kill costs the whole phase — the 8 h allowance stands.

   ```
   sbatch scripts/prajna/e8_prajna.sbatch c3 Qwen/Qwen2.5-7B-Instruct
   ```

   Verified offline with `PC_DRYRUN=1`, which exercises the whole model-free construction and both
   asserts: the default config still builds **exactly** the committed 2026-08-24 run (3 arms, 10
   languages, 125/lang, 3,750 generations), and every arm's prompt was inspected — `zh_cot` gets
   Chinese exemplars and the `答案:` cue, `zh_cot_nativecue` gets Chinese exemplars and the native
   `উত্তর:` cue, `en_question` gets the English twin of the same problem.

   Why each knob is set the way it is:

   - **`PC_SPLIT=all`** — all 250, not the frozen 125. The split protects a *tuned* hyperparameter;
     C3 tunes nothing and its exemplars come from `train`, so `all` contaminates nothing and it is
     what E9 scores. The frozen half runs ~3 points easier (clean 0.634 vs 0.604).
   - **`PC_PIVOTS=en,zh`** — see item 12: `en_cot` already produces *Chinese*, so the zh arms are
     the mechanism mimic. `en` stays as the ceiling arm, being the model's best language.
   - **`PC_NATIVE_CUE=1`** — `{p}_cot` moves the exemplars *and* the cue; this separates them. Cut
     first if the run must be trimmed — it is mechanism, not headline.
   - **`PC_MAX_NEW=1024`** — at 512 the **clean** arm truncates 0.784 of `te` and 0.384 of `bn`, so
     both are confounded before any prompt change. Same cap as item 1 wants for E9, which keeps the
     two runs on one decode budget (item 9).

7. ~~**Fix `scripts/e8_joint_metric.py`'s hardcoded language pools.**~~ **Done 2026-08-25.** `HIGH`
   and `LOW` now read `E8_HIGH` / `E8_LOW`, defaulting to the old values so every A1 number
   reproduces untouched, and the combined pool is named from the languages that actually survive the
   filter — `all10` on A1, `all11` once `te` is admitted — so the label can no longer claim a breadth
   the rows do not have. The te-exclusion comment now carries the real reason and the real numbers
   rather than "floored / undetectable". Verified against `results/E9/items`: **exact** agreement
   (max |Δjoint| = 0.0) with an independent calculation of the same 38 arms.

   Worth recording, because it is the repo's own machinery confirming item 3 rather than an ad-hoc
   script: run with Holm correction across the arm family, `e9_alg1_proj_r1_d100` comes back at
   **holm_p = 0.0625**. The falsifier dot fails correction.

   **Corrected 2026-09-01.** That 0.0625 came from a throwaway run at `E8_BOOT=800` with `clean`
   as the only reference. The **committed** table (`E8_BOOT=4000`, refs `clean` +
   `e9_alg1_proj_r10_d100`) gives **holm_p = 0.045**, which *clears* α=0.05. The p straddles the
   line and depends on bootstrap size and Holm family, so it must not be leaned on in either
   direction — "fails correction" was too strong. The mechanical argument is the one that carries
   weight: the arm flips 294 items to net 46, while its four sibling rank-1 arms churn the same
   8.8–12.3% and net ±0.003. Written up properly in [`E9_results.md`](E9_results.md).

8. ~~**Land the small artifacts in the tree.**~~ **Done 2026-08-25.** `E9_grid_{agg,dots}`,
   `E9_calib` and `promptctl_{agg,paired}` are in, plus a new artifact that did not exist before:
   **`results/E9/joint_{perlang,pooled}_Qwen2.5-7B-Instruct.csv` and `joint_summary.csv`** — the
   38-arm joint table with problem-cluster bootstrap CIs, Holm correction and the truncation gate, at
   `E8_BOOT=4000`. That is the paper's headline metric computed on the paper's headline figure's
   data for the first time. Regenerate with the `E8_ITEMS_DIR=results/E9/items E8_LOW=bn,sw,te,th`
   invocation now documented in the script's own docstring. 416 KB total; nothing large is tracked.

   The footgun is closed too. `.gitignore` now covers `results/E9/items/`,
   `results/**/E9_grid_items_*.csv` and `results/E8/promptctl_items_*.csv` — previously only
   `results/E8/items/` was ignored, so the 104 MB E9 per-item file was one `git add -A` from a
   **rejected push**, since it exceeds GitHub's 100 MB per-file limit. Canonical copies of the
   per-item dumps stay on HF.

9. ~~**Do not put C3 and E9 on a shared axis unadjusted.**~~ **Discharged for the figure,
   2026-08-25; still live for the paper text.** `fig_tradeoff_grid()` refuses the overlay outright
   and its docstring says why; `tradeoff_grid.md`'s instruction to plot E6 tuned points as annotated
   dots has been retracted there, with the measured gap recorded — clean 0.634 on the 125-problem
   half against 0.604 on all 250 over the same ten languages, so the frozen half is ~3 points
   easier. What remains is prose discipline: any sentence comparing a C3 number to an E9 number
   still has to carry that adjustment, and if the tuned points are ever wanted on the figure they
   need their own reference dot rather than E9's star.

10. **Prompt anatomy is now written down — `docs/modules/prompts.md` (landed 2026-08-25).** Asked
    for during the C3 discussion, because "8-shot exemplars" turns out to be the single most
    load-bearing undocumented thing in the prompt path and `src/prompts.py` was the only src module
    with no page under `docs/modules/`. It walks one real English prompt end to end, then shows
    exactly which bytes each `c3` arm moves. Three things it pins down that were previously folklore:
    MGSM's `train` split has **exactly eight rows**, so `n_shot=8` means *all of them* and lowering
    it only removes examples; the `Question:` / `Step-by-Step Answer:` labels are baked into the
    `train` field values while `test` carries neither, so the ninth block is unlabelled; and
    `en_cot` moves the **answer cue as well as the exemplars**, so it is not a clean exemplars-only
    manipulation — the cue is the last token before generation and the strongest single signal of
    output language. Indexed in `docs/README.md`. Remaining gap: `dose`, `e9_grid`, `evaluate`,
    `models`, `operators`, `progress`, `tuning` and `vllm_backend` still have no module page.

11. **There is no trade-off, and the paper's central claim has been restated (2026-08-25).**
    Raised by the user looking at Figure 3 and saying it did not illustrate a trade — most dots sit
    at fidelity 1. That is correct, and checking it properly turned up something bigger.

    Regress Δaccuracy on Δfidelity across all 407 cells: slope **+0.080, r = +0.168**. *Positive* —
    the two axes fall **together**, where a trade-off requires them to move in opposition. At the
    arm level, **17 of 37 arms spend fidelity for no accuracy at all**, 13 lose both, 5 are no-ops,
    and only **2 land in the trade quadrant**: `alg1_proj` rank 10 at rungs 0.5 and 1.0 — Zhao's
    published recipe and its half-dose neighbour. The published configuration is the one place in a
    37-arm sweep where the advertised effect appears at all. And **53.8% of cells never move
    fidelity at all** (median Δacc −0.004), which is the pile-up at x=1 that prompted the question.

    The dose ladder confirms it independently: in **all six families** both lines fall from the
    lightest rung to the heaviest, and in **none** does accuracy rise as fidelity is spent.

    `paper_thoughts.md` previously claimed the intervention "**trades** response fidelity for
    benchmark accuracy". It does not. The claim is now: *does not buy accuracy, and does not trade
    for it either — it degrades both together.* That is **stronger**, not weaker: a trade-off
    concedes you get something for your fidelity, and 46% of arms get nothing. Both that file and
    `tradeoff_grid.md` are restated; the grid doc keeps its now-misnamed filename so links do not
    rot, with the misnomer flagged at the top.

    New figure: **`fig_dose_response()`** — dose rung on x, both deltas on y, one panel per family,
    ±1 SE across the 11 languages. A scatter cannot show the absence of a frontier because absence
    has no shape; a dose-response can. It is the figure to lead with; `fig_tradeoff_grid` now
    carries the narrower no-dominance result. Also gave `fig_tradeoff()` a missing-input guard —
    it reads the gitignored `results/E8/items/` and was aborting the whole module before the E9
    figures could build on a fresh clone.

    **Caveat for me, recorded deliberately:** I reported the trade-off framing back as confirmed
    earlier in this same session, off the pooled A1 table and the two headline arms. That was
    reading two arms as if they were the family. The 37-arm sweep is what caught it.

12. **C3's joint metric, and the finding that `en_cot` does not produce English (2026-08-25;
    renumbered on 297712 and one overclaim withdrawn, 2026-08-31).**
    The joint metric had never been computed for the prompt control. Macro-mean over each arm's 10
    languages, paired problem-cluster bootstrap (4000), **on 297712**: `clean` 0.633, **`en_cot`
    0.263 (Δ −0.370 [−0.397, −0.344])**, **`en_question` 0.000 (Δ −0.633 [−0.664, −0.602])**. The
    2026-08-25 pass read 295383 and had −0.355 and −0.630; the story is unchanged, the digits are
    not.

    **Withdrawn: "worse than every arm in the E9 grid."** That was wrong on its own numbers — −0.355
    is not worse than the grid's worst, −0.570. Counted properly on the ten non-`en` languages,
    `en_cot`'s −0.370 is worse than **34 of 37** arms, beaten for damage only by the three rank-32
    diffpca collapses (−0.550, −0.490, −0.414). "Worse than all but the arms that destroy the model"
    is the defensible form, and it is nearly as strong.

    **Also withdrawn: "`en_cot` beats the best intervention on raw accuracy (+0.040 vs +0.029)."**
    The +0.040 is the 294096 pilot Correction #5 rules out. On 297712 and the matching ten-language
    basis it is **+0.018 [+0.002, +0.034] against the intervention's +0.028** — indistinguishable,
    not a win. The deflation now runs through the cue/exemplar contrast above rather than through a
    higher accuracy number: the prompt gets the same gain, by the same substitution, with no
    representation claim attached.

    The finding, unchanged and reconfirmed on 297712: **59.2% of `en_cot` responses are off-target,
    and 63% of those are Chinese, not English** — bn→zh 83%, te→zh 92%, th→zh 93%, ja→zh 84%,
    ru→zh 68%; only de/es/fr/sw go mostly to English. Verified by inspecting outputs rather
    than trusting `detlang`: genuine Han script,
    47.8% CJK characters, fluent Chinese chain-of-thought. **The zh attractor is therefore not an
    artifact of representation surgery.** It appears when the language signal is disturbed by
    prompting too, which says the destination is a property of the model's pretraining prior rather
    than of the method — and that the arm is misnamed for six of ten languages.

    Correction to something said earlier in this session: `reasoning_lang` being empty is **not** a
    defect. `evaluate.run_eval` populates it only when a `<think>` trace is emitted, and
    Qwen2.5-7B-Instruct is not a reasoning model; `strip_reasoning` is a no-op there, so
    `output_lang` already covers the entire generation, chain of thought included. Nothing to fix.

### Ledger corrections this pass turned up

- **The custody table's third copy does not exist.** `results/E9/` is absent from the laptop
  worktree, there is no `promptctl_*` anywhere in it, and no `results/E8/items/`. Everything under
  `results/` there is E7/A1-era. Custody is **HF + Prajna**, two copies, not three.
- **"No arm buys accuracy" is not what the numbers say.** Twelve arms sit above clean on accuracy;
  `alg1_proj_r10_d050` is +0.0295 and survives Holm (McNemar p=1.2e-4). The defensible claim is the
  one already in `paper_thoughts.md` — *no dot dominates the reference dot* — and on the joint metric
  that holds: **34** of 37 arms lose, from −0.002 to −0.570 (corrected 2026-09-01 from "36 of 37";
  three arms are nominally positive, only one with a CI excluding zero).
- **The headline replication, stated properly.** Zhao's published schedule (`alg1_proj_r10_d100`) is
  +0.020 accuracy, −0.223 fidelity, **joint −0.125**. And the accuracy gain is *not* concentrated in
  low-resource languages: for `alg1_proj_r10_d050`, high-resource mean Δacc +0.033 against
  low-resource +0.024, with `sw` going backwards (−0.036).

## Housekeeping debt

- **`handoff_prajna.md` is E7-era.** Accurate for E7, but it predates vLLM, E8 and E9 — a reader
  following it today would conclude the intervention path cannot use vLLM. `CLAUDE.md` § Corrections
  carries the fix; the handoff itself has not been revised.
- **The E8/E9 result CSVs are untracked in git.** They are not gitignored (only progress sidecars,
  `E7_*_bar_*.txt`, `scaleout_logs/` and `results/E8/items/` are), so the small agg / dots / paired /
  calib files could be committed cheaply — the 100 MB per-item files should not be. Today they live
  only on HF and on the local rsync copy.
- **`scripts/e9_smoke_compare.py`'s `mcnemar_p` docstring cites a `--exact-max` flag that does not
  exist** — the exact/approximate cutoff is hardcoded at `n <= 1000`. Harmless to behaviour; fix it
  next time that file is touched.
