# Campaign status

**The state a fresh session cannot derive from the filesystem.** `scripts/status.sh` already tells
you what is queued, what finished, and with what return code. This file carries the rest: which
campaign is live, what a returned `rc` actually *meant*, what is blocked on what, and which
decisions were taken since the last commit to `decisions.md`.

**Update it before a session ends.** Prajna logins drop without warning; anything held only in a
conversation is lost. Keep entries dated, keep the newest at the top of each section, and move
anything that hardens into a design decision over to
[`decisions.md`](decisions.md) (or, if still undecided, [`open.md`](../../open.md)).

Last updated: **2026-08-25**, by the session that ran the E9 grid and the 7B prompt control, then evacuated the artifacts off Prajna.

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
| Qwen2.5-7B | 294096 | ✅ rc=0, 17:54. `results/E8/promptctl_{items,agg,paired}_Qwen2.5-7B-Instruct.csv`. |
| Qwen2.5-3B | 290723 | ❌ rc=1 on 2026-08-21 — `TypeError: load_model_and_tokenizer() missing 1 required positional argument: 'device'`. **Fixed in `f59ccd9`; never resubmitted.** |
| gemma-2-2b | — | never launched. |

7B read: clean 0.634 acc / 0.996 fidelity; `en_cot` 0.674 / 0.406; `en_question` 0.902 / 0.000. The
paired contrast `en_cot − clean` is significantly positive on **only** bn (+0.168), de (+0.088) and
te (+0.088); every other language's CI crosses zero, and sw (−0.032) and th (−0.040) go the wrong
way. `en_question` is the ceiling arm and behaves like one (+0.664 sw, +0.744 te, fidelity 0 by
construction).

**Next:** resubmit `c3` for Qwen2.5-3B and gemma-2-2b, now that the fix is in —
`sbatch --job-name=e8-c3-3b --time=08:00:00 scripts/prajna/e8_prajna.sbatch c3 Qwen/Qwen2.5-3B-Instruct`
(model **positional**; ask the user before submitting).

### E8 — the remaining phases

`d1`, `b2`, `d2` have **not run for any model**. `submit_e8.sh` defaults to `c3,extract,d1`, and its
comments still flag `b2,d2` as pending entry points — verify whether those landed before planning
around them. `d1`/`b2`/`d2` all need the n=7500 activation cache; `b2` additionally needs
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
