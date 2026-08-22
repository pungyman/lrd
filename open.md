# Open questions

Live list of undecided questions. One entry per question: what we know, why it matters, what
would settle it. **Nothing here is a decision** — when one is made, move it to
[`docs/experiments/decisions.md`](docs/experiments/decisions.md) with the rationale and date.

---

## Q1 · Should we run the generative experiments on vLLM instead of HF?

**Status:** open. Raised 2026-08-20, while the first E8 job (C3 prompt control, Qwen2.5-3B) was
running on the HF path.

### What we know

- A vLLM backend **already exists** — `src/vllm_backend.py` plus opt-in routing in
  `src/evaluate.py` via `E5_ENGINE=vllm` — on the unmerged `e7-mgsm-results-2026-07-23` branch.
  Off by default; the HF path is byte-identical when the flag is unset.
- **It supports interventions**, not just clean generation: it applies edits from an
  `InterventionSpec`/`AffineSpec` inside the vLLM worker, and **fails loud** if a caller passes
  HF forward hooks without a spec — the exact "silently clean generation labelled as intervened"
  failure that Zhao et al.'s wrapper suffers from. That guard is the reason to trust the path.
- **Measured throughput** (`results/engine_parity_vllm_Qwen2.5-3B-Instruct.json`, Qwen2.5-3B):
  125 generations in **11.07 s** (en) and **28.4 s** (bn), 1455–1818 tok/s. Extrapolating to
  C3's 3750 generations gives ~10–15 min of generation plus a 1–2 min engine build, against the
  1.5–3 h estimated for the HF path. Roughly a 10x class speedup, and it applies to the hooked
  phases (D1, D2, B2) as well as the unhooked one (C3).
- `scripts/bench_vllm_vs_hf.py` and `scripts/prajna/bench_vllm.sbatch` exist on the same branch,
  so the comparison is already instrumented.

### Why it is not simply "yes"

1. **The engine provenance of the E8 analysis data is unverified.** The per-item CSVs behind every
   number in §4 of the workshop paper (`E6_phase2_items_<model>.csv`) carry **no engine column**,
   and the results branch contains a `results/merged/Qwen2.5-7B-Instruct_vllm_8lang/` directory —
   so at least some 7B results were produced under vLLM. If the six models are a mix of engines,
   the cross-model comparison in §4 has an engine confound in it *today*, and §3 of the draft does
   not state a decode engine at all. This matters most for **B2**, whose whole purpose is to
   compare against those arms: B2 must match whatever engine produced them.
2. **The vLLM context-window bug is entangled with Telugu.** `src/vllm_backend.py`'s own comment
   records that `max_model_len=4096` "silently zeroed every te generation", fixed by raising it to
   8192 (commit `1610c88`, followed by the `te` refill commits). Telugu is currently **excluded**
   from both resource pools on the grounds that it is floored or unclassifiable. If part of that
   flooring is a truncated-context artifact, the exclusion rationale in §3/§9 needs rewording and
   te may belong back in the analysis. Not yet verified whether the specific CSVs read by
   `scripts/e8_joint_metric.py` are the post-refill ones.

### What would settle it

- Trace the engine and te-refill provenance of the E8 item CSVs (CPU only; either clears the
  draft or finds a real problem in it). **Do this before switching engines mid-campaign.**
- Then: merge the results branch (needed anyway for §7's estimator panel), use vLLM for C3 on
  7B/gemma and for D1/D2, and pin B2 to the engine that produced the A1 arms.
- Record the chosen engine explicitly in the paper's §3 either way, and add an engine column to
  new per-item artifacts so this question cannot recur.

### Leaning

Yes for new/independent runs, no for anything compared against existing arms until provenance is
pinned. Speed is not the binding constraint on the Sep 15 deadline — engineering and writing time
is — so this is worth doing only where it is free (it nearly is) and safe (it is not yet).

### Partially settled (E9)

The **recurrence half is closed**: every new per-item row now carries an `engine` column, stamped at
the source in `evaluate.run_eval` and `vllm_backend.run_eval_vllm`, so no future artifact can lose
its engine provenance. `results/E8/items/*.csv` remains unstamped — the historical tracing job below
is still open, and B2 must still be pinned to whatever engine produced the A1 arms.

E9 runs on vLLM under the "yes for new/independent runs" branch: it is scored on all 250 problems
with its own clean reference, so it shares no evaluation set with the A1 n=125 arms and cannot
inherit their engine confound. Its `smoke` phase runs one language on **both** engines first
(`scripts/e9_smoke_compare.py`), which makes the 7B HF-vs-vLLM check a precondition of the grid
rather than a separate errand — and that gate also fails on a silent no-op, the failure mode the
`intervention_spec` guard exists to catch. E9 keeps `te` in at generation time and logs its
truncation rate against `E5_VLLM_MAX_MODEL_LEN >= 8192`, which is the direct test of whether te's
flooring was a context artifact.

---

## Q2 · Prompt tokens only, or prompt + generated tokens?

**Status:** open, and it is a **discrepancy in the reference work**, not just a design choice.
Raised 2026-08-20.

### What we know

- **Their paper says prompt-only.** Zhao et al. (2505.15257) Appendix F states they ablate
  activations only on the tokens in the prompt.
- **Their code does not.** `ForSteeringVLLM.generate_token` wraps the entire vLLM
  `self.model.generate(...)` call in `add_hooks`, so the hook fires on prefill **and on every
  decode step**. `steering_level="prompt"` only selects which hook path is installed; the `"all"`
  branch (a custom `create_llm`) is commented out and absent from the released code. Verified by
  reading the repo verbatim on 2026-08-13 (see the memory note *Zhao released code vs paper*).
- **We follow their paper, not their code — verified, not assumed.** `InterventionSpec.scope`
  defaults to `"prompt_only"` (`src/intervene.py:60`), `scripts/e6_phase2_behavioral.py:316` sets
  it explicitly, and `_layer_fn` enforces it with `if scope == "prompt_only" and h.shape[-2] == 1`
  — i.e. the edit is skipped whenever the sequence length is 1, which is exactly the decode steps.
  So **every E7/E8 number in hand is prefill-only**, editing all prompt positions and no generated
  ones. An `"all_steps"` scope exists and is unused.
- **`docs/theory.md` §"Scope of the intervention" is stale in BOTH directions** and should be
  corrected regardless of how this question is decided:
  1. *About their code* — it states their positions are "prompt-level", citing
     `steering_level="prompt"` and Appendix F. But their hook is installed by wrapping the whole
     `generate` call in `add_hooks`, so it also fires on each decode step (where `output[0]` is
     `(batch, 1, d)`, the single new token). Prompt-level is right about prefill and wrong about
     decode.
  2. *About our own code* — lines 236–240 assert that our projection hits every token position
     "on the prompt pass *and* every decode step". That has not been true since `scope` was
     introduced; the shipped default and the script that generated the analysed data are both
     `prompt_only`. The doc's justification for editing all *prompt* positions (a last-position-only
     ablation would leak, because earlier tokens keep their language component in the KV cache and
     attention reads it back) is sound and unaffected — it argues for all prefill positions, which
     is what `prompt_only` does. Only the decode-step half of the sentence is wrong.

### Why it matters

1. **Comparability.** This is one of the few remaining candidate explanations for our ~27% vs
   their 91.20% response fidelity. The language-ID instrument has been ruled out (E8 A2: their
   GlotLID is the *stricter* one), leaving λ-selected-on-test, the layer-index permutation,
   zero-shot vs our 8-shot prompt, the 512 vs 16384 token cap — and this. An edit that persists
   through decoding is a materially different intervention from one applied only to the prompt.
2. **It changes what the claim is.** Prompt-only says "represent the question differently, then let
   the model generate freely" — a clean causal statement about the question's representation.
   Persisting through decode says "continuously steer generation", which is a different mechanism
   and arguably a different paper. Our language-substitution finding may behave differently under
   the two: continuous steering could either drive harder toward English (worse fidelity) or hold
   the target language (better), and we do not know which.
3. **It is cheap to test and it pairs naturally with D2.** Both Q2 and the D2 layer-permutation
   A/B are "what does their code actually do, and what does it cost" experiments on the same
   model and bands, so one job can carry both arms.

### What would settle it

A 2x2 on one model (Qwen2.5-7B or the local 3B), identical bands and λ:
`{prompt_only, all_steps} x {matched layers, their 2a+1 permutation}`, reporting accuracy,
response fidelity, and the joint metric. The `all_steps` scope already exists in
`src/intervene.py`, so no new intervention code is needed — only a driver. That single run answers
Q2, delivers D2, and quantifies two of the four remaining explanations for the fidelity gap.

**Also actionable independently of the experiment:** correct the two stale claims in
`docs/theory.md` §"Scope of the intervention" (above). They currently mis-describe both
implementations, and §8 of the workshop paper will cite this scope question.

### Leaning

Keep `prompt_only` as the paper's primary setting — it is what their *paper* describes, it is the
cleaner causal claim, and it is what all our existing numbers use. Report the prompt+decode arm as
the faithful-to-their-code comparison in §8, and state plainly which of the two each cited number
comes from. Do **not** silently switch the primary setting; the existing results would all need
regenerating.
