# Cluster run-plan — diffPCA head-to-head + operator eval (LRD)

**Written 2026-07-12** on the H100 box before it was released. Turnkey handoff for running the
E5 diffPCA head-to-head (nb08) and E6 operator comparison (e6_phase2_behavioral) on a rented
cluster (baseline target: **AWS g5.12xlarge**). Branch `shaanil`.

## 0. Where everything is
- **Activation caches (the reusable substrate):** `s3://echome-tts-project/LRD/h100-2026-07-11/activations/`
  — one `acts_<model>_n7500_stratified-s0.pt` (fp32, per-language last-prompt-token residuals,
  `(7500, n_layers, d)` × 11 langs) + `.meta.json` sidecar (indices/labels) per model.
- **This code:** git bundle at `s3://…/git/lrd-shaanil.bundle` (`git clone` it). Key fix already in:
  `extract.py` routes through `build_chat_inputs` (thinking-OFF extraction). See §3.
- **Notes/memory:** `s3://…/notes/` (this box's session memory, same decisions as here).
- Langs (all caches, alphabetical): `bn de en es fr ja ru sw te th zh` (low-resource: bn sw te th).

## 1. Banked caches — 13 models, 8 families, all n=7500 thinking-OFF extraction

| Model | Family | Layers×d | Cache | Thinking? |
|---|---|---|---|---|
| Qwen2.5-1.5B-Instruct | Qwen2.5 | 28×1536 | 13.2 GiB | no |
| Qwen2.5-3B-Instruct | Qwen2.5 | 36×2048 | 22.7 GiB | no |
| Qwen2.5-7B-Instruct | Qwen2.5 | 28×3584 | 30.8 GiB | no |
| Qwen3-1.7B | Qwen3 | 28×2048 | 17.6 GiB | **yes** |
| Qwen3-4B | Qwen3 | 36×2560 | 28.3 GiB | **yes** |
| Qwen3-8B | Qwen3 | 36×4096 | 45.3 GiB | **yes** |
| Llama-3.1-8B-Instruct | Llama | 32×4096 | 40.3 GiB | no |
| Mistral-7B-Instruct-v0.3 | Mistral | 32×4096 | 40.3 GiB | no |
| Phi-3.5-mini-instruct | Phi | 32×3072 | 30.2 GiB | no |
| gemma-2-2b-it | Gemma | 26×2304 | 18.4 GiB | no |
| GLM-Z1-9B-0414 | GLM/Zhipu | 40×4096 | 54.1 GB | **yes** (reasoning) |
| DeepSeek-R1-Distill-Qwen-7B | R1-distill | 28×3584 | ~33 GB | **yes** (reasoning) |
| DeepSeek-R1-Distill-Qwen-14B | R1-distill | 48×5120 | ~81 GB | **yes** (reasoning) |

7 non-thinking + 6 reasoning. Llama has NO massive activations (86×); GLM-Z1 has moderate (345×,
< 1000× threshold → angular diffPCA fit stays robust). Qwen 7B+ have the ~1000×+ pathology (angular
fit is the guardrail; keep `diffpca_subspace(angular=True)`).

## 2. Thinking-mode PROTOCOL (Zhao et al. 2505.15257 — MUST follow)
- **Extraction (MATH corpus) = thinking OFF.** Single forward pass, last prompt token. All banked
  caches already comply — do NOT re-extract. (Reasoning models whose template can't disable
  thinking — GLM-Z1, R1-distill — end at `<think>`; single pass = no reasoning, still valid.)
- **MGSM eval = thinking ON for reasoning models** (Qwen3, GLM-Z1, R1-distill), **intervention on
  PROMPT tokens only.** Paper: "for the Qwen-3 series, we employ the Thinking mode."
- Non-reasoning models (Qwen2.5, Llama, Mistral, Phi, Gemma): direct-answer eval, **≥512 tokens**
  (repo default). **Do NOT use 256** — it was a pilot speed hack and risks *differential*
  truncation across arms: aggressive alg1 ablation makes output longer/ramblier → clipped before
  the final answer more often than gentler diffpca → **biases the paired delta toward diffpca**
  (i.e. toward the hypothesis). Use a cap high enough to never truncate a legitimate CoT; ~1024–2048
  is "effectively unlimited" for MGSM and runaway-safe (a hard ceiling stops one non-terminating
  ablated generation from running the whole batch to the 128k context). Same caution applies when
  capping reasoning-model tokens for speed (§6 lever 2) — for the head-to-head, err high.

## 3. Code changes needed before the eval run
1. **Prompt-only intervention on the generative path is ALREADY DONE** — `intervene.py`
   `scope="prompt_only"` (default) edits only the prefill (seq>1) and passes through decode steps
   (seq==1) → reasoning trace + answer untouched. No change needed.
2. **Thinking-ON eval (the one real change):** `evaluate._run_generative` calls `build_chat_inputs`
   which hard-codes `enable_thinking=False`. Add an `enable_thinking` param threaded
   `run_eval → _run_generative → build_chat_inputs`; pass `True` for reasoning models, keep `False`
   (default) for extraction and non-reasoning eval.
3. **Token cap:** set `E5_MAX_NEW_TOKENS≈1024–1536` for reasoning-model eval (P95 of MGSM traces;
   4096 is a wasteful ceiling). Non-reasoning stays 256. EOS early-stop already on.
4. **Answer parse:** for reasoning models, strip everything up to and including `</think>` before
   `scoring.extract_mgsm_answer` (else it grabs a number from the reasoning trace).
5. Qwen3 preliminary E5/E6 eval numbers were run thinking-OFF (off-protocol) → **redo thinking-ON**.
   Extraction caches are unaffected.

## 4. The eval grid (what "diffPCA head-to-heads + operator comparisons" means)
- **nb08 (E5 P3, diffPCA head-to-head):** subspaces alg1, none, diffpca, pooled, random — rank-matched
  (r = n_langs−1 = 10), each λ-tuned, paired vs clean on MGSM. → `E5_phase3_diffpca_paired_*`.
- **e6_phase2_behavioral (E6, operators):** clean, alg1, leace, wiener, shrink — 4 tuned + clean.
  → `E6_phase2_paired_*`. (Operator estimator build ≈ 20–40 min CPU/model, overlaps GPU.)
- Per model ≈ 8–9 arms; each tuned arm = dev λ-search (coordinate over λ_mid×λ_high) + final
  MGSM eval (250×11 = 2,750 gens). The λ-search is ~40% of the cost.

## 5. g5.12xlarge sizing + timing (4× A10G 24 GB, decode-bound, ~3–5× slower than A100/H100)
- **Fit:** ≤9B (bf16) → one model per A10G (data-parallel, one model/GPU). **14B (R1-14B, ~28 GB
  bf16) does NOT fit one A10G** → 4-bit quant (fits one, faster; validate clean baseline) or
  device_map across 2 GPUs.
- **Per-model wall (1 A10G):** non-thinking ~1–1.5 hr; reasoning 7–9B ~6–9 hr; R1-14B ~12–16 hr.
- **Full grid, 4-GPU data-parallel:** non-thinking 7 → ~2–3 hr; reasoning 6 → ~12–16 hr;
  **total ≈ 15–20 hr.** Plus one-time S3→instance cache pull (~450 GB, ~1–2 hr).
- **Trimmed (see §6) ≈ 4–7 hr total.**

## 6. Efficiency levers (biggest first)
1. **Don't re-run the full λ-search per model** — reuse tuned λ* (or coarse 3-pt grid), subsample
   dev to ~100/lang. ~40% cut.
2. **Cap reasoning tokens at ~1,024** (not 4,096). ~halves reasoning cost.
3. **4-bit the 14B** → fits one A10G, frees 2 GPUs, faster decode.
4. **Data-parallel (CUDA_VISIBLE_DEVICES), not tensor-parallel** — one model/GPU; only shard the 14B.
5. Keep length-bucketed batching; `E5_EVAL_BATCH≈16–32` for 7–9B at long context.
- **Ceiling caveat:** intervention arms are forward-hook-based → stuck on HF `generate` (no vLLM
  speedup). If reasoning-model eval is the critical path, one **A100/L40S** decodes 3–5× faster and
  dissolves the 14B fit — rent it just for Qwen3/GLM-Z1/R1, leave the non-thinking sweep on g5.

### Suggested 4-GPU shard (one pass)
- GPU0: Qwen2.5-{1.5,3,7}B + Gemma-2b (non-thinking, fast) → then Qwen3-1.7B
- GPU1: Llama-8B + Mistral-7B + Phi (non-thinking) → then Qwen3-4B
- GPU2: Qwen3-8B + GLM-Z1-9B (reasoning)
- GPU3: R1-7B (reasoning) → R1-14B (4-bit, or grab GPU2+3 when free)

## 7. Model access map (from the box, HF user `rooshil5`) + gotchas
- **Ungated / pullable:** Llama-3.1-8B, Mistral-7B-v0.3, Phi-3.5-mini, Qwen (all), GLM-Z1-9B-0414,
  DeepSeek-R1-Distill-Qwen-7B/14B (native `Qwen2ForCausalLM`), unsloth/gemma-2-* mirrors.
- **Gated (need license):** Llama-3.2-3B, google/gemma-2/3-*, CohereForAI/aya-*. Ungated Llama
  mirror if needed: `NousResearch/Meta-Llama-3.1-8B-Instruct`.
- **Do-not-use unmodified:** `internlm2_5-7b-chat` (needs `trust_remote_code=True`, hard-crashes);
  `Yi-1.5-9B-Chat` (gen_config eos=2 vs template `<|im_end|>`=7 → silent MGSM overrun; fix EOS first).
- **Highest-leverage next model (gated):** `google/gemma-3-4b-it` — only model officially covering
  all 4 low-resource langs (bn/sw/te/th) = the H3 crux. Needs a Google license accept AND a
  multimodal loader tweak (it's `Gemma3ForConditionalGeneration`; grab the text tower).
  Direct-answer GLM sibling if a thinking-OFF GLM rung is wanted: `THUDM/GLM-4-9B-0414`.

## 8. First-run sanity (every new model — this catches the silent-floor bug)
Run clean MGSM (zero-shot) on a few langs; confirm high-resource (en/de/es/fr) clears ~0.4 before
trusting any delta. This is exactly how the Qwen3/Llama pipeline was validated on the box
(Llama-3.1-8B smoke: hi-resource mean 0.592). A floored baseline = template/parse mismatch, not a
real result.
