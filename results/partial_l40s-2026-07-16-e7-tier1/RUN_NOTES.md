# E7 tier-1 run notes — L40S single card, 2026-07-16/17 (TERMINATED EARLY BY USER)

## What this is
First (and only) model of the E7 non-thinking tier on a g6e.4xlarge-class SageMaker box
(1× L40S 46 GB, 16 vCPU, 124 GB RAM). **Qwen/Qwen2.5-1.5B-Instruct only.** Run killed at
01:47 UTC 2026-07-17 on user instruction (cost/schedule), mid rank-sweep. Models 2–7 never started —
the tier is **paused pending team decision** on time-vs-methodology trade-offs.

## Settings (trimmed budget, user-approved)
- `E5_TASKS=mgsm` (MGSM-only, all phases), n=7500 banked activation caches from
  `s3://echome-tts-project/LRD/h100-2026-07-11/activations` (thinking-OFF extraction; never re-extracted).
- `--n-dev-gen 50` (vs default 125), `--n-trials 20` (vs 40, optuna), `E7_RANK_GRID=5,10,15,30`
  (vs 11-rank full grid; artifact self-flags `grid_reduced`), `E7_RANK_SEARCH=coordinate`,
  `E6_LADDER_K=1`, eval batch `64/32768` (VRAM-derived default would be 32/16384).
- Dev/test discipline unchanged: test = frozen 125 items/lang, report-only. The unused 75 dev items
  remain dev (decision recorded: do NOT promote to test — split freeze / comparability / leakage-in-expectation).

## What completed (artifacts in results/, model-stamped `Qwen2.5-1.5B-Instruct`, timestamps Jul 16 12:33–Jul 17 01:47 UTC)
| phase | wall-clock | artifacts |
|---|---|---|
| P1 trough (nb04+extract_trough) | 4.5 min | `trough_*.json` (layer 16, rho=0.4781, measured at n=7500), E3 CSVs |
| P1 clean baselines (nb06) | 19 min | `E5_phase1_clean{,_agg}_*.csv` |
| alg1 tuning (nb07) | 2 h 18 m | `E5_phase2_alg1{,_agg,_searchlog}_*.csv` |
| DiffPCA head-to-head §2–3 (nb08) | ~5 h | `E5_phase3_diffpca{,_agg,_paired,_searchlog,_angular_vs_raw,_optuna_provenance}_*.csv` |
| rank sweep §4 (nb08) | KILLED at 5/11 langs | **NO artifact** — per-lang results lived in kernel memory; nothing written |
| r*/Holm/frontier §4a–5, nb09, P4 (e6_phase2) | NOT RUN | none |

## Headline read so far (H2, banked in `E5_phase3_diffpca_paired_*.csv`; delta = diffpca − alg1, tuned, test)
- Overall mean delta: **−0.020** (11 langs) → H2 "≥0 overall" fails.
- Low-resource pool (bn/sw/te/th): **0.000** (bn +0.008, sw +0.016, te +0.032, th −0.056) → "CI>0" fails.
- Per-lang CIs excluding 0: **te +0.032 [+0.008,+0.064] pro-DiffPCA** (pre-Holm); **de −0.104 [−0.176,−0.024] pro-alg1**.
- **This is the E7 doc's own predicted H2 fail-branch at 1.5B/3B scale** ("deferred to the 7B+ operating point") — an expected null, recorded as a result.
- **Fidelity finding (favourable, G3-relevant): diffpca_tuned response_fidelity 0.991 vs alg1_tuned 0.684** —
  alg1's tuned accuracy is partly bought by output-language collapse on ~1/3 of responses; DiffPCA's is not.
- Flag: `mgsm/ru: alg1 argmax at dose ceiling {lam_high: True}` (dev-side grid-boundary hit, recorded by design).
- Caveat: all under the trimmed tuning budget — λ* noisier than the H100-era protocol.

## Measured costs (calibration for the team's planning)
- Tuned arm × language ≈ 10 min (fast lang) to 60+ min (floored lang: bn/sw/te/th generate to the 512 cap).
- Rank sweep per lang (4 ranks × 2 arms, coordinate, 50 dev): fast ≈ 55 min, bn ≈ 131 min → full sweep ≈ 11–12 h.
- Model 1 projected total (trimmed): ~27–30 h. Untrimmed projection was 60–75 h. Tier-of-7 on one L40S: ~10–13 days trimmed.
- ~180k full math-problem generations per model is the structural cost driver: 11 langs × ~15 tuned cells × ~20 trials × 50 dev + 125-item test reads.

## Options tabled for the team (none applied)
1. Multi-box sharding (zero methodology cost; wall-clock ÷ N).
2. `E7_RANK_GRID=10` on non-designated models (saves ~40% of a model; H2/H4/H5 untouched; H3 scoped to designated models).
3. `E6_POOL_DEV=lowhigh` for P4 (~72→18 tunes; per-group λ* on high-resource langs).
4. Deeper dev-budget cuts (`--n-dev-gen 24`, `--n-trials 10`) — noticeably noisier λ*.

## Ops gotchas discovered (cost one false start each — bake into any resume)
- **Launch with `source .venv/bin/activate`.** `python -m jupyter nbconvert` re-execs `jupyter-nbconvert`
  from PATH; unactivated, conda's stack (huggingface_hub 0.36) runs the kernel and crashes at
  `_configure_hf_http` (`set_client_factory` AttributeError). Suggested repo hardening: invoke
  `sys.executable -m nbconvert` directly in `e5_scaleout.run_notebook`.
- HF Hub had a partial outage 2026-07-16 ~08:20–08:40 UTC (504s from origin) — warm
  MGSM (handoff §4 loop) before burning GPU time; this driver has no warmup gate.
- Box had 297 GB free (< handoff's 350 GB floor): per-model cache pull + post-model delete instead of
  staging all 7 caches (caches stay banked on S3).
- No HF_TOKEN was ever installed → gemma-2-2b-it and Llama-3.1-8B-Instruct (gated) were queued last.

## To resume later
Fresh box: clone repo (branch `shaanil`), venv per handoff §4, `pytest -m "not slow"`, warm MGSM,
`HF_TOKEN` for the 2 gated models, then per model:
`source .venv/bin/activate && E5_TASKS=mgsm [EVAL_BATCH=64 EVAL_MAX_TOKENS=32768] E7_RANK_GRID=... \
 scripts/run_e7_singlecard.sh <model-id> --n-dev-gen 50 --n-trials 20`
Re-running Qwen2.5-1.5B re-runs ALL phases (not resumable). To get only its missing pieces: the rank
sweep needs nb08 (full re-run); P4 alone = `e6_phase2_behavioral.py` standalone (needs the 14.2 GB
cache re-pulled + trough json, which IS uploaded).
