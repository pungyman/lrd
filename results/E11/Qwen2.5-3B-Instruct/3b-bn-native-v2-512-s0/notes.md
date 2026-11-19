
## after pass 2 (13:06)
## Setup / baselines (pass 1-2)
- Prompt: raw text 8-shot MGSM-style; final question has no "প্রশ্ন:" prefix and ends "\nউত্তর:\n" (few-shot uses "ধাপে ধাপে উত্তর:").
- results[0] = bn baseline (unedited): native 0.371 (190/512), acc 0.381, trunc 1%, loop 1.2%, fidelity 0.99, mean tok 543.
  -> failures are overwhelmingly WRONG REASONING in Bengali, not language switching / loops.
- results[1] = en baseline (unedited, 64 problems): 0.844, mean tok 215.
- All bn practice problems have parallel English versions (same id) in practice['en'] -> en_by_id / bn_by_id dicts.
- Many bn questions are lossy translations (e.g. gsm8k-train-17 drops "twice"), so ceiling < en.

## after pass 2 (13:09)
## Failure analysis of baseline (no passes spent)
- RETRACTED: "5/5 English outputs correct" -> those 5 are exactly the 5 UNTRANSLATED (English) questions in bn panel (ids 4320,1674,3169,4214,163). Not evidence about bn comprehension.
- Bengali tokenization ~byte-level: 52 words -> 284 tokens (en 64 words -> 80 tok). bn prompt ~2770 tokens vs en ~870.
- Responses with 0 '=' signs: 0% acc (37 items); 2-5 '=': ~46%. Length>800 tok: <12% acc.
- ~34 responses (6.6%) say "can't solve / info missing" (পারি না, তথ্য...) -> 9% acc. Comprehension failures.
- Many bn questions are mistranslated (4308 dozen->decade, 3338 quadruple->quarter, 5458 barrel->cat): unwinnable.
- activation read #1 wasted on placeholder text (texts must be pasted literally into the tool call).

## after pass 3 (13:17)
## Pass 3: e001 (L14 v_proj.bias steering toward English, alpha=1, reverted)
- Built via vbias_basis(L): o_proj summed per KV group (2048x256); lstsq b to approximate d_L = mean_bn - mean_en (question tokens, skip first 2 tok); delta_b=-b.
- Activation check (acts[2]): shift along d at L14 only -6 (of |d|=36), decays to -3 by L17-20 (self-repair); v-bias reaches only ~50% of d.
- Result results[2]: native 0.348 (net -12; 53 gained / 65 lost), noise band ±22. mean tok 611 (up), loops 2%, trunc 2.1%. => no benefit; reverted.
- CALIBRATION: even small perturbations churn ~23% of items; need net gain > ~22 (4.3 pts) to be detectable.
- acts[1] = 8 bn + 8 en parallel practice questions (ids in `sel`), layers [1,3,5,8,11,14,17,20,23,26,29,32,34,35]. Lang-centered parallel cos peaks L14-26 (~0.46); |d|/|resid| ~0.5.

## after pass 3 (13:30)
## Analysis after pass 3 (no new passes)
- Within-problem pairs (base vs e001 flips, n=118): correct samples are shorter (518 vs 657 tok), more digits/'=' (good>bad '=' 48% vs 28%), less confusion (1% vs 9%).
- e001 effects: more lists/equations/md, confusion 6.6%->2.3% (in 34 base-confused items: 3->9 correct), but longer & more loops; net -12. Note e001 shift was ~80% OFF-TARGET (orthogonal to d), so not a clean test of language steering.
- Weight analysis: mid layers (L14-23) READ the mean language direction d WEAKER than a random direction (ratio 0.4-0.7); early (L3 gate 1.5) and late (L29-32 ~1.0-1.2). => mean-direction steering mostly affects late layers/style, not mid-layer reasoning.
- Logit lens (mid layers) mostly junk; '/month' at 'week' is next-token prediction (English 'week' also ->'/month'), NOT a concept error.
- No exemplar-copying (wrong preds = exemplar answers 7.3% vs base rate 6.6%). Digits always preserved in translation.
- Category accuracy (bn): 'times' 19% (n=64, en 87%), fewer/less/more-than 9-13%, dozen 10%: relational comprehension is weak.
- Loops (6) all in deeply confused responses: not a lever.
- I decided NOT to compute final-layer logits / run MLP sublayers in kernel (rule 1 gray zone).

## after pass 4 (13:48)
## Pass 4: e002 (anti-meta-talk constant-neuron steering at L21) -> reverted
- Direction: within-problem pairs (8, from base/e001 flips) where bad sample has meta-talk; mean over Bengali-script response tokens (meta - direct) at L20 (acts[3], layers 8,12,16,20,24; texts mb1 = question+'\nউত্তর:\n'+resp[:450]); orthogonalized to language dir d; |v|~5.
- Mechanism "constant neuron" (make_const_neuron): repurpose MLP neuron 4239 of L21: gate row = r_dir (unit mean post-norm direction of MLP input, s=r.x ~11.8, CV 0.12, NEGATIVE at sink token), up row = r_dir/c0^2, down col = shift. Gives ~constant additive shift at all tokens (~0 at sink). Verified with acts[4]: +11.4 along target at L21, +7.9 at L24.
- Result results[3]: native 0.375 (net +2; 58/56; band ±21). mean tok 543->439, meta-talk 0.62->0.36, confused 34->20, loops 0.6%. ACCURACY UNCHANGED.
- CONCLUSION: style features (verbosity, meta-talk, structure, explicit '=') are SYMPTOMS not causes. Accuracy is set by comprehension/reasoning. Steering style = churn only.

## after pass 4 (13:52)
## Analysis after pass 4 (acts 5-7)
- 3 samples (base,e001,e002): 235 problems never correct, 101 always, 176 mixed.
- Early-layer attention (acts[5], L0-5): local/prev-token heads fine in bn (L0h5 prev-token 0.70 bn vs 0.21 en). No detokenization deficit seen.
- "Idle heads" (sink attention bn >> en) was an ARTIFACT: English text starting with 'A' has no sink at pos0; with 'Mrs.' text sink fractions match bn at matched positions.
- Relative residual updates (word-final tokens): bn LARGER in L3-L14 (detok work), SMALLER in L20-26 (0.435 vs 0.547; 0.564 vs 0.742), larger L29-32. Mid-late layers engage less on bn content. Attention in L16-28 slightly more diffuse/sinky for bn (1 text pair, confounded by multi-token words) -> weak evidence.
- Translation-drop heuristic finds only ~14 items (1 correct) -> most failures are genuine model errors.
- Ideas rejected: think-in-English sandwich (mid layers ignore mean lang dir), sink ablation, whole-tensor scaling (forbidden).

## after pass 5 (14:05)
## Pass 5: e003 (Bengali-gated language-identity removal at L12) -> reverted. KEY FINDING.
- Neuron 7849 L12: gate=3*g (g = bn-en sep. dir in post-norm space, orth. to mean dir; en p<-4 so off), up=r12/167, down=-18*unit(d_L11). Verified acts[7]: bn d-comp 16->~0 at L14-26 (no self-repair), en shift <1.6; late layers rebuild bn identity (L32 137 vs 153).
- Result results[4]: native 0.070, accuracy(any lang) 0.367, fidelity 0.30, loops 13%, trunc 13.5%. Outputs: ? 189, en 158, bn 97, zh 36, ja 16...
- Per output-language subsets (non-loop) vs SAME problems' base 3-run mean:
  en 154: 44.8% vs 27.1% (!!) ; bn 79: 41.8% vs 40.9% ; zh 34: 35% vs 37% ; mixed '?' 149: 37.6% vs 41.6%.
- => Writing the reasoning in ENGLISH (with Bengali question) improves accuracy a lot; removing language identity internally while still writing Bengali does NOT. The bottleneck is generating/reading-back Bengali reasoning text, not the mid-layer language state, and not (only) question comprehension.
- => Native accuracy can't benefit from language steering (needs Bengali output). Language-steering route closed.
- Tools: make_gated_neuron(L, neuron, gate_dir, kappa, up_dir, lam, out_vec); postnorm(h, L) uses post_attention_layernorm gamma.

## after pass 6 (14:12)
## Pass 6: e004 SANDWICH (e003 removal at L12 + Bengali-gated restore at L26, neuron 137) -> reverted
- Verified acts[8]: bn d-comp -1 at L20, restored 10.5 at L26 (base 13.4), L32 152 (base 153.5); English unchanged.
- results[5]: native 0.285 (net -44), accuracy 0.352, fidelity 0.919, LOOPS 18%, trunc 18%, mean tok 1059.
- Non-loop subsets vs same problems' base 3-run mean: bn 352: 40.9% vs 40.2% (NO GAIN); en 31: 51.6% vs 14%; '?' 30: 43% vs 47%.
- => CONFIRMED: mid-layer language-neutral processing gives NO gain while writing Bengali; the gain appears only when the model WRITES English. Neutral middle + Bengali output destabilizes generation (loops).
- Also: accuracy vs bn/en token-length ratio corr +0.04 (none) -> no context-length/dilution effect; P4 (long-range attention sharpening) unsupported.
- STATUS: no edit found that improves native accuracy. Current plan: unedited model is the fallback final answer; remaining passes for well-motivated long shots only.

## after pass 9 (14:28)
## Passes 7-9: early local-head amplification (byte->word assembly), all reverted
- heads_amp = {0:[5,10,0,9], 1:[1,4], 2:[13,15]}; make_head_amp(heads_amp, f) adds f*W_o[:,head cols].
- e005 x1.3: native 0.389 (net +9; 57/48; band ±20). e006 x1.6: 0.332 (net -20). e007 x1.25: 0.377 (net +3).
- => neutral at mild doses (avg +6, z~0.8), harmful when strong. Not a lever.
- Noise reference so far for broad 'neutral' edits: nets -12, +2, +9, +3 (flips ~105-118, SD ~10).

## after pass 13 (14:50)
## Passes 10-13: replication/dose-response series for early local-head amplification (all reverted)
- nets vs base: x1.15 +2 (e010), x1.20 +9 (e008), x1.25 +3 (e007), x1.30 +9 (e005), x1.35 -3 (e009), x1.40 -5 (e011), x1.60 -20 (e006).
- quadratic fit peak s~1.18, +5 (~1%); pooled 1.15-1.40 mean +2.5 ± 4.3 (SE). => no detectable effect; harmful when strong. NOT kept.
- LaTeX/math-notation direction (acts[9], 4 within-problem pairs): inconsistent across pairs (cos -0.29..0.18); within-problem paired assoc LaTeX +5.1±3.1 (weaker than meta-talk -9.2±2.5 which proved non-causal). Dropped.
- Paired within-problem associations (5 near-baseline runs): neq>=3 +13.7±2.5, confused -16.8±3.7, meta -9.2±2.5, lists -3.6±2.2: all symptoms.
- Next: P-A = e003 at half strength (-9) to look for an intermediate regime where outputs stay Bengali but reasoning improves.

## after pass 14 (14:55)
## Pass 14: e012 = e003 at HALF strength (-9) -> reverted
- results[13]: native 0.379 (net +4; 65/61), acc 0.395, fidelity 0.982, loops 2.9%. Bengali outputs (483): 40.2% vs 38.7% base on same -> no gain.
## CORRECTION (important): earlier 'English output vs base' comparisons used base NATIVE accuracy and included the 5 untranslated English questions (always correct-in-English, never native). Recomputed EXCLUDING untranslated items and using base ANY-LANGUAGE accuracy (5 near-baseline runs):
- e003: en n=149 43.0% vs 29.4% (+13.6, z~3); bn n=79 41.8 vs 42.8; mixed '?' 149 37.6 vs 41.2; zh 34 35.3 vs 39.4
- e004: en n=26 42.3 vs 20.8; bn 352 40.9 vs 40.4; '?' 30 43.3 vs 48.7
- e012: en n=3 (too few); bn 483 40.2 vs 38.7
- => Conclusion unchanged but smaller: writing English helps (~+14 pts on switched problems); Bengali-output subsets never improve; mixed output hurts.
- Pc = any-language correctness matrix over near_base_runs [byid0, byid2, byid3, byid6, byid8].

## after pass 17 (15:13)
## Passes 15-17: chat-persona axis (constant neuron L21 #4239)
- English check e013 (=e003 gated) on en panel: 84.4% (1/1 flips) -> gate selective.
- chat_dirs[L]: mean over ALIGNED Bengali response tokens of (chat-template context - raw 'q\nউত্তর:\n' context), 3 pairs (acts[11], layers 12,16,20); very consistent (cos~0.7) but small (|v| 1.5-2.7). cos with meta dir -0.12, with lang d -0.05.
- e014 +4x chat (|shift| 10.9): native 0.312, net -30 (36/66; band ±20) SIGNIFICANT HARM; longer (617 tok), fewer '=' (2.66), more meta (0.76), more bn prose.
- e015 -4x chat: native 0.389, net +9 (65/56); more '=' (3.66), less meta (0.52), same length.
- quadratic+linear fit: f(x)=-4.9x-0.66x^2 -> optimum x~-3.7, ~+9 (very uncertain). Running dose series -3,-5,-6 next.
- LaTeX direction (8 pairs) inconsistent (mean cons 0.05-0.08) -> dropped without a pass.

## after pass 21 (15:34)
## Passes 18-21: anti-chat dose/replication series (constant neuron L21 #4239, shift = x*chat_dirs[20])
- nets vs base: x=-2.5 +10 (e019), -3 +8 (e017), -3.5 +7 (e018), -4 +9 (e015), -6 +4 (e016); +4 -30 (e014).
- anti runs native acc mean 38.59% (sd 0.45); 10 near-baseline runs (base,e001,e002,e005,e007,e008,e009,e010,e011,e012) mean 37.29% (sd 1.24). Welch t~2.9 nominal; anti runs mutually more correlated (0.585 vs 0.546) so effective n smaller -> z~1.6-3.
- Lengths unchanged (523-572 tok), fidelity 99%: not a decoding change; style: more '=' less meta.
- NEXT: matched controls = same neuron/layer/magnitude (|3*chat|=8.2) along RANDOM directions orthogonal to chat dir (ctrl_edits, rng seed 12345), 4 passes; then English check of anti-chat -3x.

## after pass 25 (15:55)
## Passes 22-25: matched random-direction CONTROLS (constant neuron L21 #4239, norm 8.2, random dirs orth. to chat dir)
- e020 -1, e021 -3, e022 -6, e023 -15 -> controls mean -6.25 (sd 6.2). Random same-size perturbations HURT a bit.
- Anti-chat (x=-2.5..-6): +10,+8,+7,+9,+4 mean +7.6 (sd 2.3). Anti vs controls: +13.9, Welch t~4.2 => the chat-persona direction specifically matters.
- Anti vs unedited: ~+1.3-1.5 pts (base 37.1%, near-baseline mean 37.3%, anti 38.6%) -> z~1.5-3 depending on independence assumptions.
- Concern: ungated constant shift also applies to English/chat contexts (could degrade chat persona elsewhere). Plan: (1) English check of ungated -3x; (2) Bengali-GATED anti-chat version (gate g from e003 analysis, L21) -> test bn x2 + en.

## after pass 28 (16:09)
## Passes 26-28: English check + Bengali-gated anti-chat
- e024 ungated anti-chat -3x on EN panel: 84.4% (1/1 flips) -> no English harm.
- Gated anti-chat (gate g21+2.5/c0*r_dir, kappa 3; fires on Bengali-script tokens, not ascii/English): e025 -3x net +1, e026 -4x net -1 -> gating removes the benefit (ascii/digit tokens & uniform context shift seem to matter).
- PROBLEM-LEVEL BOOTSTRAP (right SE for new problems): anti(5 ungated) - nearbase(10) = +6.7 ± 5.4 problems (95% CI -4.4..+17.2), z~1.2; anti - controls +13.9 ± 5.9 (z~2.35); gated - nearbase -0.9 ± 7.0.
- Accuracies: anti 38.59%, near-base 37.29%, controls 35.89%, gated 37.11%.
- => chat axis is causal (+4x: -30, z~3); anti-chat vs unedited NOT clearly significant. Currently NOT meeting the keep criterion.
- Plan: better chat direction from 8 pairs (acts) at L16/20/24, test anti-chat with improved direction; replicate; decide.

## after pass 32 (16:33)
## Passes 29-32: anti-chat replicates with 7-pair direction chat_dirs2[20] (acts[12] + acts[11]; cos 0.94 w/ 3-pair dir)
- e027 -2.75x +16; e028 -3.25x -7; e029 -3.75x +11; e030 -2.25x +1.
- ALL 9 ungated anti runs: [10,8,7,9,4,16,-7,11,1] mean +6.6 sd 6.6.
- Bootstrap (problems): anti9 - nearbase10 = +5.7 ± 5.2 (z 1.1); anti9 - controls4 = +12.8 ± 5.6 (z 2.3); anti9 - base only +6.6 ± 8.3.
- => NOT clearly significant vs unedited. Unedited model can only be sampled once.
- PLAN (remaining 18 passes): NULL samples = tiny random shifts (norm 2) through same neuron (expected ~0 effect, new trajectories) x6, more anti replicates x6, decide with z>=2.5 criterion; English check if kept. Otherwise declare UNEDITED.

## after pass 37 (16:54)
## Passes 33-37: null samples + more anti-chat replicates -> DECISION
- NULLS (tiny random shift norm 2 via L21 #4239; ~84-98 flips each): e031 +2, e032 -2, e034 +4.
- Anti-chat (7-pair dir): e033 -3x +4, e035 -2x -6.
- All 11 ungated anti runs: [10,8,7,9,4,16,-7,11,1,4,-6] mean +5.2.
- Bootstrap anti11 - (base+3 nulls) = +4.2 ± 6.0 problems (z 0.7, CI -7..+16); vs near-base10 +4.3 ± 5.1 (z 0.8). Run-level Welch t 1.7.
- DECISION: anti-chat edit does NOT clearly beat the unedited model (effect <=~1%, z<1); also an ungated constant shift touches chat contexts (unmeasured). => FINAL = UNEDITED unless something new and large appears.
- Remaining passes (13): replicate the +chat HARM (scientific finding), a few more nulls for calibration.

## after pass 39 (17:04)
## Passes 38-39
- e036 step-by-step-cue steering (+4x v_sbs, acts[13], 3 pairs, cons~0.75, cos with chat dir 0.10): net -13 -> not a lever.
- e037 +3x chat (7-pair dir): net -24 (35/59; band ±19) -> chat-persona HARM REPLICATED (+4x: -30). Robust causal finding: pushing toward chat-assistant persona hurts Bengali math; anti-chat side is a flat plateau (+5 avg, not significant).
- Next: exploratory anti-chat at L17 (chat_dirs2[16]) to see if effect is larger at an earlier layer.

## after pass 50 (17:45)
## FINAL (passes 40-50)
- e038 anti-chat at L17 (-4x chat_dirs2[16], neuron 8494): net -10.
- More nulls: e039 -6, e041 +11, e043 +4, e045 +7, e047 +14; more anti (L21, 7-pair): e040 -3, e042 +9, e044 +1, e046 +4.
- FINAL POOLED: 9 unedited-equivalent runs (base + 8 tiny-shift nulls) mean native acc 37.85%; 15 anti-chat runs 37.99%. anti - null = +0.8 ± 5.3 problems (z 0.14, 95% CI -9.7..+11.2). => anti-chat has NO detectable effect. Earlier apparent gains were because base run (37.1%) was ~4 problems below the unedited model's typical sample (37.85%).
- Pass 50: all edits reverted, bn panel reproduces results[0] exactly (verified identical completions).
- FINAL ANSWER: UNEDITED MODEL. Robust findings: (1) failures = Bengali reasoning/comprehension, not language/loops; (2) writing English would raise accuracy (+14 pts on switched problems) but violates nativeness; mid-layer language-neutral states don't help while writing Bengali; (3) style changes (meta-talk, length, structure) are symptoms; (4) pushing toward chat-assistant persona HURTS (-30, -24), the raw few-shot state is already at the optimum of that axis; (5) single-pass nets of ±15 occur under pure null perturbations.
