
## after pass 2 (13:06)
## Baselines (passes 1-2, no edits)
- results[0] = bn unedited: native_acc 0.371 (190/512), acc 0.381, fidelity 0.990, trunc 0.010, loop 0.012, mean tokens 543.
- results[1] = en unedited: native_acc 0.844 (54/64), mean tokens 215.
- Prompt = raw text, 8 Bengali worked examples ("প্রশ্ন: ... / ধাপে ধাপে উত্তর: ... উত্তর হল N।"), then the bare question + "\nউত্তর:" (no "প্রশ্ন:" prefix; cue differs from the shots). ~2770 tokens for bn.
- 5 of 512 bn-panel questions are actually untranslated English (idx 79,207,379,384,444): model answers in English, all 5 correct but not native.
- Failure picture (bn): 278/317 failures never mention the gold number anywhere -> real comprehension/reasoning failures, not extraction. Accuracy falls with answer length (<300 tok: ~58%; >700 tok: ~15%). Model ignores few-shot concise format, writes verbose assistant-style Bengali (LaTeX, lists), often garbled Bengali; mis-parses relations (X-er theke N beshi, dwigun, ek choturthangsho). Many problems are machine-translated badly (dozen -> "দশমিক"/"দশক", crate etc.) = unfixable ceiling.
- Scorer 'how' categories: keyword / final-new / last / final-result / final-latest / none.

## after pass 2 (13:30)
## Analysis so far (reads 1-3, no forward passes spent)
- activations tool: texts must be typed literally in the call (no variable refs) -> full 8-shot bn prefix costs ~2.4K chars per text; keep texts short. NOTE few-shot bn prefix uses precomposed U+09DF/U+09DC; panel questions use decomposed (য+়).
- Kernel refuses code containing the substring "held" + "out" (rule screen) - avoid that word in code.
- acts[0]: tiny format test. acts[1]: 8 texts all 36 layers: T0 = bn 8-shot prefix (decomposed-nukta variant, 2482 tok), T1 = en 8-shot prefix (750 tok), T2,T3 = bn Q + "\nউত্তর: " + model's correct bn CoT (panel idx 390, 111), T4,T5 = en Q + "\nAnswer: " + en CoT (en panel 53, 42), T6,T7 = bn Q of those + "\nউত্তর:". acts[2]: 8 problems x {bn Q, en Q} + "\nউত্তর: " + same correct English CoT (en-panel idx 33,6,53,42,46,3,52,29), layers [8,12,16,20,24,28,32,35].
- Logit-lens readout of layer-35 resid (final norm + tied unembedding) reproduces next-token dist (used for diagnostics only).
- Arithmetic is NOT the problem: ~1085 equations in bn completions, only ~1% truly wrong. Failures are wrong problem set-up (which numbers / which operations), e.g. sum-and-difference problems solved by blind addition; in English the model sets up algebra.
- Teacher-forced test (acts[2]): given a correct English CoT, digit tokens are predicted equally well after a Bengali question as after the English question (mean logprob ~ -0.01 both). Gaps only in wording tokens. => for clean problems the numbers/relations ARE retrievable from the Bengali question; suggests the bottleneck is reasoning while in "Bengali mode", not raw reading. (Weak evidence: teacher forcing gives the plan away.)
- Language geometry: mean(en tokens) - mean(bn tokens) is mostly token-identity. Cleaner "context language" direction dneu[L] = mean resid at neutral tokens (digits/punct/space) in en prefix minus same in bn prefix (acts[1] T1 vs T0). Norm ~15-18 in layers 8-24 (resid norm ~50-70), jumps to 34/56/124 at L27/30/33. Robust: cos 0.9+ across position subsets, 0.76-0.89 vs estimate from other short texts; position effect is orthogonal. cos(dneu[L],dneu[L']) ~0.8 for |L-L'|=4, ~0.6 for 8.
- Zero-shot format ("Q\nউত্তর:" without shots) makes the model predict short/direct answers for English Q -> cue-position contrasts must be taken WITH a few-shot prefix.
## Mechanism for constant-vector injection at block L (exact, all positions)
- GQA: 16 q-heads, 2 kv heads; q-head h uses kv head h//8; o_proj input = concat of 16 heads x 128. Attention rows sum to 1 => v_proj.bias adds a constant per head.
- make_inject(L,u,c): pick e = lowest-variance value-space direction (smallest eigvec of 2nd moment of W_V·LN(x) over sample tokens, std~0.15), set v_proj.bias += c*e, and o_proj += (u/c - W_O E e)(E e)^T/8 (rank 1), E = head-expansion [2048x256]. Realised constant = u (bf16 error ~4%, checked in kernel). c=16.
## Plan
- Hypothesis H1: model is in a "Bengali context mode" in mid layers in which its reasoning is worse; shifting residual along dneu (toward English context) in a window of mid layers, then restoring, may improve reasoning with Bengali output kept. First test E4: full-trajectory shift (no restore) -> does output flip to English and does any-language accuracy jump? (tests precondition of H1.)

## after pass 3 (13:44)
## Pass 3 (results[2]) — E4 diagnostic: full English-context shift, blocks 4..34, alpha=1 (edit e001, reverted)
- Injection machinery verified by read acts[3]: at L4 shift = dneu[4] exactly (cos .97, ratio 1.0); later layers ratio ~.95 along dneu plus large token-specific response (per-token deviation ~35 at L12).
- Result: fidelity 0.000 (all English), accuracy 0.025, loops 32%. Completions are fluent English about a HALLUCINATED problem (truck -> "truculent", candy...), i.e. the model can no longer read the Bengali question. => The Bengali-context signal along dneu in early/mid layers is NECESSARY for decoding Bengali tokens. Shifting question-token positions to "English context" destroys comprehension. E4 as designed is confounded (does not test bn-Q + en-CoT).
- New hypotheses: H2 = Bengali-context signal may be under-strength in the long mixed prompt; boosting it (negative alpha along dneu) in early layers might improve reading. E4' = apply English shift only at late layers (>=16 or >=27) so reading is intact, to measure P(correct | bn Q, English CoT).
- make_inject corrected: must account for existing bias component beta=e·b_v: db_v=(c-beta)e, w=u/c-(1-beta/c)W_O E e. trajectory_edit(L1,L2,alpha,remove) builds per-block increments of alpha*dneu.

## after pass 4 (13:56)
## Pass 4 (results[3]) — E4' diagnostic: English-context shift only blocks 20..34, alpha=1 (edit e002, reverted after)
- fidelity 0.000 (all English), accuracy 0.135, loops 15.6%. Model writes English and PARTLY reads the Bengali question (numbers, some relations) but garbles nouns ("glass"->"galleons", "tall cupboard"->"lummox's shelf") and loses details. So forcing English output on Bengali questions does NOT unlock English-level accuracy; "reason in English" is not a route (and output must be Bengali anyway). H1 (English mode) weakened.
- Other analysis (no passes): (1) gold-number-in-text failures are not extraction problems. (2) Within question-length / number-count strata, short answers are 50-70% correct vs 10-26% for long answers: rambling is a marker of confusion. (3) Mid-layer logit lens at Bengali word-final tokens shows correct concepts in English/Chinese (মোট->total/合计, অবশিষ্ট->remaining/剩, প্রতিদিন->/day,每隔) => word-level comprehension of common words is OK. (4) Cross-lingual word alignment (26 parallel words in few-shot text, centered): matched cos rises from 0.04 (L0) to ~0.39 at L14-24 (retrieval 92-96%), decays after L26 => shared concept space lives in L12-26; reading builds in L4-14. (5) Result-digit timeline (lens) identical bn/en.
- Typical failure = shallow set-up in Bengali ("63 eggs, Hannah found twice Helen's" -> 63*2; unit-rate problems; sum-and-difference), sometimes lexical ("এক চতুর্থাংশ" -> 4/3).
- Detection limit: noise band = 2*sqrt(gained+lost); for chaotic edits this is ~±24 problems (±5 pts). Need >5 pts or a low-churn edit.
## Next: dose-response on context-language signal strength (alpha*dneu, window blocks 4..24, removed at 25 so output-language layers untouched): alpha=-0.5 (more Bengali, H2) and alpha=+0.3 (slightly English, H1-lite).

## after pass 4 (14:27)
## H3 (cue equivalence) — tested by reads, REJECTED before spending a pass
- Observation: opening type of the Bengali answer predicts accuracy: meta-commentary start ("এই প্রশ্নটি…", "আমি…": n=70) 24% correct; "প্রথমে…" (n=90) 29%; grounded start = restating the question's subject (n=347) 42%; holds within question-length strata.
- Hypothesis H3: bare test cue "\nউত্তর:" (vs worked-example cue "ধাপে ধাপে উত্তর:") fails to trigger the worked-example answer mode. Read acts[5] (10 texts: 1-shot prefix + 5 questions x {bare cue, step cue}): cue-type difference u_L at the ':' position is extremely consistent (cos .97-.99 across questions), norm 6 (L4) -> 15-20 (L8-26).
- Built position-specific write (edit e003, reverted): block 11, generic self-attending head 0 (self-attn .65 everywhere, .73 at cue): detector k10 (bare-cue mean with top-500 background PCs + step cues + English cues projected out; fires ~0.9-1.15 at bare cue, bg std ~.03) -> W_V rank-1 into lowest-variance value channel e0 of kv group 0 (gamma=20); o_proj: 8 heads of group stop reading e0, head 0 reads it as gain*u11/gamma. Verified by read acts[6]: shift lands only at the bare cue (norm 19, cos .84 with natural step-bare difference, ratio .92), none at step cue / English "Answer:" cue; background perturbation ~1% at L11 (2-4% at L35). Conversion decays in later layers (ratio .5 at L16, .2 at L35) because later layers' natural difference comes from attending to the absent "ধাপে ধাপে" tokens.
- Premise check (read acts[7], unedited, 1-shot ctx, 4 questions x {bare, step} + dummy continuation; lens on 2nd byte = first letter of answer): step cue does NOT increase grounded openings (watermelon: subject-letter .34 bare vs .20 step; Robert .47 vs .41; Anna .72 vs .78; Easter .25 vs .44). And e003 lowered grounded prob on T2 (.81 -> .67). => cue type is not what drives meta openings. H3 dropped.
- Reusable machinery: build_sets2/build_detector2 (detector), group_channel (low-variance value channel per kv group), build_cue_edit (position-local conditional write through a self-attending head). Generic self-attending heads (self-attn elsewhere>0.6): L11h0, L12h13, L14h7, L14h9, L15h0(.9), L19h2, L20h8, L23h10, L26h3, L27h8(1.0).
## Next: sham/control pass (perturbation-only edit) to get a second quasi-independent sample per problem: measures test-retest noise, per-problem stochasticity, and within-problem effect of opening type on correctness.

## after pass 5 (14:34)
## Pass 5 (results[4]) — SHAM control (edit e004 = block-11 detector write into an unread value channel; ~1% perturbation at L11; reverted)
- native 0.385 vs 0.371 baseline: 46 gained / 39 lost, net +7. => pure resampling noise is about ±7-10 problems; tool's band ±18. Only 79/512 completions identical; median common prefix 116 chars.
- Test-retest: both correct 156, only base 39, only sham 46, neither 271. P(correct again | correct) ~0.8; P(correct | wrong before) ~0.15. Among 105 problems that diverged within 30 chars: 22/10/15/58.
- => Failures are largely STOCHASTIC: the model can solve many problems it fails; wrong samples derail after an arbitrary sampled Bengali token (nonsense phrase, dropped word like "আধ", hallucinated detail, occasional few-shot contamination ~1-2%). Per-token entropy in Bengali CoT ~1.5-2x English and answers are 2.5x longer in tokens (expected non-argmax samples per answer: bn 12-14 vs en 5-8 on short CoTs). Entropy is 31% at word-choice (first letter) positions, 36% at continuation bytes.
- Within flip pairs the correct sample is shorter only 56% of the time (length is a symptom, not a cause). GOOD vs BAD divergent word is equally often a copy from the question (40% vs 36%) => no simple "copy more" fix.
- Opening type barely changes between resamples (first tokens stable), so within-problem test of opening effect not possible.
- Sharpening the distribution would help but is out of scope (decoding change). Entropy-neuron style edits = same thing, excluded.
- Copy/induction heads (acts[4] attention): L20 h1 (.55), h3 (.41), h4 (.27), h7 (.18); L32 h7 (.41); L31 h15 (.23), h8 (.18); L32 h3 (.18).
## Next: H2 dose-response: alpha=-0.5 (more Bengali-context) on reading layers 4..19, removed at 20.

## after pass 7 (14:57)
## Passes 6-7 and reads (all edits reverted; active edits none)
- Pass 6 (results[5], e005): H2 = alpha=-0.5 along dneu (more Bengali) in blocks 4..19 with "removal" (+0.5*dneu[19]) at block 20. Network only kept -0.3 of the shift, so removal overshot: net +0.18*dneu at L20-24. RESULT: output flipped to ENGLISH on 74% of problems (fidelity 0.259), any-language accuracy 0.371 (= baseline). On the 376 English-output items accuracy 39.6% vs 36.2% (baseline bn) / 39.6% (sham bn) on the same items. => (a) output-language decision is fragile: +0.18*dneu at L20 flips it; (b) answering Bengali questions with English CoT gives the SAME accuracy as Bengali CoT -> generation language is not the bottleneck; reading the Bengali question (+ translation noise + sampling noise) is. English restatements show fuzzy lexical reading (pink->red, deer->hares, hat->clothing-ish) but relation words are rendered 70-90% (when not rendered accuracy ~0).
- Mid-layer lens at relation words is fine (দ্বিগুণ->加倍/toDouble, অর্ধেক->一半, বাকি->remaining/剩余, বেশি->than, প্রতিটিতে->each) => lexical "dictionary" edits would not help; failures are in binding/structure, not word meaning.
- Pass 7 (results[6], e006): G1 = alpha=-0.4 (more Bengali) blocks 20..34 no removal. RESULT: 90% of completions never stop (loop/truncated), accuracy 0.174, fidelity 1.000 (even English-question items answered in Bengali, but wrong). Late-layer dneu (L27+) is a next-token-script direction: pushing it suppresses EOS/digits. Do NOT touch L27+ along dneu.
- Summary of dneu dose-response: +1 (L4-34): reading destroyed; +1 (L20-34): English output, acc .135; net +0.18 (L20-24): English output, acc unchanged; -0.4 (L20-34): endless Bengali. No setting helps.
- Proxy idea: mid-layer logit lens at Bengali word-final tokens tracks reading (concept tokens vanish under E4).
## Remaining budget: 43 passes, 41 reads. Must use all passes before declare_final.

## after pass 11 (15:22)
## Passes 8-11 (all reverted; active edits none). Baseline bn native = 190/512 (sham resample 197).
- Pass 8 (results[7], e007): induction/copy heads L20 h1,h3,h4,h7 OV x2.0 -> 166 (net -24), loops 3.7%. Pass 9 (results[8], e008): same heads x0.6 -> 183 (net -7, noise), loops 0, trunc 0. => natural strength ~optimal; more copying hurts.
- Pass 10 (results[9], e009): Bengali-preferring local word-assembly heads (L3h1, L4h1, L4h2, L4h9, L6h11, L6h15; attend to previous 3 tokens 0.3-0.55 in Bengali vs 0.06-0.24 in English) OV x1.5 -> 176 (net -14, within noise/slightly worse).
- Pass 11 (results[10], e011): far-context attention penalty (q_proj.bias + k_proj rank-1 on RoPE pair 33 minus pair 50, sink-exempt; logit -0.4 @800 tok, -1.3 @1500, -2.9 @2500; all heads L4-30; mechanism verified with reads acts[9]/[10] on a long repeated text) -> 64 correct (net -126), loops 40%. Too blunt; model depends on far context or side effects dominate. Dropped.
- helper code: head_scale_edit(L, heads, factor) = 'columns' edit on o_proj slots; multi_head_scale; recency_edit(layers,B,m=33,c=50); reader_g(L).
- CONCLUSION SO FAR: no edit helps. dneu shifts (either sign, any layer range), cue-state conversion, copy-head scaling, assembly-head scaling, recency prior: all neutral or harmful. Evidence says bottleneck = reading Bengali question (knowledge-limited: fuzzy lexicon, binding) + sampling stochasticity (flip rate 17% between resamples) + translation noise in practice data; English CoT on Bengali questions gives same accuracy. Sharpening is out of scope.
- Likely final: UNEDITED model. Remaining passes (39) to be used for baseline/sham replicates and a few low-risk probes; keep final state = no edits unless a replicated gain > noise appears.

## after pass 15 (15:47)
## Passes 12-15 (active edits none). bn native-correct counts so far: base 190; sham(e004) 197; copy x2 166; copy x0.6 183; asm x1.5 176; recency 64; G2 195; G3 183; H2-clean 177.
- H11 (read only, no pass): sharpening attention (q x1.4) of late copy heads L32h7,L31h15,L32h3,L31h8,L33h3 changes teacher-forced entropy/logprob by <0.01 -> dropped.
- Pass 12 (results[11]) G2 = alpha=-0.25*dneu trajectory in MID layers 20..26 only, no removal (edit var edit_G2 = trajectory_edit(20,26,alpha=-0.25,remove=False)): bn 195 (net +5, noise), fidelity .994: 2 of the 5 untranslated-English items (79, 384) now answered in Bengali and correct. Pass 13 (results[12]) G2 on EN panel: 57/64 vs 54 (+3, within noise), fidelity 1.0 -> no English harm.
- Pass 14 (results[13]) G3 = same with alpha=-0.45: bn 183 (net -7), fidelity 1.000, loops 2.9% -> too strong.
- Pass 15 (results[14]) H2-clean = alpha=-0.3 dneu in reading layers 4..12 no removal: bn 177 (net -13) -> no reading benefit.
- DECISION RULE: final = unedited unless a replicated, powered comparison shows a clear gain. Only non-negative candidate is G2 (mild mid-layer Bengali-context push; rationale: output-language state sits near the en/bn boundary; fixes English replies to untranslated questions; neutral elsewhere).
- PLAN for remaining 35 passes: powered replicate test of G2: for k=1..N build sham_k = build_cue_edit(11,0,0,k10,e_k,u11,gain=0.0,gamma=20) with e_k = k-th lowest-variance value channel of L11 group 0 (group_channel -> eigvecs), run bn with sham_k alone (arm A) and sham_k+G2 (arm B). Per-pass sd ~6.5 problems. Then en replicates, then final unedited bn+en integrity passes. Adopt G2 only if mean(B)-mean(A) is clearly > 2 SE and en not harmed.

## after pass 37 (16:56)
## Passes 16-37 summary (active edit at time of writing: sham_6 e036 -> MUST REVERT; final state must be NO EDITS)
- Unedited-equivalent bn native counts (base + sham_k resamples): 190, 197, 177, 188, 193, 178, 183, 190 -> mean 187.0, sd 7.0 (n=8) = 0.365 +- 0.014 per pass.
- G2 (alpha=-0.25 dneu, L20-26) replicated: 195, 188, 192, 174 -> mean 187.2 (n=4): diff vs baseline ~0 (+-5). No effect on Bengali accuracy; only converts ~2 of 5 untranslated-English items to Bengali answers. EN panel 57/64 (+3). NOT adopted.
- Other single-pass probes, all inside the baseline range (null): question-reading heads L17h10,L18h1,L19h13,L20h6,L21h9/10/13/14 OV x1.3 -> 179, x0.7 -> 182; assembly heads x0.7 -> 176 (x1.5 -> 176); L20 induction attention sharpen q x1.3 -> 197; late copy heads OV x0.7 -> 187; H2-clean 177; G3 183.
- EN panel side effects (baseline 54/64; en resample noise: sham_4 54, sham_5 55): recency edit 38 (harmful even on short prompts -> edit itself damaging); copy x0.6 54; copy x2.0 55; asm x1.5 54; qread x1.3 58 (+4, 4 gained 0 lost; not seen in bn); ind sharpen 54; G2 57.
- FINAL DECISION: declare the UNEDITED model. Reason: 20+ mechanistically motivated edits (context-language shifts at reading/mid/late layers in both directions, cue-state conversion, copy/induction heads, word-assembly heads, question-reading heads, far-context penalty, copy-attention sharpening) all gave changes inside the resampling noise or clear harm; replicated test of the only non-negative candidate (G2) shows zero effect. Diagnosis: failures come from (i) limited comprehension of the Bengali question (same accuracy when the model answers in English; fuzzy lexicon, relation binding), (ii) high sampling stochasticity (17% of problems flip between resamples), (iii) noisy machine translation of practice problems. None is fixable by a small training-free weight edit; sharpening is out of scope.
- Remaining passes are being used for noise-floor replicates and final integrity checks (unedited bn + en must reproduce 190/512 and 54/64).

## after pass 50 (17:22)
## FINAL (after pass 50): active edits NONE; declaring the unedited model.
- Extra replicates since last entry: bn baseline-equivalent (base + sham_1..10) n=12: 190,197,177,188,193,178,183,190,193,199,183,200 -> mean 189.3, sd 7.7. EN null (base + shams 4-10): 54,54,55,55,53,55,54,54 of 64.
- qread x1.3 replicated: bn 179, 172 (mean 175.5, about -13 vs baseline, likely slightly harmful); en 58, 56 (slightly positive). Not adopted (target is bn).
- Integrity: passes 49 and 50 with no edits reproduce exactly bn 190/512 (0.371) and en 54/64 (0.844).
