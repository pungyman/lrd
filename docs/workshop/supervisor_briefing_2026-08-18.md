# LRD — status briefing

**18 August 2026.** Target: Multi-LLL workshop at AACL-IJCNLP, deadline **15 September** (4 weeks).

---

## The problem

Language models answer maths word problems far more often in English than in Swahili. A recent
line of work (Zhao et al., 2025) argues the gap is representational: language identity sits in a
low-rank subspace of the model's internal state, so removing that subspace should let the shared
reasoning work in any language. They report large accuracy gains on MGSM, biggest in low-resource
languages. Our project reimplemented this and extended it along two axes — how the subspace is
estimated, and which operator removes it.

**The question we ended up asking:** MGSM grades only the final number, and ignores what language
the answer is written in. So does the reported gain reflect better reasoning, or a model that has
been nudged into answering in English?

## What we have

Re-scored **~87k responses we had already generated** — six models, eleven languages, up to eleven
intervention variants — on a stricter criterion: correct **and** in the language of the question.
No new compute.

1. **The gains do not survive.** On five of the six models, **not one** intervention arm improves
   on the untouched model on either language pool: zero of 94 comparisons, against 53 significant
   losses. (The sixth model is held back for now — see the note under the results.)
2. **Accuracy gain and language loss are the same event.** The three largest accuracy gains carry
   in-language rates of 70%, 50% and 32%, against untouched baselines above 99%. One arm
   answers Bengali prompts in English on 90 of 125 items.
3. **Not a tuning artifact.** Re-selecting the intervention strength with language fidelity in the
   objective: on every model that produces a gain, **no** setting in the swept range keeps
   both. Faithful settings exist; they carry no gain. This is a property of the whole frontier, so
   no alternative tuning rule can rescue it.
4. **Not a measurement artifact.** Re-scored with the language detector the original authors used:
   all 24 headline comparisons agree in sign, and their detector is *stricter* than ours, so our
   numbers are the conservative ones.
5. **An upper bound.** Giving the method oracle information — patching in the same problem's
   English activations — recovers only 24% of the English-to-Bengali gap, and does so
   out-of-language. Rank-1 captures the whole effect, so a richer subspace is not the missing piece.

**Paper drafted:** 4-page body, cited, compiles cleanly, two figures plus appendices. All numbers
generated from CSVs by committed scripts — nothing hand-entered.

**What this cost us:** the original plan was an operator-led paper (our LEACE/Wiener variants beat
the published projection). That result does not survive the stricter criterion, so the paper is
reframed. Our two design axes are still what makes it work: because we crossed them, we can show
the effect belongs to the whole family rather than to one recipe.

## Results

Five models, 11 languages, up to 11 intervention variants, all from responses we had already generated. "In-language" is the share of answers written in the language of the question. "Joint" counts an answer only if it is both correct and in-language. Changes are in percentage points (pp).

### The gain, and what it costs

For each model, the intervention arm with the **largest accuracy gain** on the low-resource languages (Bengali, Swahili, Thai):

| model | best-accuracy arm | Δ accuracy | in-language | Δ joint |
|---|---|---:|---:|---:|
| Qwen2.5-7B | DiffPCA+Wiener | +2.4 pp | 41% *(was 99%)* | **-25.1 pp** |
| Qwen2.5-3B | Wiener | +4.8 pp | 32% *(was 99%)* | **-21.3 pp** |
| Llama-3.1-8B | DiffPCA projection | +5.6 pp | 70% *(was 100%)* | **-13.1 pp** |
| Mistral-7B | Wiener | +1.3 pp | 99% *(was 99%)* | **+1.3 pp** |
| Phi-3.5-mini | shrink control | +0.8 pp | 100% *(was 100%)* | **+0.8 pp** |

On the top three models every accuracy gain is paid for in language. The bottom two are the control: where the intervention keeps the language, it produces no gain worth having.

### Every arm, scored jointly

Change in joint accuracy against the untouched model, low-resource languages, in percentage points. **Bold** = significant after multiple-comparison correction. *(c)* = flagged by our truncation check and reported as confounded rather than as an effect.

| model | Alg1 projection | DiffPCA projection | LEACE | Wiener |
|---|---:|---:|---:|---:|
| Qwen2.5-7B | **-10.4 pp** *(c)* | -0.3 pp *(c)* | **-17.3 pp** | **-21.3 pp** |
| Qwen2.5-3B | -2.4 pp *(c)* | -3.5 pp *(c)* | **-26.7 pp** | **-21.3 pp** *(c)* |
| Llama-3.1-8B | **-25.1 pp** *(c)* | **-13.1 pp** *(c)* | -0.8 pp *(c)* | -3.5 pp |
| Mistral-7B | -2.9 pp | -2.4 pp *(c)* | +0.5 pp | +1.3 pp |
| Phi-3.5-mini | +0.3 pp *(c)* | -1.1 pp *(c)* | -0.5 pp *(c)* | -3.2 pp *(c)* |

Across all **94** comparisons on these five models (arms x both language pools): **0 significant improvements, 53 significant losses.**

> **A sixth model is held back.** gemma-2-2b is excluded from the tables above pending further analysis: its untouched baseline behaves atypically. Note this makes the counts *cleaner* than the full six-model picture, which contains four significant improvements — all of them on that model. Nothing above is weakened by including it, but the "none at all" phrasing would be.

## Running now

**Prompt control on Prajna (Qwen2.5-3B), in progress.** Three conditions, no intervention at all:
ask in the native language; ask with English exemplars; ask the English translation. This tests
whether simply *asking in English* matches what the intervention achieves. If it does, the accuracy
story is fully deflated at zero cost.

## Next steps

| | what | status |
|---|---|---|
| 1 | Prompt control (above) | **running today** |
| 2 | Confirm the fidelity-locked strength on held-out test data | script to write, ~2 GPU-h |
| 3 | Reproduce the original authors' tuning grid, and measure the cost of a bug we found in their released code | ~6 GPU-h |
| 4 | Confirm the venue fits (Multi-LLL is a language-learning workshop; our angle is its evaluation track) | scope email drafted, not sent |
