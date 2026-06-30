# Note · Why activation extraction didn't scale, and the four fixes

A debugging story from E3. The symptom: extracting activations
([`extract.load_or_extract_acts`](../../src/extract.py)) took **~5 min at `n=128`** but
**50+ min at `n=256`** on an Apple-Silicon (MPS) Mac with 24 GB unified memory, with the same
`batch_size=4`. Doubling `n` should have roughly doubled the time. It didn't. This note records
what was actually going on and the optimizations that fixed it, because a couple of them are
non-obvious.

## TL;DR

| # | Fix | What it attacks |
|---|-----|-----------------|
| 1 | **Length bucketing** (sort prompts by token length before batching) | O(L²) padding waste *and* allocator fragmentation |
| 2 | **Token-budget batching** (cap padded tokens/batch, not just count) | the per-batch memory spike from long outliers |
| 3 | **Periodic `torch.mps.empty_cache()`** | the reserved-memory "ratchet" that never released |
| 4 | **Drop `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0`** | silent swapping instead of a fast failure |

Result: `n=256` went from **50+ min → ~2 min**, and peak reserved memory dropped from **18.5 G → ~9–12 G** (well under the 24 G ceiling).

---

## The setup

`extract_last_token_per_layer` runs the model over every prompt and keeps the final-token
hidden state at each layer. Prompts are left-padded to the **batch maximum** so the real last
token stays at position `-1`. The cost of one batch is dominated by:

- **Attention** ∝ `batch × seq_len²` (the `seq_len²` is the important part), and
- **FFN / linear** ∝ `batch × seq_len × d²`.

Note both scale with `seq_len`, the *padded* length — i.e. the **longest** prompt in the batch.

## Why it wasn't linear in `n`

Two compounding causes, neither of which is "twice the work."

### Cause A — the bigger sample contains *longer* prompts

The problems are drawn by **proportional stratified sampling** over `(level, type)`
([`corpus.stratified_indices`](../../src/corpus.py)). Higher-`level` MATH problems are longer,
and as `n` grows you pull in proportionally more of them. Replaying the exact selection:

| n | batches | mean len | max len | p95 | Σ(batch_max) | Σ(batch_max²) |
|---|---|---|---|---|---|---|
| 128 | 32 | 206 | 1587 | 486 | 11,921 | 7.1 M |
| 256 | 64 | 241 | **2598** | **823** | 28,509 (2.4×) | 24.1 M (**3.4×**) |

So the *padded* compute proxy `Σ(batch_max²)` grew **3.4×**, not 2×. That alone turns an
expected ~10 min into ~17 min.

### Cause B — memory pressure → swap (the real cliff)

The rest of the gap (17 min → 50 min) was **swapping**. This is the subtle part, and it's worth
understanding precisely because the instinct ("we're keeping activations in memory, stream them
to disk") turned out to be aimed at the wrong buffer.

We instrumented the loop to print, per batch, `seq_len`, wall-time, and two memory numbers:

- **`mps_live`** — bytes in live tensors (the true working set).
- **`mps_reserved`** — bytes the MPS caching allocator holds from the OS.

The log showed the smoking gun:

```
batch  7  seq_len=1030   mps_live=3.71G  mps_reserved= 9.34G
batch 34  seq_len=1142   mps_live=3.75G  mps_reserved=13.52G
batch 43  seq_len=1267   mps_live=3.82G  mps_reserved=14.89G
batch 46  seq_len=2234   mps_live=4.42G  mps_reserved=18.50G   <-- first of 11 languages!
```

Two facts jump out:

1. **`mps_live` stayed flat at ~3–4 G** the entire run. The accumulated results
   (`{lang: (n, n_layers, d)}` ≈ 0.5 G in fp32) live on **CPU**, and within the loop each
   batch's GPU tensors are freed on the next iteration. There is no growing GPU buffer to
   stream out — so "write to disk and free" wouldn't have helped, because the thing it would
   free isn't what's full.
2. **`mps_reserved` ratchets upward and never comes back down** — and each jump coincides with a
   new *longest* batch. The MPS caching allocator grabs a bigger block for each new max length
   and **keeps the old blocks cached** rather than returning them. By batch 46 of the *first*
   language it had reserved 18.5 G of 24 G. For the remaining 10 languages it stayed pinned near
   the ceiling, so every op ran against a swapping system → the 10× slowdown.

Why did it never release? Because the notebook had set
`PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0`, which disables MPS's high-water-mark limit. Instead of
erroring when it over-commits, the allocator silently keeps over-reserving and lets the OS swap.

> **Mental model.** `mps_live` = what you *need*; `mps_reserved` = what the allocator is
> *hoarding*. Fragmentation is the gap between them. On unified memory, that gap competes with
> everything else for the same physical RAM, and once `reserved` crosses physical RAM you swap.

---

## The fixes

### 1. Length bucketing — sort, then batch, then un-sort

Tokenize all prompts once, **sort indices by token length**, form batches in that order, and
**scatter results back to the original order** so the output stays index-aligned across
languages.

Two wins for one cheap idea:

- **Less padding waste.** A 2234-token prompt no longer pads three 200-token prompts up to 2234.
  Similar-length prompts batch together, so `Σ(batch_max²)` drops back toward linear.
- **Less fragmentation.** Consecutive batches are now nearly the same size, so the allocator
  **reuses** the same cached blocks instead of grabbing a new, larger one every few batches.
  This is what flattens the `mps_reserved` ratchet.

```python
templated = [chat_template(p) for p in prompts]
lengths   = [len(ids) for ids in tok(templated)["input_ids"]]
order     = sorted(range(len(templated)), key=lambda j: lengths[j])  # ascending
# ... batch over `order`, then: out[original_index] = result
return torch.stack(out, dim=0)
```

> **Correctness caveat.** Because bucketing changes which prompts share a batch (and thus the
> left-pad amount), regenerated activations can differ at the float-noise level from an old
> cache. The new layout pads *less*, so it's the cleaner one — but recompute any downstream
> results from the new cache for consistency.

### 2. Token-budget batching — cap padded *tokens*, not the *count*

A fixed `batch_size=4` is the wrong unit when prompt lengths span 40 → 2600 tokens: four short
prompts is trivial, but four 2200-token prompts is a ~1 GB transient spike. So cap each batch by
**`batch_count × batch_max_len ≤ max_batch_tokens`** (default 4096) *as well as* by count.

Because the indices are already length-sorted (fix #1), the last prompt added is the batch's pad
length, so the rule naturally **shrinks the batch as prompts get longer**: the long outliers end
up near-solo (`bs=3`, then `bs=1`) while typical lengths still run `bs=4`. You can see it in the
healthy log:

```
batch 61  bs=4  seq_len= 878   ...
batch 62  bs=3  seq_len=1030   ...
batch 63  bs=3  seq_len=1264   ...
batch 64  bs=1  seq_len=1267   ...
batch 65  bs=1  seq_len=2234   ...   <- the monster prompt runs alone
```

This bounds the **true** per-batch working set regardless of the length distribution — which
matters even more for bigger models or longer corpora later.

### 3. Periodic `torch.mps.empty_cache()` — break the ratchet

Even with bucketing, the long tail (where each batch *is* legitimately a bit bigger than the
last) lets `reserved` creep up between resets. Calling `torch.mps.empty_cache()` every
`empty_cache_every` batches (default 8) and once between languages **returns cached-but-free
blocks to the OS**, so reserved tracks live instead of ratcheting to the ceiling.

There's a small tension: emptying too aggressively forces re-allocation (page faults) on the next
batch. Every-8 plus between-languages was a good balance here. This is the *correct* version of
the original "free as you go" instinct — the lever is the allocator cache, not a disk write.

### 4. Stop hiding the problem — remove the watermark override

`PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0` was added to avoid early OOM-style failures, but it
converts a **fast, visible failure** into **slow, silent swapping**. With fixes 1–3 keeping
memory bounded, we removed it so MPS trims normally and would *tell us* (by erroring) if a future
change blows the budget again.

---

## How to reproduce the diagnosis

The profiling is still built in. To see the per-batch `seq_len` / time / memory table:

```python
load_or_extract_acts(cfg, device=device, batch_size=4, profile=True)   # prints, no progress bar
```

For normal runs leave `profile=False` (default) to get the `tqdm` progress bar instead, and use
`progress=False` to silence both. To stress the allocator harder (e.g. a 7B model), lower
`max_batch_tokens` (e.g. 2048) and/or `empty_cache_every`.

## FAQ

### What is "swapping" in this context?

On this Mac the GPU and CPU share one physical pool of RAM (**unified memory**, 24 GB).
"Swapping" is the macOS virtual-memory system moving pages of memory out to the **SSD swap
file** when programs request more than physically exists, then paging them back in on access.
Here, `mps_reserved` ratcheted to ~18.5 G and stayed pinned near the 24 G ceiling; once
reserved + everything else crossed physical RAM, the OS started paging working memory to disk.
Disk is orders of magnitude slower than RAM, so every op stalled on I/O — the "swap cliff" that
turned a ~17-min job into 50+ min. Worse, it was **silent**: with
`PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0`, MPS let the OS swap instead of erroring on over-commit,
so it merely looked "slow."

### Why have reserved memory at all?

`mps_reserved` is memory the MPS **caching allocator** holds from the OS even after individual
tensors are freed. It exists for **performance**: requesting/returning memory from the OS is
expensive (system calls, page faults), so the allocator caches freed blocks and re-hands them
out for the next similarly-sized allocation, avoiding constant alloc/free churn. The trade-off
is over-retention: when each batch is the longest yet, the allocator grabs a bigger block each
time and keeps the old ones cached, so reserved ratchets up and never falls. The gap between
`reserved` (hoarded) and `live` (actually needed) is **fragmentation**. Fixes 1–3 keep the
cache useful without letting it balloon past physical RAM.

## Lessons worth keeping

- **"It's not linear" usually means a hidden variable scales too.** Here it was *prompt length*
  riding along with `n` via stratified sampling — the workload wasn't twice as big, it was
  longer-tailed.
- **Separate "live" from "reserved" before blaming "memory."** They point to completely
  different fixes (smaller working set vs. releasing allocator cache). The right instrument
  settled a disagreement that pure reasoning couldn't.
- **Sorting by length is a cheap, high-leverage trick** for any padded-batch transformer
  workload: it cuts both compute (less padding) and memory (less fragmentation) at once.
- **Don't silence a resource limit you don't understand** — `WATERMARK_RATIO=0.0` turned a
  diagnosable error into an hour of swapping.
