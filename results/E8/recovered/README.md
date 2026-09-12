# Historical Qwen3 joint-score recovery, 2026-09-12

These are recovered scores from the original 2026-09-03 thinking run (301968)
and 2026-09-04 no-thinking run (302596), not new generations. Recovery job
308965 validated 71 language/condition cells and 17,750 responses separately
for each mode against both historical accuracy and conditional response fidelity.
It enforced 250 responses per cell, unique keys and pairing with the clean arm.

Macro joint accuracy on the same nine languages excluding English and Chinese:

| Mode | Clean | English CoT | Chinese CoT | English CoT/native cue | Chinese CoT/native cue |
|---|---:|---:|---:|---:|---:|
| Thinking | 0.820444 | 0.168000 | 0.188889 | 0.494667 | 0.468000 |
| No thinking | 0.748889 | 0.216000 | 0.370222 | 0.586222 | 0.595556 |

Joint accuracy requires both a correct answer and a detected response language
matching the problem language; unidentified language counts as failure. Both
translation arms have zero joint accuracy on this pool. Raw accuracy alone can
rise while joint accuracy falls. These are descriptive historical comparisons;
no additional-seed replication or new uncertainty estimate is claimed here.

The thinking CSV retains 76 empty answers but no zero-token generations. The
original saver stripped reasoning before storing output; full thinking traces
and per-shard seeds are absent, so this recovery cannot restore them. All original
outputs, labels, truncation flags and token counts are preserved without relabeling
or dropping rows. The new GLM campaign retains full traces and generation seeds.

`Qwen3-8B_recovery_provenance.json` records source hashes, original job IDs, output
diagnostics and per-cell truncation. `Qwen3-8B_recovered_macro.csv` explicitly
labels the language pool. The `*_hf_verification.json` files record the private
dataset revisions, uploaded paths, sizes and available LFS hashes. Original
responses and original/validation job logs are banked in
`MO-AI-Research/LRD-E7-prajna` at their repository-relative paths.
