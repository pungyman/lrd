# Open questions

Design decisions (n, models, dataset, split, sampling) are now recorded in
[docs/experiments/decisions.md](docs/experiments/decisions.md). Quick status:

- how many prompts / minimum n? -> **n = 512** for real runs (floor 150, smoke 32). [D3]
- L = 11 fixed; rank = L - 1 = 10. [D2]
- train/test split -> **50/50 on problems**, seeded. [D5]
- quality / diversity of samples -> **stratify by (level x type), seeded** (not first-n). [D4]
- which models for inference? -> **local ladder** Qwen2.5 {1.5B,3B,7B} + Qwen3 {1.7B,4B,8B}
  (<=8B fits 26GB MPS); 14B-32B + Gemma/Llama + reasoning models go on a **remote GPU**. [D7]
- math dataset -> **keep for now**; watch Phase-3 accuracy floor effects (maybe add MGSM). [D1]

Still open / action items:
- implement the stratified sampler + persist chosen indices with the cache. [D4]
- secure a remote GPU before the 14B-32B / reasoning-model tier. [D7]
- Qwen3 thinking vs non-thinking: which tokens do we extract activations from? [decisions.md]

//

- the prompt tokens vs. generated tokens intervention detail
- subspace.py: algo 1 implementation, line 24, and also, line 10
