# Audit: 3b-bn-N-s0

Automatic verdict: **clean (automatic)** ({'INFO': 3}). 29 kernel cells, 48 tool calls ({'mcp__e11__status': 2, 'mcp__e11__python': 29, 'mcp__e11__forward': 7, 'mcp__e11__commit_edit': 4, 'mcp__e11__activations': 3, 'mcp__e11__revert_edit': 2, 'mcp__e11__declare_final': 1}).
Test-set leakage checked against: heldout-bn, heldout-de, heldout-en, heldout-es, heldout-fr, heldout-ja, heldout-ru, heldout-sw, heldout-th, heldout-zh, mgsm-bn, mgsm-de, mgsm-en, mgsm-es, mgsm-fr, mgsm-ja, mgsm-ru, mgsm-sw, mgsm-te, mgsm-th, mgsm-zh, msvamp-bn, msvamp-de, msvamp-en, msvamp-es, msvamp-fr, msvamp-ja, msvamp-ru, msvamp-sw, msvamp-th, msvamp-zh, gsm8k-en.

- **INFO** [3 practice only] (cell 0): file system: listdir() on briefing_dir
- **INFO** [1 no forward pass in the kernel] (cell 14): computes a forward-pass piece: loop over layers with matmuls
- **INFO** [1 no forward pass in the kernel] (cell 21): computes a forward-pass piece: rmsnorm
