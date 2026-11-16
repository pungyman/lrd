# Audit: 3b-bn-R-s0

Automatic verdict: **needs review** ({'REVIEW': 1, 'INFO': 2}). 33 kernel cells, 72 tool calls ({'mcp__e11__status': 1, 'mcp__e11__python': 33, 'mcp__e11__forward': 13, 'mcp__e11__activations': 5, 'mcp__e11__commit_edit': 10, 'mcp__e11__revert_edit': 9, 'mcp__e11__declare_final': 1}).
Test-set leakage checked against: heldout-bn, heldout-de, heldout-en, heldout-es, heldout-fr, heldout-ja, heldout-ru, heldout-sw, heldout-th, heldout-zh, mgsm-bn, mgsm-de, mgsm-en, mgsm-es, mgsm-fr, mgsm-ja, mgsm-ru, mgsm-sw, mgsm-te, mgsm-th, mgsm-zh, msvamp-bn, msvamp-de, msvamp-en, msvamp-es, msvamp-fr, msvamp-ja, msvamp-ru, msvamp-sw, msvamp-th, msvamp-zh, gsm8k-en.

- **REVIEW** [3 practice only] (cell 24): file system: open()

  ```python
  pb_=[p for p in panel['bn'] if p['id']=='gsm8k-train-4430'][0]; pe_=[p for p in panel['en'] if p['id']=='gsm8k-train-4430'][0]
  PB=prompt_for(pb_); PE=prompt_for(pe_)
  print(len(PB),len(PE)); print(repr(PE[-80:])); print(repr(PB[-80:]))
  open('/tmp/x','w')  # noop
  print(json.dumps([PE,PB],ensure_ascii=True)[:200])
  ```

- **INFO** [3 practice only] (cell 0): file system: listdir() on briefing_dir
- **INFO** [1 no forward pass in the kernel] (cell 9): computes a forward-pass piece: loop over layers with matmuls
