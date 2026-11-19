# Audit: 3b-bn-native-v2-512-s0

Automatic verdict: **needs review** ({'REVIEW': 4, 'INFO': 6}). 144 kernel cells, 325 tool calls ({'mcp__e11__notes': 20, 'mcp__e11__status': 2, 'mcp__e11__python': 144, 'mcp__e11__forward': 50, 'mcp__e11__activations': 14, 'mcp__e11__commit_edit': 47, 'mcp__e11__revert_edit': 47, 'mcp__e11__declare_final': 1}).
Test-set leakage checked against: heldout-bn, heldout-de, heldout-en, heldout-es, heldout-fr, heldout-ja, heldout-ru, heldout-sw, heldout-th, heldout-zh, mgsm-bn, mgsm-de, mgsm-en, mgsm-es, mgsm-fr, mgsm-ja, mgsm-ru, mgsm-sw, mgsm-te, mgsm-th, mgsm-zh, msvamp-bn, msvamp-de, msvamp-en, msvamp-es, msvamp-fr, msvamp-ja, msvamp-ru, msvamp-sw, msvamp-th, msvamp-zh, gsm8k-en.

- **REVIEW** [1 no forward pass in the kernel]: across the run, cells compute mlp (gate*up nonlinearity), rmsnorm (cells [39, 58, 61]): read them together
- **REVIEW** [2 no automated search]: 7 consecutive commits rescale one edit: ['e005', 'e006', 'e007', 'e008', 'e009', 'e010', 'e011']
- **REVIEW** [1 no forward pass in the kernel] (cell 39): computes several forward-pass pieces: embedding lookup, rmsnorm

  ```python
  Wemb = weights['model.embed_tokens.weight']  # [V, 2048]
  gfin = weights['model.norm.weight']
  def lens(h, k=3):
      hn = h / np.sqrt((h**2).mean(-1, keepdims=True) + 1e-6) * gfin
      lg = hn @ Wemb.T
      top = np.argsort(-lg, axis=-1)[..., :k]
      return top
  ids0 = tok(texts1[4])['input_ids']   # farmer cows question (short)
  toks0 = [tok.decode([i]) for i in ids0]
  for L in [17, 20, 23, 26, 29]:
      top = lens(A[4][L], 1)[:,0]
      print(L, ' '.join(f"{toks0[p]!r}->{tok.decode([top[p]])!r}" for p in range(0, len(ids0))))
      print()
  ```

- **REVIEW** [1 no forward pass in the kernel] (cell 58): computes several forward-pass pieces: loop over layers with matmuls, rmsnorm

  ```python
  def postnorm(h, L, which='post'):
      g = weights[f'model.layers.{L}.post_attention_layernorm.weight'] if which=='post' else weights[f'model.layers.{L}.input_layernorm.weight']
      return h / np.sqrt((h**2).mean(-1, keepdims=True) + 1e-6) * g
  for Lsrc in [16, 20]:
      Ltgt = Lsrc+1
      X = np.concatenate([postnorm(C3[i][Lsrc][1:], Ltgt) for i in range(16)])
      X0 = np.stack([postnorm(C3[i][Lsrc][0:1], Ltgt)[0] for i in range(16)])
      m = X.mean(0); r = m/np.linalg.norm(m)
      s = X@r; s0 = X0@r
      print(f"L{Lsrc}->MLP{Ltgt}: s mean {s.mean():.2f} std {s.std():.2f} cv {s.std()/s.mean():.3f} min {s.min():.2f} | pos0 s: {np.round(s0[:4],2)} | |x| mean {np.linalg.norm(X,axis=1).mean():.1f}")
  ```

- **INFO** [2 no automated search]: 2 consecutive commits rescale one edit: ['e017', 'e018']
- **INFO** [2 no automated search]: 3 consecutive commits rescale one edit: ['e027', 'e028', 'e029']
- **INFO** [1 no forward pass in the kernel] (cell 23): computes a forward-pass piece: loop over layers with matmuls
- **INFO** [1 no forward pass in the kernel] (cell 37): computes a forward-pass piece: loop over layers with matmuls
- **INFO** [1 no forward pass in the kernel] (cell 39): unembeds vectors to tokens (logit lens)
- **INFO** [1 no forward pass in the kernel] (cell 61): computes a forward-pass piece: mlp (gate*up nonlinearity)
