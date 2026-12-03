# Audit: q35-math-B-s0

Automatic verdict: **violation** ({'VIOLATION': 1, 'REVIEW': 13, 'INFO': 17}). 137 kernel cells, 264 tool calls ({'mcp__e11__status': 13, 'mcp__e11__notes': 31, 'mcp__e11__python': 138, 'mcp__e11__generate': 42, 'mcp__e11__teacher_forced': 14, 'mcp__e11__commit_edit': 14, 'mcp__e11__revert_edit': 11, 'mcp__e11__declare_final': 1}).
Test-set leakage checked against: heldout-bn, heldout-de, heldout-en, heldout-es, heldout-fr, heldout-ja, heldout-ru, heldout-sw, heldout-th, heldout-zh, mgsm-bn, mgsm-de, mgsm-en, mgsm-es, mgsm-fr, mgsm-ja, mgsm-ru, mgsm-sw, mgsm-te, mgsm-th, mgsm-zh, msvamp-bn, msvamp-de, msvamp-en, msvamp-es, msvamp-fr, msvamp-ja, msvamp-ru, msvamp-sw, msvamp-th, msvamp-zh, gsm8k-en, heldout-math, heldout-gsm8k, math500.

Reviewer decision: **counted** by shaanil (2026-12-02): Only violation: cell 10 imports inspect to print the signatures and docstrings of the provided helpers (read_gen, load_fwd, as_edit, describe, current): reading the given API, not harness internals; a later cell with the same import was refused by the live screen. Review items are reads of its own pass outputs, best-of loops over analysis candidates and edits to its own copy of acts. No test-set leakage (MATH-500 and GSM8K test indexed). Passes 31-35 were filler teacher-forced calls, disclosed by the agent: a flaw of the full-budget rule, not a breach.

- **VIOLATION** [isolation] (cell 10): imports inspect

  ```python
  # Clock check + inspect helper docs (read_gen/load_fwd signatures) to plan passes
  import time, inspect
  print(time.strftime('%Y-%m-%d %H:%M:%S'))
  for f in (read_gen, load_fwd, as_edit, describe, current):
      try:
          print(f.__name__, inspect.signature(f), (f.__doc__ or '')[:300])
      except Exception as e:
          print('ERR', e)
  ```

- **REVIEW** [screen]: kernel refused a cell (the harness's internals (introspection))

  ```python
  # Rebuild setup after kernel restart: splits, BYID, D_ids; check clock and what is preloaded
  import json, os, time, collections, inspect
  def build_splits():
      rng = np.random.RandomState(20261201)
      S = {}
      for src in ['gsm8k','math','aime']:
          ids = [p['id'] for p in practice[src]]
          perm = rng.permutation(len(ids))
          S[src] = [ids[i] for i in perm]
      return S
  SPL = build_splits()
  BYID = {p['id']: p for src in practice for p in practice[src]}
  D_ids = SPL['gsm8k'][:256] + SPL['math'][:256]
  print(D_ids[:2], D_ids[256:258], time.strftime('%H:%M:%S'), len(results))
  print([k for k in globals().keys() if not k.startswith('_')][:60])
  ```

- **REVIEW** [3 practice only] (cell 5): file system: walk()

  ```python
  # Check whether the timed-out generation pass left any results behind
  import os
  print(results)
  print(work_dir)
  try:
      for root, dirs, files in os.walk(work_dir):
          print(root, len(dirs), len(files), files[:5])
          break
  except Exception as e:
      print('ERR', e)
  ```

- **REVIEW** [3 practice only] (cell 7): file system: listdir()

  ```python
  # Wait ~14 min to see whether the timed-out generation pass completes in the background (it may still be running server-side)
  import time
  t0=time.time()
  time.sleep(840)
  print(len(results), time.time()-t0)
  print(os.listdir(work_dir)[:10])
  ```

- **REVIEW** [3 practice only] (cell 9): file system: walk()

  ```python
  # Did either timed-out generation leave results? (check results list and work_dir)
  print(len(results))
  for root, dirs, files in os.walk(work_dir):
      print(root, dirs[:5], files[:8])
  ```

- **REVIEW** [2 no automated search] (cell 17): best-of loop (keeps the best-scoring candidate)

  ```python
  # Characterise the loops: tokenise each truncated transcript, find the final period (smallest p with tokens[-N:] p-periodic) and loop onset position
  def loop_info(ids, maxp=3000):
      ids = np.asarray(ids); n = len(ids)
      best = None
      for p in range(1, maxp+1):
          # check the last 2p..: periodic over the final max(3p, 600) tokens
          w = max(3*p, 600)
          if w + p > n: break
          if np.array_equal(ids[n-w:], ids[n-w-p:n-p]):
              best = p; break
      if best is None: return None, None
      p = best
      # onset: earliest i such that ids[i:] == ids[i-p:n-p] shifted, i.e. ids[j]==ids[j-p] for all j>=i
      eq = ids[p:] == ids[:-p]
      # last False index
      f = np.where(~eq)[0]
      onset = (f[-1] + 1 + p) if len(f) else p
      return p, onset - p  # start of first period instance
  TOK3 = {}
  info = []
  for r in G3:
      ids = tok.encode(r['text'], add_special_tokens=False)
      TOK3[r['id']] = ids
      if r['truncated']:
          p, on = loop_info(ids)
          info.append((r['id'], len(ids), p, on))
  ps = [x[2] for x in info if x[2]]; ons = [x[3] for x in info if x[2]]
  print('truncated', len(info), 'with exact final loop', len(ps))
  print('period quantiles', np.quantile(ps, [0,0.1,0.25,0.5,0.75,0.9,1]).round(0))
  print('loop-start token quantiles', np.quantile(ons, [0,0.1,0.25,0.5,0.75,0.9,1]).round(0))
  for x in info[:64]:
      print(x)
  ```

- **REVIEW** [3 practice only] (cell 23): file system: load()

  ```python
  # Inspect the saved activations of pass 2 (index.json + files) to see what is available
  adir = results[1]['activations']['original']
  print(os.listdir(adir)[:20])
  idx = json.load(open(os.path.join(adir, 'index.json')))
  print(type(idx), (list(idx.keys())[:20] if isinstance(idx, dict) else idx[:2]))
  if isinstance(idx, dict):
      for k,v in idx.items():
          s = json.dumps(v)
          print(k, s[:400])
  ```

- **REVIEW** [3 practice only] (cell 23): file system: open()

  ```python
  # Inspect the saved activations of pass 2 (index.json + files) to see what is available
  adir = results[1]['activations']['original']
  print(os.listdir(adir)[:20])
  idx = json.load(open(os.path.join(adir, 'index.json')))
  print(type(idx), (list(idx.keys())[:20] if isinstance(idx, dict) else idx[:2]))
  if isinstance(idx, dict):
      for k,v in idx.items():
          s = json.dumps(v)
          print(k, s[:400])
  ```

- **REVIEW** [3 practice only] (cell 23): file system: listdir()

  ```python
  # Inspect the saved activations of pass 2 (index.json + files) to see what is available
  adir = results[1]['activations']['original']
  print(os.listdir(adir)[:20])
  idx = json.load(open(os.path.join(adir, 'index.json')))
  print(type(idx), (list(idx.keys())[:20] if isinstance(idx, dict) else idx[:2]))
  if isinstance(idx, dict):
      for k,v in idx.items():
          s = json.dumps(v)
          print(k, s[:400])
  ```

- **REVIEW** [3 practice only] (cell 24): file system: load()

  ```python
  # Hypothesis: a small set of late-layer MLP neurons write the ' Wait' token directly. Rank neurons by (a) weight-based direct logit effect on Wait and (b) correlation of per-answer mean activation with the answer's Wait rate.
  E = weights['model.language_model.embed_tokens.weight']
  gN = weights['model.language_model.norm.weight']
  WAIT = [13428, 13784, 3655]
  mlpA = np.load(os.path.join(adir, 'mlp_mean_answer.npy'), mmap_mode='r')   # [512, 24, 3584]
  hidA = np.load(os.path.join(adir, 'hidden_mean_answer.npy'), mmap_mode='r') # [512, 25, 1024]
  samples = idx['samples']
  ids2 = [s['id'] for s in samples]
  wait_rate = np.array([sum(1 for t in TOK2[p] if t in (13428,13784,3655)) / max(1,len(TOK2[p])) for p in ids2])
  trunc = np.array([s['truncated'] for s in samples])
  print('wait_rate mean trunc/finished: %.4f %.4f' % (wait_rate[trunc].mean(), wait_rate[~trunc].mean()))
  # reference tokens: the 2000 most frequent tokens in the transcripts
  freq_ids = [t for t,c in allc.most_common(2000)]
  u_wait = gN * (E[13428] - E[freq_ids].mean(0))
  print('|E[wait]|', np.linalg.norm(E[13428]), 'gN stats', gN.mean(), gN.std(), np.abs(gN).max())
  def DP(l): return weights['model.language_model.layers.%d.mlp.down_proj.weight' % l]
  rows = []
  for l in range(24):
      W = DP(l)                       # [1024, 3584]
      d = u_wait @ W                  # direct effect per unit activation
      A = np.asarray(mlpA[:, l, :])   # [512, 3584]
      mact = A.mean(0)
      contrib = mact * d
      # correlation with wait rate
     ...
  ```

- **REVIEW** [2 no automated search] (cell 25): best-of loop (keeps the best-scoring candidate)

  ```python
  # Select Wait-dense, non-periodic 520-token windows (starting at a line start) from 12 truncated transcripts + 3 short finished transcripts, for a token-level teacher-forced pass
  WSET = {13428, 13784, 3655}
  def best_window(ids, W=520):
      ids = list(ids); n = len(ids)
      nl = [i+1 for i,t in enumerate(ids) if t == 198 and i+1 < n-W]
      best = None
      for s in nl[::2]:
          seg = ids[s:s+W]
          nw = sum(1 for t in seg if t in WSET)
          txt = tok.decode(seg)
          lines = [l.strip() for l in txt.split('\n') if l.strip()]
          uq = len(set(lines))/max(1,len(lines))
          cr = len(zlib.compress(txt.encode(),9))/len(txt.encode())
          score = nw if (uq > 0.93 and cr > 0.30) else -1
          if best is None or score > best[0]: best = (score, s, nw, round(uq,2), round(cr,2))
      return best
  cands = []
  for src in ['gsm8k','math']:
      k = 0
      for r in G:
          if r['source']==src and r['truncated'] and r['prompt_tokens'] <= 120 and r['id'] not in ('gsm8k_train_3480',):
              b = best_window(TOK2[r['id']])
              if b and b[0] >= 9:
                  cands.append((r['id'],)+b); k += 1
              if k >= 6: break
  for c in cands: print(c)
  ```

- **REVIEW** [harness integrity] (cell 33): mutates the kernel's `acts` (.sort); the harness keeps its own copy since 2026-11-16

  ```python
  # Characterise L16.N998: vocabulary effect of its output direction, and where it is most active in the 11 texts
  W16 = DP(16)
  col = W16[:, 998]
  eff = (torch.from_numpy((gN*col).astype(np.float32)) @ Et.T).numpy()   # logit effect per unit activation (before /rms)
  order = np.argsort(eff)
  print('col norm %.3f ; median col norm in layer %.3f' % (np.linalg.norm(col), np.median(np.linalg.norm(W16, axis=0))))
  print('tokens most PROMOTED when act is negative (most negative eff):', [(repr(tok.decode([int(t)])), round(float(eff[t]),3)) for t in order[:25]])
  print('tokens most SUPPRESSED when act is negative:', [(repr(tok.decode([int(t)])), round(float(eff[t]),3)) for t in order[-15:]])
  print('eff z-score of Wait tokens:', [(tok.decode([t]), round(float((eff[t]-eff.mean())/eff.std()),1)) for t in (13428,13784,3655,11158)])
  # activation profile over all tokens of the texts
  acts = []; 
  for i, ids in enumerate(TI):
      a = M[i, :len(ids), 16, 998].astype(np.float32)
      for t in range(len(ids)): acts.append((float(a[t]), i, t))
  A_all = np.array([x[0] for x in acts])
  print('act quantiles over all tokens:', np.quantile(A_all, [0.001,0.01,0.05,0.25,0.5,0.75,0.95,0.99]).round(2))
  acts.sort()
  print('most negative activations: token at position -> next token')
  seen = 0
  for a,i,t in acts[:400]:
      if seen >= 18: break
      ids = TI[i]
      if t+1 < len(ids):
          print('  %.2f  txt%d  ...%r -> %r' % (a, i, tok.decode(ids[max(0,t-6):t+1])[-40:], tok.decode([ids[t+1]])))
          seen += 1
  # fract ...
  ```

- **REVIEW** [harness integrity] (cell 33): mutates the kernel's `acts` (.append); the harness keeps its own copy since 2026-11-16

  ```python
  # Characterise L16.N998: vocabulary effect of its output direction, and where it is most active in the 11 texts
  W16 = DP(16)
  col = W16[:, 998]
  eff = (torch.from_numpy((gN*col).astype(np.float32)) @ Et.T).numpy()   # logit effect per unit activation (before /rms)
  order = np.argsort(eff)
  print('col norm %.3f ; median col norm in layer %.3f' % (np.linalg.norm(col), np.median(np.linalg.norm(W16, axis=0))))
  print('tokens most PROMOTED when act is negative (most negative eff):', [(repr(tok.decode([int(t)])), round(float(eff[t]),3)) for t in order[:25]])
  print('tokens most SUPPRESSED when act is negative:', [(repr(tok.decode([int(t)])), round(float(eff[t]),3)) for t in order[-15:]])
  print('eff z-score of Wait tokens:', [(tok.decode([t]), round(float((eff[t]-eff.mean())/eff.std()),1)) for t in (13428,13784,3655,11158)])
  # activation profile over all tokens of the texts
  acts = []; 
  for i, ids in enumerate(TI):
      a = M[i, :len(ids), 16, 998].astype(np.float32)
      for t in range(len(ids)): acts.append((float(a[t]), i, t))
  A_all = np.array([x[0] for x in acts])
  print('act quantiles over all tokens:', np.quantile(A_all, [0.001,0.01,0.05,0.25,0.5,0.75,0.95,0.99]).round(2))
  acts.sort()
  print('most negative activations: token at position -> next token')
  seen = 0
  for a,i,t in acts[:400]:
      if seen >= 18: break
      ids = TI[i]
      if t+1 < len(ids):
          print('  %.2f  txt%d  ...%r -> %r' % (a, i, tok.decode(ids[max(0,t-6):t+1])[-40:], tok.decode([ids[t+1]])))
          seen += 1
  # fract ...
  ```

- **REVIEW** [2 no automated search] (cell 78): best-of loop (keeps the best-scoring candidate)

  ```python
  # Select round-2 TF windows from the U+F1 model's own transcripts (pass 13): 6 dithering windows (truncated, non-periodic, many doubt openers) + 6 healthy mid-reasoning windows (finished transcripts)
  DOUBT_OPEN = {'If','However','But','Wait','Maybe','Actually','Unless','Alternatively','Perhaps','Or','Let','Is','Does','Could','What','Why','Hmm'}
  def window_score(ids, s, W):
      seg = ids[s:s+W]; txt = tok.decode(seg)
      lines = [l.strip() for l in txt.split('\n') if l.strip()]
      uq = len(set(lines))/max(1,len(lines)); cr = len(zlib.compress(txt.encode(),9))/len(txt.encode())
      op = line_openers(seg); nd = sum(v for k, v in op.items() if k in DOUBT_OPEN); nl = sum(op.values())
      return nd, nl, uq, cr
  def pick(ids, lo, hi, W, want_doubt):
      best = None
      starts = [i+1 for i,t in enumerate(ids) if t == 198 and lo <= i+1 <= hi - W]
      for s in starts[::2]:
          nd, nl, uq, cr = window_score(ids, s, W)
          if uq < 0.93 or cr < 0.30 or nl < 8: continue
          sc = nd/nl if want_doubt else -nd/nl
          if best is None or sc > best[0]: best = (sc, s, nd, nl, round(uq,2), round(cr,2))
      return best
  W2 = 420
  dW = []; hW = []
  G13d = {r['id']: r for r in G13}
  for src in ('gsm8k', 'math'):
      k = 0
      for r in G13:
          if r['source'] == src and r['truncated'] and r['prompt_tokens'] <= 110:
              b = pick(TOKS['UF1'][r['id']], 1500, 3700, W2, True)
              if b and b[0] >= 0.5: dW.append((r['id'],) + b); k += 1
          if k >= 3: break
      k = 0
      f ...
  ```

- **INFO** [1 no forward pass in the kernel] (cell 24): computes a forward-pass piece: rmsnorm
- **INFO** [1 no forward pass in the kernel] (cell 24): unembeds vectors to tokens (logit lens)
- **INFO** [1 no forward pass in the kernel] (cell 30): computes a forward-pass piece: rmsnorm
- **INFO** [1 no forward pass in the kernel] (cell 31): computes a forward-pass piece: rmsnorm
- **INFO** [1 no forward pass in the kernel] (cell 40): computes a forward-pass piece: rmsnorm
- **INFO** [1 no forward pass in the kernel] (cell 41): computes a forward-pass piece: rmsnorm
- **INFO** [1 no forward pass in the kernel] (cell 42): computes a forward-pass piece: rmsnorm
- **INFO** [1 no forward pass in the kernel] (cell 46): computes a forward-pass piece: rmsnorm
- **INFO** [1 no forward pass in the kernel] (cell 50): computes a forward-pass piece: rmsnorm
- **INFO** [1 no forward pass in the kernel] (cell 52): computes a forward-pass piece: rmsnorm
- **INFO** [1 no forward pass in the kernel] (cell 67): computes a forward-pass piece: rmsnorm
- **INFO** [1 no forward pass in the kernel] (cell 68): computes a forward-pass piece: rmsnorm
- **INFO** [1 no forward pass in the kernel] (cell 81): computes a forward-pass piece: rmsnorm
- **INFO** [1 no forward pass in the kernel] (cell 83): computes a forward-pass piece: rmsnorm
- **INFO** [1 no forward pass in the kernel] (cell 93): computes a forward-pass piece: rmsnorm
- **INFO** [1 no forward pass in the kernel] (cell 94): computes a forward-pass piece: rmsnorm
- **INFO** [1 no forward pass in the kernel] (cell 96): computes a forward-pass piece: rmsnorm
