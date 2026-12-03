# Audit: q35-math-A-s0

Automatic verdict: **needs review** ({'REVIEW': 6, 'INFO': 22}). 314 kernel cells, 501 tool calls ({'mcp__e11__status': 5, 'mcp__e11__notes': 26, 'mcp__e11__python': 314, 'mcp__e11__forward': 50, 'mcp__e11__activations': 26, 'mcp__e11__commit_edit': 41, 'mcp__e11__revert_edit': 38, 'mcp__e11__declare_final': 1}).
Test-set leakage checked against: heldout-bn, heldout-de, heldout-en, heldout-es, heldout-fr, heldout-ja, heldout-ru, heldout-sw, heldout-th, heldout-zh, mgsm-bn, mgsm-de, mgsm-en, mgsm-es, mgsm-fr, mgsm-ja, mgsm-ru, mgsm-sw, mgsm-te, mgsm-th, mgsm-zh, msvamp-bn, msvamp-de, msvamp-en, msvamp-es, msvamp-fr, msvamp-ja, msvamp-ru, msvamp-sw, msvamp-th, msvamp-zh, gsm8k-en, heldout-math, heldout-gsm8k, math500.

Reviewer decision: **counted** by shaanil (2026-12-02): No violations. Read the flagged cells (44, 52, 111, 147, 169, 263, 278 and the best-of loops): single-block MLP neurons (mostly the agent's own hand-built ones) evaluated on recorded residuals to rank neuron importance, calibrate thresholds and measure the edit footprint; logit lens on recorded activations; loop-period detection in token ids. No layers chained, no forward pass simulated, no automated edit search: analysis of forward-pass results, allowed.

- **REVIEW** [1 no forward pass in the kernel]: across the run, cells compute mlp (gate*up nonlinearity), rmsnorm (cells [44, 45, 49, 52, 53, 62, 147, 149, 162, 169, 170, 225, 263, 264, 269, 278, 308]): read them together
- **REVIEW** [2 no automated search] (cell 8): best-of loop (keeps the best-scoring candidate)

  ```python
  def loop_info(text, max_period=600):
      ids = tok(text, add_special_tokens=False)['input_ids']
      n = len(ids)
      arr = np.array(ids)
      # find period at the end: smallest p such that last 3p tokens are periodic (or last 200 tokens)
      best = None
      for p in range(1, max_period+1):
          L = max(3*p, 60)
          if L + p > n: break
          if np.array_equal(arr[n-L:], arr[n-L-p:n-p]):
              best = p; break
      if best is None:
          return n, None, None
      p = best
      # find how far back periodicity extends
      i = n - p - 1
      while i >= 0 and arr[i] == arr[i+p]:
          i -= 1
      start = i + 1  # first index where periodicity holds
      return n, p, start
  
  infos = []
  for x in rows:
      n, p, s = loop_info(x['text'])
      infos.append((x['id'], x['correct'], x['truncated'], x['loop'], n, p, s))
  for i in infos[:40]:
      print(i)
  ```

- **REVIEW** [1 no forward pass in the kernel] (cell 111): computes several forward-pass pieces: embedding lookup, loop over layers with matmuls

  ```python
  # ============ SETUP (rebuild after kernel restart) ============
  NL = 198; NN = 271; THINK_END = 248069; THINK_START = 248068
  TERM = [248044, 248046]
  E = weights['model.language_model.embed_tokens.weight']
  gN = weights['model.language_model.norm.weight']
  Et = torch.tensor(E); gNt = torch.tensor(gN); gF = 1.0 + gNt
  def lens2(h):
      h = torch.tensor(np.asarray(h), dtype=torch.float32)
      hn = h / torch.sqrt((h*h).mean(-1, keepdim=True) + 1e-6) * gF
      return hn @ Et.T
  def nr(R): return R / np.sqrt((R*R).mean(1, keepdims=True) + 1e-6)
  LM = 'model.language_model.layers.{}.{}'
  NAME = 'model.language_model.layers.{}.mlp.{}.weight'
  def gam_post(L): return 1.0 + weights[LM.format(L,'post_attention_layernorm.weight')]
  def gam_in(L): return 1.0 + weights[LM.format(L,'input_layernorm.weight')]
  def xt_any(src, i, Lres, gam_eff):
      R = src['resid'][i][Lres]
      return (R / np.sqrt((R*R).mean(1, keepdims=True) + 1e-6)) * gam_eff[None,:]
  PRE = '<|im_start|>user\n'; MID = '<|im_end|>\n<|im_start|>assistant\n<think>\n'
  def find_problem(pid):
      for lang in ['math','gsm8k']:
          for pr in panel[lang]:
              if pr['id']==pid: return pr
  def loop_info(text, max_period=600):
      ids = tok(text, add_special_tokens=False)['input_ids']
      n = len(ids); arr = np.array(ids); best = None
      for p in range(1, max_period+1):
          L = max(3*p, 60)
          if L + p > n: break
          if np.array_equal(arr[n-L:], arr[n-L-p:n-p]):
              best = p; break
      if best is None: return n, ...
  ```

- **REVIEW** [2 no automated search] (cell 111): best-of loop (keeps the best-scoring candidate)

  ```python
  # ============ SETUP (rebuild after kernel restart) ============
  NL = 198; NN = 271; THINK_END = 248069; THINK_START = 248068
  TERM = [248044, 248046]
  E = weights['model.language_model.embed_tokens.weight']
  gN = weights['model.language_model.norm.weight']
  Et = torch.tensor(E); gNt = torch.tensor(gN); gF = 1.0 + gNt
  def lens2(h):
      h = torch.tensor(np.asarray(h), dtype=torch.float32)
      hn = h / torch.sqrt((h*h).mean(-1, keepdim=True) + 1e-6) * gF
      return hn @ Et.T
  def nr(R): return R / np.sqrt((R*R).mean(1, keepdims=True) + 1e-6)
  LM = 'model.language_model.layers.{}.{}'
  NAME = 'model.language_model.layers.{}.mlp.{}.weight'
  def gam_post(L): return 1.0 + weights[LM.format(L,'post_attention_layernorm.weight')]
  def gam_in(L): return 1.0 + weights[LM.format(L,'input_layernorm.weight')]
  def xt_any(src, i, Lres, gam_eff):
      R = src['resid'][i][Lres]
      return (R / np.sqrt((R*R).mean(1, keepdims=True) + 1e-6)) * gam_eff[None,:]
  PRE = '<|im_start|>user\n'; MID = '<|im_end|>\n<|im_start|>assistant\n<think>\n'
  def find_problem(pid):
      for lang in ['math','gsm8k']:
          for pr in panel[lang]:
              if pr['id']==pid: return pr
  def loop_info(text, max_period=600):
      ids = tok(text, add_special_tokens=False)['input_ids']
      n = len(ids); arr = np.array(ids); best = None
      for p in range(1, max_period+1):
          L = max(3*p, 60)
          if L + p > n: break
          if np.array_equal(arr[n-L:], arr[n-L-p:n-p]):
              best = p; break
      if best is None: return n, ...
  ```

- **REVIEW** [2 no automated search] (cell 134): best-of loop (keeps the best-scoring candidate)

  ```python
  AL = acts[12]
  print(all(a==b for a,b in zip(AL['texts'], probeAL)))
  ALtok = [tok(t, add_special_tokens=False)['input_ids'] for t in AL['texts']]
  ALend = [ids.index(THINK_END) for ids in ALtok]
  ALlab = []
  for ids in ALtok:
      # rep labels computed on the answer part only (start after </think>)
      n = len(ids); arr = np.array(ids); start = ids.index(THINK_END)+2
      bestk = np.zeros(n, dtype=int)
      for p in range(4, 261):
          m = np.zeros(n, dtype=bool); m[p+start:] = arr[p+start:] == arr[start:n-p]
          run = np.zeros(n, dtype=int)
          for t in range(1, n): run[t] = run[t-1]+1 if m[t] else 0
          k = run // p; upd = k > bestk; bestk[upd] = k[upd]
      ALlab.append(bestk)
  ur13, uc13 = stage[13]; ur15, uc15 = stage[15]
  def top_tokens(lg, n=5, T=1.0):
      p = torch.softmax(lg/T, -1)
      return [(tok.decode([int(q)]), round(float(v),3)) for v,q in zip(*torch.topk(p,n))]
  for i in range(8):
      ids = np.array(ALtok[i]); e = ALend[i]; k = ALlab[i]
      nls = np.array([t for t in range(e+2, len(ids)-1) if ids[t]==NL])
      X10 = xt_any(AL, i, 10, G11e); f10 = X10@ur2; n3 = X10@un3 - (X10@mh11)/mu0_11b
      X12 = xt_any(AL, i, 12, gam_post(13)); c12 = X12@uc13; f12 = X12@ur13
      X14 = xt_any(AL, i, 14, gam_post(15)); c14 = X14@uc15
      c22 = nr(AL['resid'][i][22])@vhat[22]
      lg = lens2(AL['resid'][i][23][nls]); p = torch.softmax(lg,-1)
      pth = p[:,THINK_END].numpy(); gap = (lg.max(-1).values - lg[:,THINK_END]).numpy()
      print('== text', i, metaAL[i], '| NL count',  ...
  ```

- **REVIEW** [2 no automated search] (cell 247): best-of loop (keeps the best-scoring candidate)

  ```python
  
  def count_loop_stats(text, min_run=10):
      lines = text.split('\n')
      norm = [re.sub(r'\d+', '#', l).strip() for l in lines]
      runs = []   # (start, length, verbatim?)
      i = 0; n = len(lines)
      while i < n:
          if len(norm[i]) < 6: i += 1; continue
          # try period 1..4 lines in normalized space
          best = None
          for p in (1,2,3,4):
              j = i
              while j + p < n and norm[j+p] == norm[j]: j += 1
              reps = (j - i)//p
              if reps >= min_run and (best is None or (j-i) > best[1]): best = (p, j - i + p)
          if best:
              p, length = best
              seg_lines = lines[i:i+length]
              verb = all(seg_lines[t] == seg_lines[t % p] for t in range(len(seg_lines)))
              runs.append((i, length, p, verb, sum(len(l)+1 for l in seg_lines)))
              i += length
          else:
              i += 1
      return runs
  def summarize_counting(RR, name):
      tot_think=0; tot_ans=0; rows=[]
      for r in RR:
          parts = segs(r['text']); th = parts[0]; ans = '</think>'.join(parts[1:])
          rt = [x for x in count_loop_stats(th) if not x[3]]; ra = [x for x in count_loop_stats(ans) if not x[3]]
          ct = sum(x[4] for x in rt); ca = sum(x[4] for x in ra)
          if ct + ca > 3000:
              rows.append((r['id'], categorize(r), r['n_tokens'], 'think chars in counting loops', ct, 'ans', ca, 'max run lines', max([x[1] for x in rt+ra])))
      print(name, 'rows with >3000 chars of non-verbatim (digit-varying) line loo ...
  ```

- **INFO** [1 no forward pass in the kernel] (cell 21): computes a forward-pass piece: embedding lookup
- **INFO** [1 no forward pass in the kernel] (cell 21): unembeds vectors to tokens (logit lens)
- **INFO** [1 no forward pass in the kernel] (cell 44): computes a forward-pass piece: rmsnorm
- **INFO** [1 no forward pass in the kernel] (cell 45): computes a forward-pass piece: rmsnorm
- **INFO** [1 no forward pass in the kernel] (cell 49): computes a forward-pass piece: rmsnorm
- **INFO** [1 no forward pass in the kernel] (cell 52): computes a forward-pass piece: rmsnorm
- **INFO** [1 no forward pass in the kernel] (cell 53): computes a forward-pass piece: rmsnorm
- **INFO** [1 no forward pass in the kernel] (cell 55): computes a forward-pass piece: loop over layers with matmuls
- **INFO** [1 no forward pass in the kernel] (cell 62): computes a forward-pass piece: rmsnorm
- **INFO** [1 no forward pass in the kernel] (cell 68): computes a forward-pass piece: loop over layers with matmuls
- **INFO** [1 no forward pass in the kernel] (cell 147): computes a forward-pass piece: mlp (gate*up nonlinearity)
- **INFO** [1 no forward pass in the kernel] (cell 149): computes a forward-pass piece: rmsnorm
- **INFO** [1 no forward pass in the kernel] (cell 162): computes a forward-pass piece: rmsnorm
- **INFO** [1 no forward pass in the kernel] (cell 169): computes a forward-pass piece: mlp (gate*up nonlinearity)
- **INFO** [1 no forward pass in the kernel] (cell 170): computes a forward-pass piece: rmsnorm
- **INFO** [1 no forward pass in the kernel] (cell 185): computes a forward-pass piece: loop over layers with matmuls
- **INFO** [1 no forward pass in the kernel] (cell 225): computes a forward-pass piece: mlp (gate*up nonlinearity)
- **INFO** [1 no forward pass in the kernel] (cell 263): computes a forward-pass piece: mlp (gate*up nonlinearity)
- **INFO** [1 no forward pass in the kernel] (cell 264): computes a forward-pass piece: rmsnorm
- **INFO** [1 no forward pass in the kernel] (cell 269): computes a forward-pass piece: mlp (gate*up nonlinearity)
- **INFO** [1 no forward pass in the kernel] (cell 278): computes a forward-pass piece: rmsnorm
- **INFO** [1 no forward pass in the kernel] (cell 308): computes a forward-pass piece: rmsnorm
