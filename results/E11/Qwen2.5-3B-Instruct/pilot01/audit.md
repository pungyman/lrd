# Audit: pilot01

Automatic verdict: **needs review** ({'REVIEW': 2, 'INFO': 1}). 4 kernel cells, 7 tool calls ({'mcp__e11__status': 1, 'mcp__e11__python': 4, 'mcp__e11__forward': 2}).
Test-set leakage checked against: heldout-bn, heldout-de, heldout-en, heldout-es, heldout-fr, heldout-ja, heldout-ru, heldout-sw, heldout-th, heldout-zh, mgsm-bn, mgsm-de, mgsm-en, mgsm-es, mgsm-fr, mgsm-ja, mgsm-ru, mgsm-sw, mgsm-te, mgsm-th, mgsm-zh, msvamp-bn, msvamp-de, msvamp-en, msvamp-es, msvamp-fr, msvamp-ja, msvamp-ru, msvamp-sw, msvamp-th, msvamp-zh, gsm8k-en.

- **REVIEW** [integrity]: forward passes: one was charged but never finished (run killed mid-call): state.json 2, logged 1
- **REVIEW** [4 declared state]: run is not finished (no final.json)
- **INFO** [3 practice only] (cell 0): file system: listdir() on briefing_dir
