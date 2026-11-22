"""Build E11's math-task practice / held-out pools (MATH train, GSM8K train), decontaminated.

    python scripts/e11_prepare_math.py            # downloads the raw files if missing

Writes `data/e11/math/{practice,heldout}_{math,gsm8k}.jsonl` and `splits.json`, and downloads the
blog's own practice files to `data/e11/math_blog/` (all git-ignored, regenerable); see
`src/e11/math_task.py`.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from e11 import math_task as M  # noqa: E402

M.DATA_DIR.mkdir(parents=True, exist_ok=True)
M.download_blog()      # the blog's own practice files, for --protocol blog
counts = M.build_splits()
for pool, c in counts.items():
    print(f"{pool}: practice {c['practice']:5d}  heldout {c['heldout']:4d}")
print((M.DATA_DIR / "splits.json").read_text())
