"""Build E11's practice / held-out splits from MathOctopus (translated GSM8K train).

    python scripts/e11_prepare_practice.py            # downloads the raw file if missing

Writes `data/e11/{practice,heldout}_<lang>.jsonl` and `data/e11/splits.json` (git-ignored,
regenerable). MathOctopus has no Telugu; see `src/e11/practice.py`.
"""
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from e11 import practice as P  # noqa: E402

if not P.RAW.exists():
    P.RAW.parent.mkdir(parents=True, exist_ok=True)
    # curl, not Python: corporate TLS interception breaks Python's cert validation on the Mac.
    subprocess.run(["curl", "-sSfL", "-o", str(P.RAW), P.RAW_URL], check=True)
counts = P.build_splits()
for lang, c in sorted(counts.items()):
    print(f"{lang}: practice {c['practice']:5d}  heldout {c['heldout']:4d}")
