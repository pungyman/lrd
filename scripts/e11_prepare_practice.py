"""Build E11's practice / held-out splits from MathOctopus (translated GSM8K train).

    python scripts/e11_prepare_practice.py            # downloads the raw file if missing
    python scripts/e11_prepare_practice.py --te       # Telugu, from Sarvam's translated GSM8K test

Writes `data/e11/{practice,heldout}_<lang>.jsonl` and `data/e11/splits.json` (git-ignored,
regenerable). MathOctopus has no Telugu; `--te` builds `{practice,heldout}_te.jsonl` and
`splits_te.json` from `sarvamai/gsm8k-indic` minus every MGSM problem (see
`practice.build_te_splits`), and leaves the other languages alone.
"""
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from e11 import practice as P  # noqa: E402


def fetch(path: Path, url: str) -> None:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        # curl, not Python: corporate TLS interception breaks Python's cert validation on the Mac.
        subprocess.run(["curl", "-sSfL", "-o", str(path), url], check=True)


if "--te" in sys.argv[1:]:
    from benchmarks import _load_hf_split  # noqa: E402
    fetch(P.TE_RAW, P.TE_URL)
    mgsm_en = [r["question"] for r in _load_hf_split("mgsm", "en", "test")]
    c = P.build_te_splits(mgsm_en)
    print(f"te: practice {c['practice']:5d}  heldout {c['heldout']:4d}")
    sys.exit(0)

fetch(P.RAW, P.RAW_URL)
counts = P.build_splits()
for lang, c in sorted(counts.items()):
    print(f"{lang}: practice {c['practice']:5d}  heldout {c['heldout']:4d}")
