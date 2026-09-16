#!/usr/bin/env python3
"""Read Preview/Acrobat annotations off a built paper PDF and locate them in the .tex source.

The round trip this supports: `main.pdf` is a build artifact and latexmk will clobber it, so the
annotation copy is a separate file (`review.pdf` by default). The author marks it up in Preview --
highlight a phrase, optionally attach a note -- saves, and this script prints every mark as a
numbered item carrying the highlighted text, the note, and the `sections/*.tex` line the text came
from. That last part is what makes the marks actionable: a highlight is only a rectangle until it
is tied back to the source line that has to be edited.

Source location is done by normalising both sides (lowercase, letters and digits only) and
substring-searching, which survives the things that make PDF text differ from TeX text -- ligatures,
hyphenation at a line break, `--` becoming an en dash, and inline math rendered to glyphs. It fails
gracefully: a highlight that spans a citation, a formula or a table cell simply reports no match and
is still listed, because a mark the author made is worth showing even when it cannot be traced.

Usage:
    read_annots.py [pdf] [--tex-root DIR] [--json]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

try:
    import pymupdf
except ImportError:  # pragma: no cover - the message is the whole point
    sys.exit("pymupdf is required: python3 -m pip install pymupdf")

# Preview writes these subtypes. FreeText is a typed-on-page box; Text is the sticky note.
MARKUP = {"Highlight", "StrikeOut", "Underline", "Squiggly"}
NOTE_ONLY = {"Text", "FreeText", "Ink", "Square", "Circle"}

# What each mark is taken to mean, so an unannotated highlight still carries an instruction.
INTENT = {
    "Highlight": "rephrase/look at",
    "StrikeOut": "cut",
    "Underline": "emphasis or terminology check",
    "Squiggly": "wrong or unclear",
    "Text": "note",
    "FreeText": "note",
    "Ink": "freehand mark",
    "Square": "region mark",
    "Circle": "region mark",
}


def norm(s: str) -> str:
    """Lowercase, keep only letters and digits. Kills ligatures' neighbours, hyphens, spacing."""
    return re.sub(r"[^a-z0-9]+", "", s.lower())


class TexIndex:
    """Normalised concatenation of the .tex sources with an offset -> (file, line) map."""

    def __init__(self, root: Path):
        self.entries = []  # (normalised_text, path, line_starts)
        for path in sorted(root.rglob("*.tex")):
            if any(part in {"sections_long", "aclref"} for part in path.parts):
                continue
            try:
                lines = path.read_text(encoding="utf-8").splitlines()
            except (OSError, UnicodeDecodeError):
                continue
            buf, starts = [], []
            pos = 0
            for lineno, line in enumerate(lines, start=1):
                # Comments never render, so they must not be matchable.
                stripped = re.sub(r"(?<!\\)%.*$", "", line)
                n = norm(stripped)
                starts.append((pos, lineno))
                pos += len(n)
                buf.append(n)
            self.entries.append(("".join(buf), path, starts))

    def find(self, text: str):
        """Return (path, line) for the first source location containing `text`, else None."""
        needle = norm(text)
        if len(needle) < 12:  # too short to be distinctive; a false hit is worse than none
            return None
        for hay, path, starts in self.entries:
            idx = hay.find(needle)
            if idx == -1:
                continue
            line = starts[0][1]
            for pos, lineno in starts:
                if pos > idx:
                    break
                line = lineno
            return path, line
        return None


def covered_text(page, annot) -> str:
    """Text under a markup annotation, read from its quad points rather than its bounding box.

    The bounding box of a highlight spanning a line break covers the full column width including
    text the author did not mark; the quads are per-line and do not.
    """
    verts = annot.vertices
    if not verts:
        return page.get_text("text", clip=annot.rect).strip()
    chunks = []
    # Quads arrive as four corner points per marked line.
    for i in range(0, len(verts), 4):
        quad = verts[i : i + 4]
        if len(quad) < 4:
            break
        rect = pymupdf.Quad(*quad).rect
        chunks.append(page.get_text("text", clip=rect).strip())
    return " ".join(c for c in chunks if c)


def nearest_line(page, rect) -> str:
    """The rendered text line closest to a note icon.

    A sticky note is a ~20pt icon dropped beside the text, so clipping to its own rectangle returns
    a fragment of whatever it happens to overlap ("lab t"). What the author meant is the line they
    parked it next to, so find that instead: same column, smallest vertical distance.
    """
    cx, cy = (rect.x0 + rect.x1) / 2, (rect.y0 + rect.y1) / 2
    mid = page.rect.width / 2
    best, best_d = "", float("inf")
    for block in page.get_text("dict").get("blocks", []):
        for line in block.get("lines", []):
            x0, y0, x1, y1 = line["bbox"]
            if (x0 > mid) != (cx > mid):  # different column
                continue
            d = abs((y0 + y1) / 2 - cy)
            if d < best_d:
                text = "".join(span["text"] for span in line["spans"]).strip()
                if len(text) > 3:
                    best, best_d = text, d
    return best


def collect(pdf_path: Path, tex_root: Path):
    doc = pymupdf.open(pdf_path)
    index = TexIndex(tex_root)
    out = []
    for pno, page in enumerate(doc, start=1):
        marks = []
        for annot in page.annots() or []:
            sub = annot.type[1]
            if sub not in MARKUP and sub not in NOTE_ONLY:
                continue
            info = annot.info
            text = covered_text(page, annot) if sub in MARKUP else ""
            # Preview puts a sticky note's body in `content`; a typed FreeText box too.
            note = (info.get("content") or "").strip()
            anchored = sub in MARKUP
            if not anchored:
                text = nearest_line(page, annot.rect)
            hit = index.find(text) if text else None
            marks.append(
                {
                    "page": pno,
                    "y": annot.rect.y0,
                    "x": annot.rect.x0,
                    "kind": sub,
                    "intent": INTENT.get(sub, sub),
                    "author": (info.get("title") or "").strip(),
                    "anchored": anchored,
                    "text": re.sub(r"\s+", " ", text),
                    "note": note,
                    "source": (
                        f"{hit[0].relative_to(tex_root.parent)}:{hit[1]}" if hit else None
                    ),
                }
            )
        # Two columns: order by column, then down the page, so the list reads in reading order.
        mid = page.rect.width / 2
        marks.sort(key=lambda m: (m["x"] > mid, m["y"]))
        out.extend(marks)
    doc.close()
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pdf", nargs="?", default="paper/workshop/review.pdf")
    ap.add_argument("--tex-root", default="paper/workshop/sections")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    pdf_path = Path(args.pdf)
    if not pdf_path.exists():
        return print(f"no such PDF: {pdf_path}") or 1
    tex_root = Path(args.tex_root)

    marks = collect(pdf_path, tex_root)
    if args.json:
        print(json.dumps(marks, indent=2))
        return 0

    if not marks:
        print(f"{pdf_path}: no annotations found.")
        print("In Preview: select text -> Tools > Annotate > Highlight, then File > Save (cmd-S).")
        return 0

    print(f"{len(marks)} annotation(s) in {pdf_path}\n")
    for i, m in enumerate(marks, start=1):
        who = f" [{m['author']}]" if m["author"] else ""
        print(f"--- #{i}  p.{m['page']}  {m['kind']} ({m['intent']}){who}")
        if m["source"]:
            print(f"    source: {m['source']}")
        if m["text"]:
            label = "text" if m["anchored"] else "near"
            print(f'    {label}:   "{m["text"]}"')
        if m["note"]:
            print(f"    NOTE:   {m['note']}")
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
