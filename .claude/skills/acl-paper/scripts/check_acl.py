#!/usr/bin/env python3
"""Compliance check for the Multi-LLL 2026 / *ACL submission in paper/workshop.

Everything here maps to a rule in paper/workshop/aclref/formatting.md or to the workshop call.
Nothing here is stylistic taste. Run it before every submission upload:

    python3 .claude/skills/acl-paper/scripts/check_acl.py --build

Exit code is 1 if any FAIL fired. WARNs are judgement calls and do not fail the run.
Stdlib only, so it works on the login node and on a bare python3.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

# --- venue constants ---------------------------------------------------------------------
# Multi-LLL 2026 (AACL-IJCNLP 2026 workshop): "up to 8 pages in the main body, with unlimited
# but reasonable references and appendices". Double-blind. Deadline 2026-09-15.
BODY_PAGE_LIMIT = 8
ABSTRACT_WORD_LIMIT = 200          # formatting.md
A4_PT = (595.276, 841.89)          # 21 x 29.7 cm, what acl.sty's geometry produces

# Pinned at vendoring time; see paper/workshop/aclref/PROVENANCE.md. The call forbids editing
# these, and an edited style file is a desk-reject risk, so drift must be loud.
STYLE_MD5 = {
    "acl.sty": "e2c027f483aa40e577ed34264c8b0655",
    "acl_natbib.bst": "bb9ea745fc0a84096e0948d1c1b99bbe",
}

# Packages that fight acl.sty over the page geometry or the type size. acl.sty owns all of these;
# loading them is both a formatting violation and the classic way papers get desk-rejected for
# "abusing font sizes/spacing".
BANNED_PACKAGES = {
    "geometry": "acl.sty already sets a4paper/margin=2.5cm; loading geometry overrides the required margins",
    "fullpage": "changes the required margins",
    "setspace": "the guidelines require single spacing",
    "titlesec": "overrides the required section-heading sizes",
}

FAILS: list[str] = []
WARNS: list[str] = []
OKS: list[str] = []


def fail(msg: str) -> None:
    FAILS.append(msg)


def warn(msg: str) -> None:
    WARNS.append(msg)


def ok(msg: str) -> None:
    OKS.append(msg)


# --- A. style-file integrity -------------------------------------------------------------
def check_style_files(root: Path) -> None:
    for name, want in STYLE_MD5.items():
        p = root / name
        if not p.exists():
            fail(f"{name} is missing from {root} — the build cannot use the official template")
            continue
        got = hashlib.md5(p.read_bytes()).hexdigest()
        if got != want:
            fail(
                f"{name} has been MODIFIED (md5 {got}, expected {want}). Authors may not modify "
                f"the ACL style files. Restore it from the upstream commit pinned in "
                f"aclref/PROVENANCE.md and solve the layout problem in the prose instead."
            )
        else:
            ok(f"{name} matches upstream")


# --- B. preamble hygiene -----------------------------------------------------------------
def check_preamble(main: Path) -> str:
    src = main.read_text()
    body = re.sub(r"(?m)^\s*%.*$", "", src)  # strip whole-line comments before pattern matching

    m = re.search(r"\\documentclass(\[[^\]]*\])?\{article\}", body)
    if not m:
        fail(f"{main.name}: first line must be \\documentclass[11pt]{{article}}")
    elif "11pt" not in (m.group(1) or ""):
        fail(f"{main.name}: documentclass options are {m.group(1)!r}; the template requires 11pt")
    else:
        ok("documentclass is 11pt article")

    macl = re.search(r"\\usepackage(\[([^\]]*)\])?\{acl\}", body)
    if not macl:
        fail(f"{main.name}: does not load the ACL style (\\usepackage[review]{{acl}})")
        mode = "unknown"
    else:
        opts = (macl.group(2) or "").split(",")
        opts = [o.strip() for o in opts if o.strip()]
        if "review" in opts:
            mode = "review"
            ok("acl.sty loaded in [review] mode — anonymised, line-numbered, page-numbered")
        elif "preprint" in opts:
            mode = "preprint"
            warn("acl.sty is in [preprint] mode: NOT anonymous. Multi-LLL 2026 is double-blind — "
                 "use [review] for the submission.")
        else:
            mode = "final"
            warn("acl.sty is in final mode: no line numbers, no anonymisation. Multi-LLL 2026 is "
                 "double-blind — use [review] for the submission, final only for camera-ready.")

    for pkg, why in BANNED_PACKAGES.items():
        if re.search(r"\\usepackage(\[[^\]]*\])?\{[^}]*\b" + re.escape(pkg) + r"\b[^}]*\}", body):
            fail(f"{main.name}: loads `{pkg}` — {why}")

    if len(re.findall(r"\\bibliographystyle\{", body)) > 0:
        fail(f"{main.name}: has \\bibliographystyle. acl.sty already issues it, and a second one is "
             f"a BibTeX hard error ('Illegal, another \\bibstyle command'). Delete the line.")
    else:
        ok("no duplicate \\bibliographystyle")

    if mode == "review" and re.search(r"\\author\{[^}]*(?:@|\\thanks)", body, re.S):
        warn(f"{main.name}: \\author block carries an email or \\thanks. [review] suppresses it, but "
             f"keep identifying detail out of the source in case the option is flipped by accident.")
    return mode


# --- C. anonymity sweep over the prose ---------------------------------------------------
DEANON = [
    (r"\bour (?:previous|prior|earlier) work\b", "self-reference; phrase as third person"),
    (r"github\.com/(?!acl-org)", "a repository URL can deanonymise; use an anonymised mirror"),
    (r"huggingface\.co/(?!datasets/facebook|Qwen|deepseek|mistralai|meta-llama|google)",
     "a personal HF repo URL can deanonymise"),
]


def check_anonymity(secdirs: list[Path], mode: str) -> None:
    if mode != "review":
        return
    hits = 0
    for d in secdirs:
        for f in sorted(d.glob("*.tex")):
            text = f.read_text()
            for pat, why in DEANON:
                for m in re.finditer(pat, text, re.I):
                    line = text[: m.start()].count("\n") + 1
                    warn(f"{f}:{line}: possible de-anonymisation ({m.group(0)!r}) — {why}")
                    hits += 1
    if not hits:
        ok("no obvious de-anonymisation markers in the section sources")


# --- D. abstract length ------------------------------------------------------------------
def check_abstract(path: Path) -> None:
    if not path.exists():
        return
    text = path.read_text()
    text = re.sub(r"(?m)^\s*%.*$", "", text)
    text = re.sub(r"\\cite[a-z]*\*?(\[[^\]]*\])*\{[^}]*\}", "CITE", text)
    text = re.sub(r"\$[^$]*\$", "MATH", text)
    text = re.sub(r"\\[a-zA-Z]+\{?", " ", text)
    words = [w for w in re.split(r"\s+", text) if w.strip(r"{}[]().,;:")]
    n = len(words)
    if n > ABSTRACT_WORD_LIMIT:
        fail(f"abstract is ~{n} words; the limit is {ABSTRACT_WORD_LIMIT}")
    else:
        ok(f"abstract ~{n} words (limit {ABSTRACT_WORD_LIMIT})")


# --- E. build and log analysis -----------------------------------------------------------
def build(root: Path, main: Path) -> bool:
    if shutil.which("latexmk") is None:
        warn("latexmk not on PATH; skipping --build (install MacTeX/TeX Live)")
        return False
    r = subprocess.run(
        ["latexmk", "-pdf", "-interaction=nonstopmode", main.name],
        cwd=root, capture_output=True, text=True,
    )
    if r.returncode != 0:
        tail = "\n      ".join((r.stdout + r.stderr).strip().splitlines()[-12:])
        fail(f"latexmk failed (rc={r.returncode}):\n      {tail}")
        return False
    ok("latexmk build clean")
    return True


def check_log(log: Path) -> None:
    if not log.exists():
        warn(f"{log.name} not found; run with --build first")
        return
    text = log.read_text(errors="replace")

    undef_cite = sorted(set(re.findall(r"Citation `([^']+)' .*undefined", text)))
    undef_ref = sorted(set(re.findall(r"Reference `([^']+)' .*undefined", text)))
    if undef_cite:
        fail(f"{len(undef_cite)} undefined citation(s): {', '.join(undef_cite[:8])}"
             + (" …" if len(undef_cite) > 8 else ""))
    if undef_ref:
        fail(f"{len(undef_ref)} undefined reference(s): {', '.join(undef_ref[:8])}")
    if not undef_cite and not undef_ref:
        ok("no undefined citations or references")

    # An Overfull \hbox is text sticking out past the column edge — a literal margin violation
    # when it is more than a rounding error. 5pt is the usual tolerance before it is visible.
    over = [float(x) for x in re.findall(r"Overfull \\hbox \(([\d.]+)pt too wide\)", text)]
    bad = [x for x in over if x > 5.0]
    if bad:
        fail(f"{len(bad)} overfull hbox(es) over 5pt (worst {max(bad):.1f}pt) — text is running "
             f"into the margin. Rewrap the line, add \\- hyphenation points, or shrink the float.")
    elif over:
        warn(f"{len(over)} overfull hbox(es), all under 5pt (worst {max(over):.1f}pt)")
    else:
        ok("no overfull hboxes")

    m = re.search(r"Output written on \S+ \((\d+) pages", text)
    if m:
        ok(f"PDF is {m.group(1)} pages total (references and appendices are unlimited)")


def check_pages(aux: Path, log: Path) -> None:
    """Body length. Needs \\label{end:body} at the very end of the last body section."""
    if not aux.exists():
        warn("main.aux not found; run with --build first")
        return
    m = re.search(r"\\newlabel\{end:body\}\{\{[^}]*\}\{(\d+)\}", aux.read_text())
    if not m:
        warn("no \\label{end:body} found — add it as the last line of the conclusion so the body "
             "page count can be measured separately from references and appendices")
        return
    n = int(m.group(1))
    if n > BODY_PAGE_LIMIT:
        fail(f"main body ends on page {n}; the limit is {BODY_PAGE_LIMIT}")
    else:
        ok(f"main body ends on page {n} of {BODY_PAGE_LIMIT} "
           f"({BODY_PAGE_LIMIT - n} page(s) of headroom)")


def check_pdf(pdf: Path) -> None:
    if not pdf.exists():
        warn(f"{pdf.name} not found; run with --build first")
        return
    gs = shutil.which("gs")
    if gs:
        r = subprocess.run(
            [gs, "-q", "-dNODISPLAY", "-dNOSAFER", "-c",
             f"({pdf}) (r) file runpdfbegin 1 pdfgetpage /MediaBox get == quit"],
            capture_output=True, text=True,
        )
        nums = re.findall(r"[\d.]+", r.stdout)
        if len(nums) == 4:
            w, h = float(nums[2]), float(nums[3])
            if abs(w - A4_PT[0]) > 2 or abs(h - A4_PT[1]) > 2:
                fail(f"page size is {w:.0f}x{h:.0f}pt; ACL requires A4 "
                     f"({A4_PT[0]:.0f}x{A4_PT[1]:.0f}pt). Do not pass letterpaper.")
            else:
                ok("page size is A4")

    if shutil.which("pdffonts"):
        r = subprocess.run(["pdffonts", str(pdf)], capture_output=True, text=True)
        rows = r.stdout.strip().splitlines()[2:]
        noemb = [ln for ln in rows if len(ln.split()) > 3 and ln.split()[-3] == "no"]
        if noemb:
            fail(f"{len(noemb)} font(s) not embedded in the PDF — ACL requires every font embedded:\n      "
                 + "\n      ".join(noemb))
        else:
            ok("all fonts embedded (pdffonts)")
        if "Type 3" in r.stdout:
            warn("PDF contains Type 3 fonts (usually from matplotlib). They satisfy the embedding "
                 "rule but render badly on screen — see the figure check below.")
    else:
        warn("pdffonts not installed, so the whole-PDF font check was skipped. "
             "`brew install poppler` gives you the exact command the ACL guidelines name.")


# --- F. figures --------------------------------------------------------------------------
def check_figures(root: Path, secdirs: list[Path]) -> None:
    """ACL: figures should use vector graphics and fonts conforming to the document fonts."""
    used: set[str] = set()
    for d in secdirs:
        for f in d.glob("*.tex"):
            used |= set(re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", f.read_text()))
    if not used:
        return

    figdirs = [root / "figures", root / "figures" / "E3", root / "figures" / "E8", root / "figures" / "E10"]
    type3, missing, raster = [], [], []
    for stem in sorted(used):
        cands = [d / (stem + ext) for d in figdirs for ext in (".pdf", ".eps")]
        pdfs = [c for c in cands if c.exists()]
        if not pdfs:
            png = [d / (stem + ext) for d in figdirs for ext in (".png", ".jpg")]
            if any(p.exists() for p in png):
                raster.append(stem)
            else:
                missing.append(stem)
            continue
        blob = pdfs[0].read_bytes()
        if b"/Type3" in blob:
            type3.append(pdfs[0].relative_to(root).as_posix())
        elif b"/ObjStm" not in blob and b"/BaseFont" in blob and b"/FontFile" not in blob:
            fail(f"{pdfs[0].relative_to(root)}: names fonts but embeds none — ACL requires all "
                 f"fonts in PDF graphics to be embedded")

    if missing:
        fail(f"included figure(s) with no file found: {', '.join(missing)}")
    if raster:
        warn(f"included as raster only (no .pdf/.eps): {', '.join(raster)}. ACL asks for vector "
             f"graphics where possible.")
    if type3:
        warn(f"{len(type3)} figure(s) use Type 3 fonts, matplotlib's default. They are embedded so "
             f"they pass, but they look poor on screen and mix badly with the document's Times. Fix "
             f"once in the figure scripts:\n      "
             f"plt.rcParams.update({{'pdf.fonttype': 42, 'ps.fonttype': 42,\n"
             f"          'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif']}})\n      "
             + "\n      ".join(type3[:6]))
    if not (missing or raster or type3):
        ok("figures are vector with conforming embedded fonts")


# --- G. bibliography ---------------------------------------------------------------------
# ACL's rule is "do not abbreviate given names to initials, *unless they are normally written as
# initials*" (aclref/formatting.md line 137). The initials test below cannot see that exemption, so
# it flags authors whose canonical published form genuinely contains an initial. These keys were
# checked against the authoritative record on 2026-09-15 and are exempt; anything not listed here
# is still reported. Verify before adding to this set -- an unverified entry silences a real fault.
CANONICAL_INITIALS = {
    # arXiv 2308.10248 lists "Juan J. Vazquez" exactly.
    "turner2023steering",
    # "J. Zico Kolter" is the form used throughout his work and on CMU's own faculty pages.
    "sun2024massive",
}


def check_bib(bib: Path) -> None:
    if not bib.exists():
        warn(f"{bib} not found")
        return
    src = bib.read_text()
    entries = re.findall(r"@\w+\s*\{\s*([^,]+),(.*?)\n\}", src, re.S)
    missing = [k.strip() for k, b in entries
               if not re.search(r"^\s*(doi|url)\s*=", b, re.M | re.I)]
    if missing:
        warn(f"{len(missing)}/{len(entries)} bib entries have neither doi nor url. ACL: "
             f"\"DOIs are mandatory when available; ACL Anthology links are an acceptable "
             f"alternative.\" Missing: {', '.join(missing)}")
    else:
        ok(f"all {len(entries)} bib entries carry a doi or url")

    for k, b in entries:
        if k.strip() in CANONICAL_INITIALS:
            continue
        for a in re.findall(r"author\s*=\s*[{\"](.*?)[}\"],?\s*\n", b, re.S):
            if re.search(r"\b[A-Z]\.\s", a):
                warn(f"bib entry {k.strip()}: author names look abbreviated to initials — ACL asks "
                     f"for full given names in the references")
                break


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="paper/workshop", help="directory holding main.tex")
    ap.add_argument("--main", default="main.tex")
    ap.add_argument("--build", action="store_true", help="run latexmk before checking")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    main_tex = root / args.main
    if not main_tex.exists():
        print(f"error: {main_tex} not found (run from the repo root, or pass --root)")
        return 2

    secdirs = [d for d in (root / "sections", root / "sections_long") if d.is_dir()]
    # sections_long is the working long-form draft, not the submission; keep it out of the checks.
    secdirs = [root / "sections"] if (root / "sections").is_dir() else secdirs

    check_style_files(root)
    mode = check_preamble(main_tex)
    check_anonymity(secdirs, mode)
    check_abstract(root / "sections" / "abstract.tex")
    check_figures(root, secdirs)
    check_bib((root / ".." / "references.bib").resolve())

    if args.build:
        build(root, main_tex)
    stem = main_tex.stem
    check_log(root / f"{stem}.log")
    check_pages(root / f"{stem}.aux", root / f"{stem}.log")
    check_pdf(root / f"{stem}.pdf")

    print()
    for m in OKS:
        print(f"  ok   {m}")
    for m in WARNS:
        print(f"  WARN {m}")
    for m in FAILS:
        print(f"  FAIL {m}")
    print()
    print(f"{len(OKS)} ok, {len(WARNS)} warn, {len(FAILS)} fail")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
