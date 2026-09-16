---
name: acl-paper
description: Formatting and compliance rules for the Multi-LLL 2026 (AACL-IJCNLP) workshop submission in paper/workshop, which must use the unmodified official ACL template. Use whenever drafting, editing, compiling, restructuring or checking that paper — its sections, figures, tables, bibliography or preamble — and before any submission upload.
---

# The ACL submission in `paper/workshop`

The paper is `paper/workshop/main.tex`, built with the official ACL template vendored unmodified at
`paper/workshop/acl.sty` and `acl_natbib.bst`. Papers that break the format **can be desk-rejected
before review**, so the format is not a matter of taste and the checker below is the arbiter, not
your reading of the source.

## The venue, in numbers

Multi-LLL 2026 — Workshop on Multi-modality and Multi-lingual Language Learning, in conjunction with
AACL-IJCNLP 2026, Hengqin/Zhuhai, 2026-11-09. Archival: proceedings go to the ACL Anthology.

| | |
|---|---|
| Deadline | **2026-09-15 anywhere-on-earth** — i.e. 2026-09-16 17:30 IST |
| Body limit | **8 pages** — abstract through conclusion |
| Outside the limit | references, appendices, Limitations, Ethical Considerations, Acknowledgments |
| Review | **double-blind**, ≥3 reviewers — build with `\usepackage[review]{acl}` |
| Submission | OpenReview, venue "AACL-IJCNLP 2026 Workshop Multi-LLL" |
| Dual submission | not allowed |

The full *ACL formatting rules are `paper/workshop/aclref/formatting.md` (upstream's own copy of the
guidelines page). When a question is not answered here, grep that file rather than guessing —
it carries every font size, margin and caption rule.

## Build and check

```bash
cd paper/workshop && latexmk -pdf -interaction=nonstopmode main.tex
```

```bash
python3 .claude/skills/acl-paper/scripts/check_acl.py --build
```

Run the checker before every upload and after any preamble or figure change. It verifies the style
files are unmodified, the preamble is legal, the body fits the page budget, the page size is A4, the
abstract is under 200 words, no text runs into the margin, figures are vector with embedded fonts,
and the bibliography carries DOIs. It exits non-zero on a real violation; WARNs are judgement calls.

Its page-budget check needs `\label{end:body}` to stay the last line of `sections/conclusion.tex` —
that label is how the *body* length is measured separately from the unlimited back matter. Do not
remove it.

`pdffonts` (from poppler, `brew install poppler`) is the command the ACL guidelines themselves name
for verifying font embedding. The checker uses it when present and says so when it is not.

## Traps that have already bitten this paper

- **Never add `\bibliographystyle`.** `acl.sty` line 195 already issues
  `\bibliographystyle{acl_natbib}`. A second one is a BibTeX hard error — *"Illegal, another
  \bibstyle command"* — and the build dies with no PDF.
- **Never load `geometry`, `fullpage`, `setspace` or `titlesec`.** `acl.sty` sets A4 with 2.5 cm
  margins and a 0.6 cm gutter; overriding that is a formatting violation and reads as an attempt to
  buy space. The old venue-neutral preamble used `letterpaper` with a 16 cm text block — that is
  gone and must not come back.
- **`main_long.tex` + `sections_long/` are not the submission.** They are the pre-cut long-form draft
  (single-column, 11pt, `plainnat`), kept for the arXiv/archival copy. Only `main.tex` +
  `sections/` go to OpenReview. Do not "fix" `main_long.tex` to ACL style; it is deliberately not.
- **Figure fonts are set in one place: `figures/paperstyle.py`.** Every figure script must open
  with

  ```python
  import paperstyle; paperstyle.assert_serif_available(); paperstyle.apply()
  ```

  and any per-script tuning goes *after* that call. This is what keeps figures out of matplotlib's
  default Type 3 (`pdf.fonttype: 3`) and in the document's Times rather than DejaVu Sans. Type 3 is
  embedded, so it passes the letter of the embedding rule; it fails the spirit and looks wrong next
  to the body text. The `assert_serif_available()` call is not decoration — matplotlib falls back
  silently when a named font is missing, so without it a machine lacking Times ships DejaVu and
  nothing complains. Do not re-add `font.family` or `pdf.fonttype` to an individual script.

## Rules that shape the drafting, not just the build

**Citations.** `acl.sty` redefines `\cite` to `\citep`, so plain `\cite{x}` gives "(Author, Year)".
Use `\citet` for "Author (Year)" as a sentence constituent, `\citep` inside parentheses, `\citealp`
for a bare "Author, Year" already inside brackets, and `\citeposs` for a possessive. Do not use a
full parenthetical citation as the subject of a sentence.

**Limitations is required**, as an unnumbered `\section*{Limitations}` after the conclusion and
before the references. No `\newpage` before it. It must contain no experiments, figures or analysis —
it discusses limitations only. Ethical Considerations follows the same rules and is optional. Both
are outside the page limit, which is why the body budget is measured at `\label{end:body}`.

**The abstract** is capped at 200 words, and when it goes into OpenReview's metadata field it must be
plain Unicode — no LaTeX, no macros. Our abstract uses `\MGSM{}` and `\citep`, so the metadata copy
has to be written out by hand at submission time.

**Captions** go *below* figures and tables, at 10pt, and the caption size must not be overridden.
`sections/appendix.tex` opens its table with `\centering\small`; keep that scoped to the `tabular`,
never let it swallow the `\caption`.

**Non-English text needs a gloss.** Any text in a language other than English must be accompanied by
an English translation, and non-Latin scripts additionally need a Latin transliteration. This paper
quotes model output in Bengali, Telugu, Thai, Japanese, Chinese and Russian — every such example
needs script, transliteration and translation. pdfLaTeX cannot typeset those scripts; either set them
as images, or move to `xelatex`/`lualatex` using `aclref/acl_lualatex.tex` as the model.

**References need DOIs.** "DOIs are mandatory when available"; an ACL Anthology link is an acceptable
substitute. `paper/references.bib` currently has 10 of 16 entries with neither — that is a
camera-ready blocker and worth clearing early. Give full author names, never initials, and never set
surnames in capitals. BibTeX entries must not contain raw Unicode; use the accent commands tabulated
in `aclref/acl_latex.tex`.

**Figures should be vector** (PDF/EPS), legible in grayscale, and must not rely on colour alone to
carry a distinction. Fonts in figures should match the document's.

## What is forbidden outright

Modifying `acl.sty` or `acl_natbib.bst` — the call says so explicitly, and the checker fails on an
md5 mismatch. Also out: shrinking captions or body text, `\vspace` fights to reclaim a line,
non-human-visible text, images or flourishes in the title box, and abbreviating given names to
initials. Papers doing these can be rejected without review. If the paper does not fit, cut prose or
move material to the appendix — the appendix is unlimited.

## Camera-ready, when it comes

Drop `[review]` from `\usepackage{acl}`, which removes the line numbers, the page numbers and the
anonymisation. Fill in the real `\author` block — full given names, affiliation and address on their
own lines, matching the OpenReview record exactly. Add Acknowledgments immediately before the
references. The body limit rises to 9 pages for the final version under the general *ACL rules;
confirm against the workshop's own instructions before using the extra page.
