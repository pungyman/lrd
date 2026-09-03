# Where these files came from, and why they must not be edited

Vendored 2026-09-03 from <https://github.com/acl-org/acl-style-files> at commit
`d5adc823ff0f80f98c80405ca0ab66c68e684409` ("mention template for XeLaTeX in README.md",
2026-06-29). Multi-LLL 2026 requires the official ACL template and its call says authors
**may not modify these style files** — a paper that visibly does can be desk-rejected before
review, so treat `acl.sty` and `acl_natbib.bst` as read-only third-party code.

Checksums of the two files the build actually loads, so drift is detectable:

```
MD5 (acl.sty)         = e2c027f483aa40e577ed34264c8b0655
MD5 (acl_natbib.bst)  = bb9ea745fc0a84096e0948d1c1b99bbe
```

`scripts/check_acl.py` (in the `acl-paper` skill) re-checks these on every run. If it reports a
mismatch, something edited the style file; restore it from upstream rather than keeping the edit.

## What is in here

| File | Role |
|---|---|
| `formatting.md` | The *ACL formatting guidelines, upstream's own copy of the page at <https://acl-org.github.io/ACLPUB/formatting.html>. The authority on page limits, fonts, margins, captions and the Limitations rules. |
| `acl_latex.tex` | Upstream's example paper — it conforms to its own spec, so it doubles as a worked reference for `\citeposs`, author blocks, `\setlength\titlebox`, and appendix handling. Compile it if you want to see what correct output looks like. |
| `acl_lualatex.tex` | The same, for XeLaTeX/LuaLaTeX. Only relevant if we ever need to typeset non-Latin script inline; pdfLaTeX is what our build uses. |
| `custom.bib`, `anthology.bib.txt` | Upstream's example bibliography and a pointer to the full ACL Anthology bib. Our real bibliography is `paper/references.bib`. |
| `upstream_README.md` | Upstream's README, kept for the "may not modify" language. |

The two files the build loads (`acl.sty`, `acl_natbib.bst`) live one level up next to `main.tex`,
because that is where LaTeX looks and it matches how `paper/` already carries `aaai2027.sty`.
