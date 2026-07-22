# AAAI-27 paper

This directory is a self-contained, anonymous AAAI-27 LaTeX project. The
conference files `aaai2027.sty`, `aaai2027.bst`, and
`ReproducibilityChecklist.tex` are vendored unmodified from the official
AAAI-27 author kit.

## Build locally

```sh
make pdf
make checklist
```

## Upload to Overleaf

```sh
make overleaf-zip
```

Upload `overleaf-aaai27.zip` as a new Overleaf project and select `main.tex` as
the main document if Overleaf does not detect it automatically. The archive
contains no paths outside this directory and excludes generated PDFs and LaTeX
auxiliary files.

`abstract_short.tex` is the short abstract for the OpenReview form; it is not
included by `main.tex`. Keep the `submission` option in `main.tex` and do not
add author-identifying links or acknowledgements during double-blind review.
