LATEXMK ?= latexmk
ZIP ?= overleaf-aaai27.zip

.PHONY: all pdf checklist clean overleaf-zip

all: pdf

pdf: main.pdf

main.pdf: main.tex abstract.tex macros.tex references.bib aaai2027.sty aaai2027.bst sections/*.tex
	$(LATEXMK) -pdf -interaction=nonstopmode -halt-on-error main.tex

checklist: ReproducibilityChecklist.pdf

ReproducibilityChecklist.pdf: ReproducibilityChecklist.tex aaai2027.sty
	$(LATEXMK) -pdf -interaction=nonstopmode -halt-on-error ReproducibilityChecklist.tex

overleaf-zip:
	rm -f "$(ZIP)"
	zip -r "$(ZIP)" \
		main.tex abstract.tex abstract_short.tex macros.tex references.bib \
		aaai2027.sty aaai2027.bst ReproducibilityChecklist.tex \
		Makefile README.md sections figures \
		-x "*/.DS_Store" "*.aux" "*.bbl" "*.blg" "*.fdb_latexmk" \
		   "*.fls" "*.log" "*.out" "*.pdf" "*.synctex.gz" "$(ZIP)"

clean:
	$(LATEXMK) -C main.tex
	$(LATEXMK) -C ReproducibilityChecklist.tex
	rm -f "$(ZIP)"
