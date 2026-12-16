.PHONY: pdf clean arxiv-tar overleaf-zip

pdf:
	pdflatex -interaction=nonstopmode -halt-on-error main.tex
	bibtex main
	pdflatex -interaction=nonstopmode -halt-on-error main.tex
	pdflatex -interaction=nonstopmode -halt-on-error main.tex

arxiv-tar: pdf
	COPYFILE_DISABLE=1 tar -czf paper0_unified_mathematics_arxiv.tar.gz main.tex main.bbl references.bib figures/*.pdf

overleaf-zip:
	rm -f paper0_unified_mathematics_overleaf.zip
	zip -X -r paper0_unified_mathematics_overleaf.zip main.tex references.bib figures/*.pdf

clean:
	rm -f main.aux main.bbl main.blg main.log main.out main.pdf main.fdb_latexmk main.fls main.synctex.gz paper0_unified_mathematics_arxiv.tar.gz paper0_unified_mathematics_overleaf.zip
