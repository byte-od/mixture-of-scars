.PHONY: pdf clean arxiv-tar

pdf:
	pdflatex -interaction=nonstopmode -halt-on-error main.tex
	bibtex main
	pdflatex -interaction=nonstopmode -halt-on-error main.tex
	pdflatex -interaction=nonstopmode -halt-on-error main.tex

arxiv-tar: pdf
	tar -czf paper0_1_o1_streaming_engine_arxiv.tar.gz main.tex main.bbl references.bib figures/*.pdf

clean:
	rm -f main.aux main.bbl main.blg main.log main.out main.pdf paper0_1_o1_streaming_engine_arxiv.tar.gz
