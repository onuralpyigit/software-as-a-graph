.PHONY: all flat submission clean

all: manuscript.pdf

manuscript.pdf: manuscript.tex refs.bib $(wildcard sections/*.tex)
	pdflatex -interaction=nonstopmode manuscript.tex
	bibtex manuscript
	pdflatex -interaction=nonstopmode manuscript.tex
	pdflatex -interaction=nonstopmode manuscript.tex
	pdflatex -interaction=nonstopmode manuscript.tex

cover_letter.pdf: cover_letter.tex
	pdflatex -interaction=nonstopmode cover_letter.tex
	pdflatex -interaction=nonstopmode cover_letter.tex

flat: manuscript.pdf
	python3 -c "import re, pathlib; src = pathlib.Path('manuscript.tex').read_text(encoding='utf-8'); out = re.sub(r'\\\\input\{([^}]+\.tex)\}', lambda m: pathlib.Path(m.group(1)).read_text(encoding='utf-8'), src); pathlib.Path('manuscript_flat.tex').write_text(out, encoding='utf-8')"

submission: manuscript.pdf cover_letter.pdf flat
	mkdir -p ../submission
	cp manuscript.pdf ../submission/manuscript.pdf
	cp cover_letter.pdf ../submission/cover_letter.pdf
	python3 build_online_resource.py
	rm -f ../submission/manuscript_source.zip
	zip -q -r ../submission/manuscript_source.zip \
		manuscript.tex manuscript_flat.tex sections/ refs.bib manuscript.bbl Makefile
	@echo "Submission bundle ready in docs/research/edt-sosym/submission/"

clean:
	rm -f *.aux *.bbl *.blg *.log *.out *.toc *.spl *.fls *.fdb_latexmk sections/*.aux manuscript.pdf cover_letter.pdf manuscript_flat.tex
