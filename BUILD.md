# Anonymous manuscript

The main file is coverage.tex. Use a current TeX Live installation with pdfLaTeX and BibTeX. Run these commands in the extracted folder.

```sh
pdflatex coverage.tex
bibtex coverage
pdflatex coverage.tex
pdflatex coverage.tex
```

A prebuilt coverage.bbl is supplied for convenience. Keep the figures in figs. The ICML style files come from https://media.icml.cc/Conferences/ICML2027/styles/icml2027.zip . The separate experimental supplement contains the code and all input tables used to generate the figures.
