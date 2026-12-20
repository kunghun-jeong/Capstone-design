# Final technical report (SWE3028, Team 6)

IEEE conference format (two-column). Sources: `main.tex`, `refs.bib`, `figures/`.

Build (pdfLaTeX + BibTeX), either on Overleaf (upload these files) or locally:

```bash
docker run --rm -v "$PWD":/work -w /work texlive/texlive:latest latexmk -pdf main.tex
```

Every number comes from `reports/*.md`; if a result changes, update the report and its source report together.
Raw news/Reddit text is not part of this repository.
