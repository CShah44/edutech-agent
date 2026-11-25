# Multi-Agent and Single-Pass Generation for Simplified Explanations on ELI5

This folder contains the editable V2 manuscript. Edit the paper in main.tex,
the vector illustrations in workflow.tex and figures.tex, and the citations
in references.bib.

For Overleaf, upload this folder as a project and set main.tex as the main
file. A local TeX Live installation can compile it with these commands.

    pdflatex -halt-on-error main.tex
    bibtex main
    pdflatex -halt-on-error main.tex
    pdflatex -halt-on-error main.tex

The archived reference metrics, length summaries, matched judge observations,
and human rating audit were used to generate results-data.tex. Within the
education project, paper/archive/generate_v2_results.py regenerates those values
from the experiment archives.
The frozen values in this bundle make the PDF build independent of the
experiment environment.
