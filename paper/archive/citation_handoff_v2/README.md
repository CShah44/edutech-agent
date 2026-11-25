# When Citation Numbers Change Between Planning and Writing

This folder contains the editable V2 manuscript. Edit the paper in main.tex,
the vector illustrations in handoff-diagrams.tex and figures.tex, and the
citations in references.bib.

For Overleaf, upload this folder as a project and set main.tex as the main
file. A local TeX Live installation can compile it with these commands.

    pdflatex -halt-on-error main.tex
    bibtex main
    pdflatex -halt-on-error main.tex
    pdflatex -halt-on-error main.tex

The numerical tables and figures use frozen results from the citation handoff
experiment. The generation manifests, frozen inputs, scoring outputs, and
reproduction scripts remain in the education project. The script
paper/archive/generate_v2_results.py regenerates the numerical tables and chart
coordinates from these archives. Compiling the paper requires the files
in this bundle and a standard LaTeX installation.
