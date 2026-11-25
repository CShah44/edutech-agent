# Multi-Agent Orchestration for Simplified Explanations: A Comparative Study of Architectures

Edit `main.tex`, `workflow.tex`, `figures.tex`, and `references.bib`. Archived evaluation results are in `results-data.tex`. The fixed-evidence pilot and archive length-adherence check are in `pilot-results.tex`.

From the project directory, run `python3 paper/generate_paper_results.py` to regenerate the pilot tables from the frozen records in `output/v3-pilots/` at the workspace root and the archived judge scores. The underlying review collector is kept in `paper/archive/architecture_review/`.

Run `../build_review_papers.sh` from this directory to rebuild the review set. For Overleaf, upload this directory's contents and select `main.tex`.
