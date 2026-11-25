# When Citation Numbers Change Between Planning and Writing in Retrieval-Augmented Generation

Edit `main.tex`, `handoff-diagrams.tex`, `figures.tex`, and `references.bib`. The main experiment results are in `results-data.tex`. The link-level reanalysis and reranking pilot are in `pilot-results.tex`.

From the project directory, run `python3 paper/generate_paper_results.py` to regenerate the pilot tables from the frozen records in `output/v3-pilots/` and `output/citation-handoff/` at the workspace root. The experiment protocol is in `controlled_eli5/citation_handoff/`.

Run `../build_review_papers.sh` from this directory to rebuild the review set. For Overleaf, upload this directory's contents and select `main.tex`.
