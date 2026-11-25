# Offline Science Explanations on Android

Edit `main.tex` and `references.bib`. The generated `results-data.tex` is derived from the completed run in `output/offline-android/benchmark/` at the workspace root. The exploratory source-selection comparison uses the completed records in `output/offline-android/validation/`. The recorded APKs identify the exact implementations tested. The current Android source is in `offline_android/` in the project directory.

From the project directory, run `python3 paper/offline_inference/generate_results.py` to regenerate tables from the archived question-level logs, grades, and runtime environment.

Run `../build_review_papers.sh` from this directory to rebuild the review set. For Overleaf, upload this directory's contents and select `main.tex`.
