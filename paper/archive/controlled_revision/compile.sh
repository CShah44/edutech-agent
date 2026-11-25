#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -ne 1 ]; then
  printf 'Usage: %s OUTPUT_PDF\n' "$0" >&2
  exit 2
fi
case "$1" in
  /*) output=$1 ;;
  *) output="$PWD/$1" ;;
esac

paper_dir=$(cd "$(dirname "$0")" && pwd)
build_dir=$(mktemp -d)
trap 'rm -rf "$build_dir"' EXIT
cd "$paper_dir"

compile() {
  pdflatex -interaction=nonstopmode -halt-on-error -output-directory="$build_dir" main.tex > "$build_dir/pdflatex.out" ||
    { cat "$build_dir/pdflatex.out" >&2; return 1; }
}

compile
(
  cd "$build_dir"
  BIBINPUTS="$paper_dir:" BSTINPUTS="$paper_dir:" bibtex main
)
compile
compile
if grep -E 'Undefined control sequence|There were undefined references|Citation .* undefined|Overfull \\[hv]box' "$build_dir/main.log"; then
  exit 1
fi
cp "$build_dir/main.pdf" "$output"
