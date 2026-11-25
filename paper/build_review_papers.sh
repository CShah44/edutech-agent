#!/usr/bin/env bash
set -euo pipefail

paper_dir=$(cd "$(dirname "$0")" && pwd)
output_dir="$paper_dir/../../../output/pdf"
if [ "$#" -gt 0 ]; then
  output_dir=$1
fi
mkdir -p "$output_dir"
output_dir=$(cd "$output_dir" && pwd)
build_dir=$(mktemp -d)
trap 'rm -rf "$build_dir"' EXIT

build() (
  cd "$paper_dir/$1"
  local_output="$build_dir/$1"
  mkdir "$local_output"
  for pass in 1 2 3; do
    if ! pdflatex -interaction=nonstopmode -halt-on-error -output-directory="$local_output" main.tex > "$local_output/pdflatex.out"; then
      cat "$local_output/pdflatex.out" >&2
      exit 1
    fi
    if [ "$pass" -eq 1 ]; then
      (cd "$local_output" && BIBINPUTS="$paper_dir/$1:" BSTINPUTS="$paper_dir/$1:" bibtex main)
    fi
  done
  if grep -E 'There were undefined references|Citation .* undefined|Label\(s\) may have changed|Overfull \\[hv]box' "$local_output/main.log"; then
    exit 1
  fi
  cp "$local_output/main.pdf" "$build_dir/$2"
)

build architecture multi-agent-vs-single-pass.pdf
build citation_handoff citation-handoff.pdf
build offline_inference android-local-inference.pdf

for pdf in "$build_dir"/*.pdf; do
  cp "$pdf" "$output_dir/"
done
