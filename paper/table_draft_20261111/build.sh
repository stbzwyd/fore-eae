#!/usr/bin/env bash
set -eu
paper_dir="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
export XDG_CACHE_HOME="$paper_dir/tools/cache"
cd "$paper_dir"
if [ -x "$paper_dir/tools/tectonic" ]; then
    exec "$paper_dir/tools/tectonic" --keep-logs main.tex
elif command -v tectonic >/dev/null 2>&1; then
    exec tectonic --keep-logs main.tex
elif command -v pdflatex >/dev/null 2>&1; then
    pdflatex -halt-on-error -interaction=nonstopmode main.tex
    exec pdflatex -halt-on-error -interaction=nonstopmode main.tex
else
    echo 'No local LaTeX compiler. Upload main.tex and table_*.tex to Overleaf, or install Tectonic/TeX Live.' >&2
    exit 1
fi
