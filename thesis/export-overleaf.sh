#!/bin/zsh
# Build a zip for Overleaf: New Project -> Upload Project -> pick this file.
cd "$(dirname "$0")"
OUT=thesis-overleaf.zip
rm -f "$OUT"
zip -r "$OUT" template.tex references.bib assignment.pdf figures -x '*.DS_Store' >/dev/null
echo "wrote $(pwd)/$OUT"
unzip -l "$OUT" | tail -n +4 | head -20
