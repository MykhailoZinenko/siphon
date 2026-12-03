#!/bin/zsh
# Local reading copy. Overleaf compiles template.tex directly with pdfLaTeX and
# biber; Tectonic's bundled biblatex is too old for the installed biber, so the
# preview drops the bibliography only. template.tex itself is not modified.
set -e
cd "$(dirname "$0")"
mkdir -p _build
# biblatex is dropped locally, so its macros must go too: \defbibheading's
# "#1" is legal inside a biblatex definition and illegal once biblatex is gone,
# and the resulting error otherwise masks real ones.
sed -e 's/^\\printbibliography.*$/\\par\\emph{[bibliography omitted in local preview]}/' \
    -e 's/^\\addbibresource.*$//' \
    -e 's/^\\usepackage\[backend=biber.*$//' \
    -e '/^\\defbibheading/,/^}$/d' \
    template.tex > _build/preview.tex
cp -R figures _build/ 2>/dev/null || true
tectonic -X compile _build/preview.tex --outdir _build -Z continue-on-errors \
  2>&1 | grep -vE "Underfull|Overfull|Missing character|could not represent|warning:" | tail -5
echo "pdf: $(pwd)/_build/preview.pdf"
