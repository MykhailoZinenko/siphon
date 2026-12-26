#!/bin/zsh
# Local reading copy. Overleaf compiles template.tex directly with pdfLaTeX and
# biber; Tectonic's bundled biblatex is too old for the installed biber, so the
# preview drops the bibliography only. template.tex itself is not modified.
set -e
cd "$(dirname "$0")"
mkdir -p _build
# biblatex is dropped locally (biber 2.22 cannot read the installed biblatex),
# so the bibliography is rendered from references.bib into a plain
# thebibliography instead of being thrown away. Dropping it is how three
# placeholder entries and eleven missing ones went unnoticed: a reference list
# nobody ever renders is a reference list nobody ever checks.
python3 - <<'PYEOF'
from pathlib import Path
import re, subprocess, sys
src = Path("template.tex").read_text()
src = re.sub(r"^\\usepackage\[backend=biber.*$", "", src, flags=re.M)
src = re.sub(r"^\\addbibresource.*$", "", src, flags=re.M)
src = re.sub(r"^\\defbibheading.*?^\}$", "", src, flags=re.M | re.S)
# both \printbibliography calls print every entry on Overleaf, so both get the
# full list here too
def render(m):
    found = re.search(r"keyword=(\w+)", m.group(0))
    out = subprocess.run([sys.executable, "bib2tex.py", "references.bib",
                          found.group(1) if found else ""],
                         capture_output=True, text=True, check=True)
    return out.stdout
src = re.sub(r"\\printbibliography\[[^\]]*\]", render, src)
# Tectonic is XeTeX, whose bundle has T1 Latin Modern as bitmap-style TFMs with no
# caron glyphs, so every Slovak s, z, c, t, l, d, n with a caron vanished from the
# local PDF while Overleaf (pdfLaTeX, T1 + lmodern) rendered them. Locally the same
# face is loaded as OpenType instead; template.tex is not modified.
src = src.replace(r"\usepackage[utf8]{inputenc}", "")
src = src.replace(r"\usepackage{lmodern}   % must precede fontenc so T1 Slovak glyphs resolve", "")
src = src.replace(r"\usepackage{lmodern} % More modern font than Computer Modern", "")
src = src.replace(r"\usepackage[T1]{fontenc}",
    r"\usepackage{fontspec}\setmainfont{lmroman10-regular.otf}"
    r"[BoldFont=lmroman10-bold.otf,ItalicFont=lmroman10-italic.otf,BoldItalicFont=lmroman10-bolditalic.otf]"
    r"\setsansfont{lmsans10-regular.otf}[BoldFont=lmsans10-bold.otf,ItalicFont=lmsans10-oblique.otf]"
    r"\setmonofont{lmmono10-regular.otf}")
Path("_build/preview.tex").write_text(src)
PYEOF

cp -R figures _build/ 2>/dev/null || true
cp assignment.pdf _build/
tectonic -X compile _build/preview.tex --outdir _build -Z continue-on-errors \
  > _build/tectonic.log 2>&1 || true
grep -vE "Underfull|Overfull|Missing character|could not represent|warning:" _build/tectonic.log | tail -5
# glyph loss is the one warning that must never be filtered out unseen
echo "missing glyphs: $(grep -c 'Missing character' _build/tectonic.log)"
echo "pdf: $(pwd)/_build/preview.pdf"
