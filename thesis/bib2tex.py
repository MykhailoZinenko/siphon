"""Render references.bib as a plain thebibliography block for the local preview.

Overleaf compiles the real thing with biblatex and biber. Locally biber 2.22
cannot read the installed biblatex, so the preview used to drop the
bibliography entirely - which is how three placeholder entries and eleven
missing ones went unnoticed for weeks. This renders a readable approximation so
the reference list is visible while drafting. It is not the final formatting;
check that on Overleaf.
"""
import re
import sys

FIELD = re.compile(r"(\w+)\s*=\s*[{\"](.*?)[}\"]\s*,?\s*(?=\n\s*\w+\s*=|\n?\s*\}\s*$)", re.S)


def clean(text):
    """Flatten a BibTeX field to something safe in LaTeX text mode.

    Underscores matter: several DOIs contain one, and an unescaped underscore
    in text mode is a hard error rather than a warning.
    """
    text = " ".join(text.split())
    for a, b in (("{", ""), ("}", ""), ("\\&", "&"), ("--", "-")):
        text = text.replace(a, b)
    for ch in ("_", "#", "%", "&"):
        text = text.replace(ch, "\\" + ch)
    text = text.replace("\\\\", "\\")
    return text


def main(path):
    raw = open(path).read()
    out = ["\\begin{thebibliography}{99}"]
    for block in re.findall(r"@\w+\{([^,]+),(.*?)\n\}", raw, re.S):
        key, body = block
        f = {k.lower(): clean(v) for k, v in FIELD.findall(body + "\n}")}
        bits = [f.get("author", ""), f"\\emph{{{f.get('title','')}}}"]
        for name in ("booktitle", "journal", "publisher", "howpublished"):
            if f.get(name):
                bits.append(f[name])
                break
        if f.get("volume"):
            bits.append(f"vol. {f['volume']}")
        if f.get("pages"):
            bits.append(f"pp. {f['pages']}")
        if f.get("year"):
            bits.append(f["year"])
        if f.get("doi"):
            bits.append(f"DOI: {f['doi']}")
        out.append(f"\\bibitem{{{key.strip()}}} " + ", ".join(b for b in bits if b) + ".")
    out.append("\\end{thebibliography}")
    print("\n".join(out))


if __name__ == "__main__":
    main(sys.argv[1])
