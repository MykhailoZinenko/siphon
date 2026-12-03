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

    URLs are held back and re-emitted inside \\url{}, which xurl can break
    across lines; escaping their underscores would corrupt them, and leaving
    them bare overflows a two-column line by more than a centimetre.
    """
    text = " ".join(text.split())
    held = []

    def hold(match):
        held.append(match.group(1) if match.lastindex else match.group(0))
        return f"\0URL{len(held) - 1}\0"

    text = re.sub(r"\\url\{([^{}]*)\}", hold, text)
    text = re.sub(r"https?://\S+?(?=[,\s]|$)", hold, text)
    for _ in range(3):
        text = re.sub(r"\\(emph|textit|textbf|texttt|mkbibquote)\{([^{}]*)\}",
                      r"\2", text)
    for a, b in (("{", ""), ("}", ""), ("\\&", "&"), ("--", "-")):
        text = text.replace(a, b)
    for ch in ("_", "#", "%", "&"):
        text = text.replace(ch, "\\" + ch)
    text = text.replace("\\\\", "\\")
    for i, url in enumerate(held):
        text = text.replace(f"\0URL{i}\0", "\\url{" + url.replace(" ", "") + "}")
    return text


def main(path, keyword=None):
    """`keyword` mirrors biblatex's keyword= filter, so the preview's two
    reference lists hold what Overleaf will put in them."""
    raw = open(path).read()
    out = ["\\begin{thebibliography}{99}"]
    for block in re.findall(r"@\w+\{([^,]+),(.*?)\n\}", raw, re.S):
        key, body = block
        f = {k.lower(): clean(v) for k, v in FIELD.findall(body + "\n}")}
        if keyword and keyword not in [w.strip() for w in f.get("keywords", "").split(",")]:
            continue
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
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
