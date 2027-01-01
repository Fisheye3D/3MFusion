"""Put the guide into README.md: everything between "## The complete guide" and "## For developers" is made from docs/guide.html.

make_readme.py GUIDE.html README.md"""
import re, sys
from html import unescape
from pathlib import Path


def text(s):
    s = re.sub(r"</?b>", "**", s)
    s = re.sub(r'<a href="([^"]+)">(.*?)</a>', r"[\2](\1)", s)
    assert not re.search(r"<[a-z/]", s), s
    return unescape(s).replace("<", "&lt;").strip()


def items(s):
    return [text(x) for x in re.findall(r"<li>(.*?)</li>", s, re.S)]


def image(name, width, alt):
    return '<img src="docs/guide/%s.png" width="%d" alt="%s">' % (name, width, unescape(re.sub("<[^>]+>", "", alt)).replace('"', "&quot;"))


def block(s):
    """One HTML block of the guide as Markdown."""
    m = re.match(r"<h2>(.*)</h2>", s)
    if m:
        return ["### " + text(m[1])]
    m = re.match(r"<h3>(.*)</h3>", s)
    if m:
        return ["#### " + text(m[1])]
    m = re.match(r"<p>(.*)</p>$", s, re.S)
    if m:
        return [text(m[1])]
    m = re.match(r'<div class="tip">(.*)</div>$', s, re.S)
    if m:
        return ["> **Tip:** " + text(m[1])]
    m = re.match(r'<ol start="(\d+)">', s)
    if m:
        return ["\n".join("%d. %s" % (k, x) for k, x in enumerate(items(s), int(m[1])))]
    if s.startswith("<ul>"):
        return ["\n".join("- " + x for x in items(s))]
    m = re.match(r'<div class="panel[^"]*"><img src="guide/([\w-]+)\.png">', s)
    if m:
        return [image(m[1], 320, "The numbered controls explained below"), "\n".join("%d. %s" % (k, x) for k, x in enumerate(items(s), 1))]
    m = re.match(r'<figure><img src="guide/([\w-]+)\.png"[^>]*>(?:<figcaption>(.*)</figcaption>)?</figure>', s, re.S)
    if m:
        return [image(m[1], 760, m[2] or "")] + (["*%s*" % text(m[2])] if m[2] else [])
    if s.startswith("<table"):
        rows = [[text(c).replace("|", "\\|") for c in re.findall(r"<t[hd]>(.*?)</t[hd]>", r, re.S)] for r in re.findall(r"<tr>(.*?)</tr>", s, re.S)]
        return ["\n".join("| " + " | ".join(r) + " |" for r in [rows[0], ["---"] * len(rows[0])] + rows[1:])]
    if s.startswith('<div class="page">'):
        return []
    raise SystemExit("unknown block: " + s[:120])


def main():
    page, readme = Path(sys.argv[1]).read_text("utf-8"), Path(sys.argv[2])
    chapters = re.findall(r"<section>(.*?)</section>", page, re.S)
    out, titles = [], []
    for c in chapters:
        for s in re.findall(r"<(?:h2|h3|p|ol|ul|table|figure|div)\b.*?(?=\n<|\n*$)", c, re.S):
            b = block(s.strip())
            if b and b[0].startswith("### "):
                titles.append(b[0][4:])
            out += b
    toc = "\n".join("- [%s](#%s)" % (t, re.sub(r"[^\w -]", "", t.lower()).replace(" ", "-")) for t in titles)
    old = readme.read_text("utf-8")
    a, z = old.index("- [1. "), old.index("## For developers")
    readme.write_text(old[:a] + toc + "\n\n" + "\n\n".join(out) + "\n\n" + old[z:], "utf-8", newline="\n")
    print("chapters", len(titles))


main()
