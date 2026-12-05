#!/usr/bin/env python3
"""Convert the Markdown docs in this folder to styled HTML pages in ./Html/.

Usage:  python3 BuildHtml.py [--open]
Needs the 'markdown' package:  pip install --user markdown

Math: write LaTeX as $inline$ or $$display$$ in the .md files. It is rendered with KaTeX
(bundled in ./Katex, copied to ./Html/Katex, so the pages work offline).
"""
import re
import sys
import html
import shutil
import pathlib
import webbrowser

try:
    import markdown
except ImportError:
    sys.exit("Missing dependency. Install it with:  pip install --user markdown")

DOCS_DIR = pathlib.Path(__file__).resolve().parent
OUT_DIR = DOCS_DIR / "Html"
PAGE_ORDER = ["Index", "Physics", "Discretisation", "Numerics", "Validation", "CodeMap", "Exercises"]

CSS = """
:root { --bg:#ffffff; --fg:#1f2328; --muted:#59636e; --border:#d1d9e0; --code:#f6f8fa; --link:#0969da; --nav:#f6f8fa; }
@media (prefers-color-scheme: dark) {
  :root { --bg:#0d1117; --fg:#e6edf3; --muted:#9198a1; --border:#30363d; --code:#161b22; --link:#4493f8; --nav:#161b22; }
}
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--fg);
       font:16px/1.6 -apple-system,"Segoe UI",Helvetica,Arial,sans-serif; }
nav { position:sticky; top:0; background:var(--nav); border-bottom:1px solid var(--border);
      padding:.6rem 1rem; display:flex; flex-wrap:wrap; gap:1rem; z-index:10; }
nav a { color:var(--muted); text-decoration:none; font-weight:500; }
nav a:hover, nav a.current { color:var(--link); }
main { max-width:60rem; margin:0 auto; padding:1.5rem 1.25rem 4rem; }
h1,h2,h3,h4 { line-height:1.25; margin-top:2rem; }
h1,h2 { border-bottom:1px solid var(--border); padding-bottom:.3rem; }
a { color:var(--link); }
code { background:var(--code); padding:.15em .35em; border-radius:4px;
       font:0.88em ui-monospace,SFMono-Regular,Menlo,Consolas,monospace; }
pre { background:var(--code); border:1px solid var(--border); border-radius:6px;
      padding:.9rem 1rem; overflow-x:auto; line-height:1.45; }
pre code { background:none; padding:0; font-size:.85em; }
table { border-collapse:collapse; display:block; overflow-x:auto; margin:1rem 0; }
th,td { border:1px solid var(--border); padding:.4rem .75rem; text-align:left; vertical-align:top; }
th { background:var(--code); }
blockquote { margin:1rem 0; padding:0 1rem; color:var(--muted); border-left:4px solid var(--border); }
hr { border:0; border-top:1px solid var(--border); }
img { max-width:100%; height:auto; display:block; margin:1rem auto; background:#ffffff; border-radius:6px; }
"""

TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title} - EMSolver docs</title>
<link rel="stylesheet" href="Katex/katex.min.css"><style>{css}</style></head>
<body><nav>{nav}</nav><main>
{body}
</main>
<script src="Katex/katex.min.js"></script><script src="Katex/auto-render.min.js"></script>
<script>renderMathInElement(document.body, {{delimiters: [
  {{left: "$$", right: "$$", display: true}}, {{left: "$", right: "$", display: false}}],
  ignoredTags: ["script", "style", "textarea", "pre", "code"]}});</script>
</body></html>
"""


def pageTitle(markdownText, fallback):
    match = re.search(r"^#\s+(.+)$", markdownText, re.MULTILINE)
    return match.group(1).strip() if match else fallback


def buildNav(currentName):
    links = []
    for name in PAGE_ORDER:
        cls = ' class="current"' if name == currentName else ""
        links.append(f'<a href="{name}.html"{cls}>{html.escape(name)}</a>')
    return "".join(links)


# Fenced code, inline code, $$display$$ and $inline$ math, matched in one pass so that `$` inside code is left alone.
MATH_OR_CODE = re.compile(r"(```.*?```|`[^`\n]*`)|\$\$(.+?)\$\$|\$([^\n$]+?)\$", re.DOTALL)


def protectMath(source):
    """Replace math by placeholders so that python-markdown cannot mangle _, *, \\ inside it."""
    stored = []

    def stash(match):
        if match.group(1) is not None:
            return match.group(1)
        stored.append(match.group(0))
        return f"MATHPLACEHOLDER{len(stored) - 1}END"

    return MATH_OR_CODE.sub(stash, source), stored


def restoreMath(body, stored):
    return re.sub(r"MATHPLACEHOLDER(\d+)END", lambda m: html.escape(stored[int(m.group(1))], quote=False), body)


def convertPage(name):
    source = (DOCS_DIR / f"{name}.md").read_text(encoding="utf-8")
    protectedSource, stored = protectMath(source)
    body = markdown.markdown(protectedSource, extensions=["tables", "fenced_code", "toc", "sane_lists"])
    body = restoreMath(body, stored)
    body = body.replace("\\|", "|")  # table cells need escaped pipes in the source; python-markdown keeps the backslash in code
    body = re.sub(r'href="([A-Za-z0-9_]+)\.md(#[^"]*)?"', r'href="\1.html\2"', body)  # .md links -> .html
    page = TEMPLATE.format(title=html.escape(pageTitle(source, name)), css=CSS, nav=buildNav(name), body=body)
    (OUT_DIR / f"{name}.html").write_text(page, encoding="utf-8")


def main():
    OUT_DIR.mkdir(exist_ok=True)
    shutil.copytree(DOCS_DIR / "Katex", OUT_DIR / "Katex", dirs_exist_ok=True)
    shutil.copytree(DOCS_DIR / "Images", OUT_DIR / "Images", dirs_exist_ok=True)  # figures referenced as Images/*.svg
    missing = [n for n in PAGE_ORDER if not (DOCS_DIR / f"{n}.md").exists()]
    if missing:
        sys.exit(f"Missing Markdown files: {', '.join(missing)}")
    for name in PAGE_ORDER:
        convertPage(name)
    indexPath = OUT_DIR / "Index.html"
    print(f"Wrote {len(PAGE_ORDER)} pages to {OUT_DIR}\nOpen: {indexPath}")
    if "--open" in sys.argv:
        webbrowser.open(indexPath.as_uri())


if __name__ == "__main__":
    main()
