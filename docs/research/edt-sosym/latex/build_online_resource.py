#!/usr/bin/env python3
"""
Render docs/research/edt-sosym/SUPPLEMENT.md to a clean, print-ready
Online_Resource_1.pdf via pandoc (MathML) + headless Chromium.
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import tempfile

LATEX_DIR = pathlib.Path(__file__).resolve().parent
EDT_DIR = LATEX_DIR.parent
SUPP_MD = EDT_DIR / "SUPPLEMENT.md"
SUBMISSION_DIR = EDT_DIR / "submission"
OUT_PDF = SUBMISSION_DIR / "Online_Resource_1.pdf"

REPO_BLOB = "https://github.com/onuralpyigit/software-as-a-graph/blob/edt-sosym-submission-v1"

PRINT_CSS = """
@page {
  size: A4 portrait;
  margin: 13mm 11mm 16mm 11mm;
  @bottom-center {
    content: "Online Resource 1  —  Page " counter(page) " of " counter(pages);
    font-family: "Times New Roman", "Liberation Serif", Georgia, serif;
    font-size: 8.5pt;
    color: #444;
  }
}
header#title-block-header {
  display: none;
}
html, body {
  font-family: "Times New Roman", "Liberation Serif", Georgia, serif;
  font-size: 9.5pt;
  line-height: 1.38;
  color: #111;
  background: #fff;
  max-width: none !important;
  width: 100%;
  margin: 0;
  padding: 0;
  hyphens: none;
}
@media print {
  body {
    font-size: 9.5pt;
    max-width: none !important;
    margin: 0;
    padding: 0;
  }
}
h1 {
  font-size: 16pt;
  margin: 0 0 8pt 0;
  padding-bottom: 4pt;
  border-bottom: 1.2pt solid #222;
}
h2 {
  font-size: 12.2pt;
  margin: 14pt 0 5pt 0;
  padding-bottom: 2pt;
  border-bottom: 0.6pt solid #999;
  break-after: avoid;
  page-break-after: avoid;
}
h3 {
  font-size: 10.2pt;
  margin: 10pt 0 4pt 0;
  break-after: avoid;
  page-break-after: avoid;
}
h4 {
  font-size: 9.5pt;
  margin: 8pt 0 3pt 0;
  break-after: avoid;
  page-break-after: avoid;
}
p {
  margin: 4pt 0 5pt 0;
  text-align: left;
}
ul, ol {
  margin: 3pt 0 6pt 0;
  padding-left: 16pt;
}
li {
  margin: 1.5pt 0;
}
a, a:visited {
  color: #0b4ea2;
  text-decoration: none;
  overflow-wrap: break-word;
}
code {
  font-family: "Liberation Mono", "DejaVu Sans Mono", Menlo, monospace;
  font-size: 7.6pt;
  background: #f5f5f5;
  padding: 0.5pt 1.8pt;
  border-radius: 2pt;
  overflow-wrap: break-word;
}
pre {
  font-family: "Liberation Mono", "DejaVu Sans Mono", Menlo, monospace;
  font-size: 7.4pt;
  line-height: 1.3;
  background: #f6f8fa;
  border: 0.5pt solid #d8dee4;
  border-radius: 3pt;
  padding: 6pt 8pt;
  white-space: pre-wrap;
  overflow-wrap: anywhere;
}
pre code {
  background: transparent;
  padding: 0;
  font-size: inherit;
}
hr {
  border: none;
  border-top: 0.6pt solid #ccc;
  margin: 10pt 0;
}
table {
  display: table;
  width: 100%;
  border-collapse: collapse;
  margin: 5pt 0 8pt 0;
  font-size: 7.2pt;
  line-height: 1.24;
  table-layout: auto;
  overflow: visible !important;
}
tbody {
  margin-top: 0;
  border-top: none;
  border-bottom: none;
}
colgroup, col {
  width: auto !important;
}
thead {
  display: table-header-group;
}
tr {
  break-inside: avoid;
  page-break-inside: avoid;
}
th, td {
  border-top: 0.4pt solid #ccc;
  border-bottom: 0.4pt solid #ccc;
  padding: 2.2pt 3pt;
  text-align: left;
  vertical-align: top;
  overflow-wrap: break-word;
  word-break: normal;
}
thead th {
  border-top: 1pt solid #222;
  border-bottom: 0.8pt solid #222;
  background: #f3f5f8;
  font-weight: bold;
}
tbody tr:last-child td {
  border-bottom: 1pt solid #222;
}
table code {
  font-size: 6.8pt;
  padding: 0.2pt 1.2pt;
}
math {
  font-size: 9pt;
}
table math {
  font-size: 7.1pt;
}
"""


def rewrite_relative_links(md_text: str) -> str:
    """Convert repo-relative markdown links into absolute GitHub release links."""
    def _repl(m: re.Match[str]) -> str:
        label, target = m.group(1), m.group(2)
        if target.startswith(("http://", "https://", "mailto:", "#")):
            return m.group(0)
        resolved = (EDT_DIR / target).resolve()
        repo_root = EDT_DIR.parents[2].resolve()
        try:
            rel = resolved.relative_to(repo_root).as_posix()
        except ValueError:
            return m.group(0)
        return f"[{label}]({REPO_BLOB}/{rel})"

    return re.sub(r"\[([^\]]+)\]\(([^)]+)\)", _repl, md_text)


def polish_html(html: str) -> str:
    """Remove Pandoc's rigid colgroups and allow clean line-breaks at underscores/slashes in inline code."""
    # Remove <colgroup>...</colgroup> so browser auto-sizes table columns cleanly
    html = re.sub(r"<colgroup>.*?</colgroup>", "", html, flags=re.S)
    # Remove Pandoc's default inline table/scroll styles if any
    html = re.sub(r'\s+style="width:\d+%;"', "", html)

    # Insert <wbr> after underscores/slashes and every 8 chars in long hex digests (e.g. SHA-256)
    # inside inline <code> tags (outside <pre>) so wide hashes never force Chromium to shrink the page.
    def _wrap_inline_code(m: re.Match[str]) -> str:
        body = re.sub(r"([_/])", r"\1<wbr>", m.group(1))
        body = re.sub(
            r"(?<![0-9a-fA-F])([0-9a-fA-F]{32,64})(?![0-9a-fA-F])",
            lambda hm: "<wbr>".join(
                hm.group(1)[j : j + 8] for j in range(0, len(hm.group(1)), 8)
            ),
            body,
        )
        return f"<code>{body}</code>"

    parts = re.split(r"(<pre\b[^>]*>.*?</pre>)", html, flags=re.S)
    for i in range(0, len(parts), 2):
        parts[i] = re.sub(r"<code>(.*?)</code>", _wrap_inline_code, parts[i], flags=re.S)
    return "".join(parts)


def main() -> None:
    SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)
    md_text = rewrite_relative_links(SUPP_MD.read_text(encoding="utf-8"))

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = pathlib.Path(tmp)
        md_file = tmp_dir / "supplement.md"
        header_file = tmp_dir / "header.html"
        html_file = tmp_dir / "supplement.html"

        md_file.write_text(md_text, encoding="utf-8")
        header_file.write_text(f"<style>\n{PRINT_CSS}\n</style>\n", encoding="utf-8")

        subprocess.run(
            [
                "pandoc",
                str(md_file),
                "-f",
                "markdown+tex_math_dollars+pipe_tables+strikeout+lists_without_preceding_blankline",
                "-t",
                "html5",
                "--standalone",
                "--mathml",
                "--metadata",
                "title=Online Resource 1 — Independence-Aware Fidelity Assessment of Digital Twin Prototypes",
                "-H",
                str(header_file),
                "-o",
                str(html_file),
            ],
            check=True,
        )

        html_file.write_text(polish_html(html_file.read_text(encoding="utf-8")), encoding="utf-8")

        subprocess.run(
            [
                "google-chrome",
                "--headless=new",
                "--disable-gpu",
                "--no-sandbox",
                "--no-pdf-header-footer",
                f"--print-to-pdf={OUT_PDF}",
                html_file.as_uri(),
            ],
            check=True,
        )

    print(f"Built {OUT_PDF} ({OUT_PDF.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
