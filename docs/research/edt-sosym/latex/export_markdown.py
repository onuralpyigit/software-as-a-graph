#!/usr/bin/env python3
"""
Clean LaTeX -> GitHub-Flavored Markdown (KaTeX-safe) exporter for the SoSyM manuscript.

Reads:
  - docs/research/edt-sosym/latex/manuscript.aux  (exact label -> number map)
  - docs/research/edt-sosym/latex/manuscript.bbl  (exact citation key -> number & author)
  - docs/research/edt-sosym/latex/sections/*.tex

Writes:
  - docs/research/edt-sosym/draft/sections/*.md   (clean per-section GFM + KaTeX)
  - docs/research/edt-sosym/draft/references.md   (clean UTF-8 numbered references)
  - docs/research/edt-sosym/draft.md              (complete single-file GFM + KaTeX mirror)
"""

from __future__ import annotations

import pathlib
import re
import subprocess
from typing import Dict, List, Tuple

LATEX_DIR = pathlib.Path(__file__).resolve().parent
ROOT_DIR = LATEX_DIR.parent
SECTIONS_TEX = LATEX_DIR / "sections"
DRAFT_DIR = ROOT_DIR / "draft"
DRAFT_SECTIONS = DRAFT_DIR / "sections"

FIG_FILES = {
    "fig:architecture": ("fig1_architecture.png", "Figure 1"),
    "fig:metamodel": ("fig2_metamodel.png", "Figure 2"),
    "fig:decision": ("fig3_decision.png", "Figure 3"),
    "fig:ch1": ("fig4_ch1_cpu.png", "Figure 4"),
    "fig:infra": ("fig5_infra.png", "Figure 5"),
}

SECTION_ORDER = [
    ("abstract", "Abstract"),
    ("sec1_introduction", "1. Introduction"),
    ("sec2_background", "2. Background and Related Work"),
    ("sec3_architecture", "3. Metamodel and Twin Architecture"),
    ("sec4_transformations", "4. Model-to-System Generation and System-to-Model Calibration"),
    ("sec5_method", "5. Independence-Aware Fidelity Assessment"),
    ("sec6_design", "6. Study Design"),
    ("sec7_evaluation", "7. Evaluation"),
    ("sec8_discussion", "8. Discussion and Threats to Validity"),
    ("sec9_conclusion", "9. Conclusion"),
    ("declarations", "Statements and Declarations"),
]

# Short author citations for \citet{key}
CITE_AUTHORS: Dict[str, str] = {
    "grieves2017digital": "Grieves & Vickers",
    "kritzinger2018digital": "Kritzinger et al.",
    "wright2020tell": "Wright & Davidson",
    "jones2020characterising": "Jones et al.",
    "feng2021dte": "Feng et al.",
    "kirchhof2020model": "Kirchhof et al.",
    "rathfelder2014event": "Rathfelder et al.",
    "walter2017expandable": "Walter et al.",
    "yigit2025graph": "Yigit & Buzluca",
    "yigit2026learning": "Yigit & Buzluca",
    "eramo2022conceptualizing": "Eramo et al.",
    "lehner2022platforms": "Lehner et al.",
    "lehner2025mde": "Lehner et al.",
    "bordeleau2020towards": "Bordeleau et al.",
    "dalibor2022cross": "Dalibor et al.",
    "michael2025mde": "Michael et al.",
    "becker2009palladio": "Becker et al.",
    "mazkatli2025cipm": "Mazkatli et al.",
    "delange2014aadl": "Delange & Feiler",
    "timperley2022rosdiscover": "Timperley et al.",
    "santos2021haros": "Santos et al.",
    "peuster2016medicine": "Peuster et al.",
    "meiklejohn2021filibuster": "Meiklejohn et al.",
    "sargent2013verification": "Sargent",
    "kennedy2001bayesian": "Kennedy & O'Hagan",
    "munoz2024fidelity": "Muñoz et al.",
    "zhang2025aas": "Zhang et al.",
    "deantoni2025uncertainty": "Deantoni et al.",
}


def load_aux_labels(aux_path: pathlib.Path) -> Dict[str, str]:
    labels: Dict[str, str] = {}
    txt = aux_path.read_text(encoding="utf-8", errors="replace")
    for m in re.finditer(r"\\newlabel\{([^}]+)\}\{\{([^}]*)\}", txt):
        labels[m.group(1)] = m.group(2)
    return labels


def load_bib_numbers(bbl_path: pathlib.Path) -> Dict[str, int]:
    nums: Dict[str, int] = {}
    txt = bbl_path.read_text(encoding="utf-8", errors="replace")
    idx = 0
    for m in re.finditer(r"\\bibitem(?:\[[^\]]*\])?\{([^}]+)\}", txt):
        idx += 1
        nums[m.group(1)] = idx
    return nums


def format_cite_nums(nums: List[int]) -> str:
    if not nums:
        return ""
    s = sorted(set(nums))
    ranges: List[str] = []
    start = prev = s[0]
    for n in s[1:]:
        if n == prev + 1:
            prev = n
        else:
            ranges.append(f"{start}–{prev}" if prev >= start + 2 else (f"{start}, {prev}" if prev > start else str(start)))
            start = prev = n
    ranges.append(f"{start}–{prev}" if prev >= start + 2 else (f"{start}, {prev}" if prev > start else str(start)))
    return "[" + ", ".join(ranges) + "]"


def decode_tex_accents(s: str) -> str:
    accent_map = {
        r"\'e": "é", r"\'a": "á", r"\'o": "ó", r"\'u": "ú", r"\'i": "í",
        r"\^o": "ô", r"\^e": "ê", r"\^a": "â",
        r'\"o': "ö", r'\"u': "ü", r'\"a': "ä", r'\"e': "ë",
        r"\`e": "è", r"\`a": "à", r"\c{c}": "ç", r"\~n": "ñ",
        r"{\'e}": "é", r"{\'a}": "á", r"{\^o}": "ô", r'{\"o}': "ö", r'{\"u}': "ü",
        r"{\ss}": "ß", r"\ss": "ß", r"{\O}": "Ø", r"\O ": "Ø", r"\O": "Ø",
    }
    for k, v in accent_map.items():
        s = s.replace(k, v)
    return s


def sanitize_math_expr(expr: str) -> str:
    """Make an inline or display math expression 100% KaTeX-compatible."""
    # Expand custom paper macros
    expr = re.sub(r"\\Gs\b", r"G_{\\mathrm{struct}}", expr)
    expr = re.sub(r"\\Ga\b", r"G_{\\mathrm{an}}", expr)
    expr = re.sub(r"\\Idyn\b", r"I_{\\mathrm{dyn}}", expr)
    expr = re.sub(r"\\Icomp\b", r"I_{\\mathrm{comp}}", expr)
    expr = re.sub(r"\\Iobs\b", r"I_{\\mathrm{obs}}", expr)
    expr = re.sub(r"\\allowbreak\b", "", expr)

    # KaTeX does not support \textsc{...} or \textsf{...} inside math
    expr = re.sub(r"\\textsc\{([^}]*)\}", lambda m: r"\text{" + m.group(1).replace(r"\_", "_").upper() + "}", expr)
    expr = re.sub(r"\\textsf\{([^}]*)\}", lambda m: r"\mathsf{" + m.group(1) + "}", expr)
    # KaTeX \text{...} should not contain unescaped underscores or raw \_ issues;
    # actually KaTeX DOES allow \_ inside \text{}! Escape bare _ inside \text{}.
    def _fix_text_underscores(m: re.Match) -> str:
        inner = m.group(1)
        inner = re.sub(r"(?<!\\)_", r"\_", inner)
        return r"\text{" + inner + "}"
    expr = re.sub(r"\\text\{([^}]*)\}", _fix_text_underscores, expr)

    expr = expr.replace(r"\bigl(", r"\big(").replace(r"\bigr)", r"\big)")
    expr = expr.replace(r"\,", r"\,")
    return expr.strip()


def extract_braced(text: str, open_brace_idx: int) -> Tuple[str, int]:
    """Return (inner_text, index_after_closing_brace) for a balanced {...} group."""
    assert text[open_brace_idx] == "{"
    depth = 0
    i = open_brace_idx
    while i < len(text):
        ch = text[i]
        if ch == "\\" and i + 1 < len(text):
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[open_brace_idx + 1 : i], i + 1
        i += 1
    return text[open_brace_idx + 1 :], len(text)


def extract_macro_arg(text: str, macro: str) -> Tuple[str, str]:
    """Extract the first balanced argument of \\macro{...} and return (arg, text_without_macro)."""
    m = re.search(rf"\\{macro}\s*\{{", text)
    if not m:
        return "", text
    arg, end_idx = extract_braced(text, m.end() - 1)
    return arg, text[: m.start()] + text[end_idx:]


def convert_inline(text: str, labels: Dict[str, str], bib: Dict[str, int]) -> str:
    """Convert inline LaTeX markup (outside block environments) into clean GFM + KaTeX."""
    # Strip LaTeX comments (not escaped \%)
    text = re.sub(r"(?<!\\)%.*$", "", text, flags=re.M)

    # Convert bare-superscript/subscript symbols cleanly before math stashing
    text = text.replace(r"R$_{\mathrm{infra}}$", r"$R_{\mathrm{infra}}$")
    text = text.replace(r"$^{\ast}$", "*")
    text = text.replace(r"$^{\dagger}$", "†")
    text = re.sub(r"\$\^\{([a-z])\}\$", r"<sup>\1</sup>", text)
    text = re.sub(r"\$\\circ\^\{([a-z])\}\$", lambda m: f"$\\circ$<sup>{m.group(1)}</sup>", text)

    # Protect math segments ($...$) so prose replacements don't mangle math
    math_slots: List[str] = []
    def _stash_math(m: re.Match) -> str:
        inner = sanitize_math_expr(m.group(1))
        idx = len(math_slots)
        math_slots.append(f"${inner}$")
        return f"@@MATH{idx}@@"

    # Match $...$ (non-greedy, not $$)
    text = re.sub(r"(?<!\$)\$(?!\$)(.+?)(?<!\$)\$(?!\$)", _stash_math, text, flags=re.S)

    # Expand custom prose macros
    text = re.sub(r"\\noindent\s*", "", text)
    text = re.sub(r"\\SaG\\?\s*", "SaG ", text)
    text = re.sub(r"\\SaG\b", "SaG", text)
    text = re.sub(r"\\tbd\{([^}]*)\}", r"**[TBD: \1]**", text)

    # Citations
    def _rep_citep(m: re.Match) -> str:
        keys = [k.strip() for k in m.group(1).split(",") if k.strip()]
        nums = [bib[k] for k in keys if k in bib]
        return " " + format_cite_nums(nums) if nums else ""

    def _rep_citet(m: re.Match) -> str:
        keys = [k.strip() for k in m.group(1).split(",") if k.strip()]
        nums = [bib[k] for k in keys if k in bib]
        author = CITE_AUTHORS.get(keys[0], keys[0]) if keys else ""
        return f"{author} {format_cite_nums(nums)}" if nums else author

    text = re.sub(r"~?\\citep\{([^}]+)\}", _rep_citep, text)
    text = re.sub(r"\\citet\{([^}]+)\}", _rep_citet, text)

    # Cross-references
    text = re.sub(r"\\eqref\{([^}]+)\}", lambda m: f"({labels.get(m.group(1), '?')})", text)
    text = re.sub(r"\\S\\ref\{([^}]+)\}", lambda m: f"§{labels.get(m.group(1), '?')}", text)
    text = re.sub(r"\\ref\{([^}]+)\}", lambda m: labels.get(m.group(1), "?"), text)
    text = re.sub(r"\\S\s*", "§", text)

    # Formatting macros (apply iteratively for simple nesting)
    for _ in range(3):
        text = re.sub(r"\\textbf\{([^{}]*)\}", r"**\1**", text)
        text = re.sub(r"\\emph\{([^{}]*)\}", r"*\1*", text)
        text = re.sub(r"\\textit\{([^{}]*)\}", r"*\1*", text)
        text = re.sub(r"\\texttt\{([^{}]*)\}", lambda m: "`" + m.group(1).replace(r"\_", "_") + "`", text)
        text = re.sub(r"\\path\{([^{}]*)\}", lambda m: "`" + m.group(1).replace(r"\_", "_") + "`", text)
        text = re.sub(r"\\url\{([^{}]*)\}", r"\1", text)
        text = re.sub(r"\\textsc\{([^{}]*)\}", lambda m: "`" + m.group(1).replace(r"\_", "_") + "`", text)
        text = re.sub(r"\\textsf\{([^{}]*)\}", r"`\1`", text)

    # Special punctuation & spacing
    text = text.replace("---", "—").replace("--", "–")
    text = text.replace("``", "“").replace("''", "”")
    text = text.replace("~", " ")
    text = text.replace(r"\,", " ")
    text = text.replace(r"\ ", " ")
    text = text.replace(r"\%", "%").replace(r"\_", "_").replace(r"\&", "&")
    text = text.replace(r"\enspace", " ")
    text = decode_tex_accents(text)

    # Clean whitespace around punctuation created by citation replacement
    text = re.sub(r"  +", " ", text)
    text = re.sub(r" ([.,;:])", r"\1", text)

    # Restore math slots
    for idx, val in enumerate(math_slots):
        text = text.replace(f"@@MATH{idx}@@", val)
    return text.strip()


def split_latex_cells(row: str) -> List[str]:
    """Split a LaTeX table row by unescaped & (outside braces)."""
    cells: List[str] = []
    cur: List[str] = []
    depth = 0
    i = 0
    while i < len(row):
        ch = row[i]
        if ch == "\\" and i + 1 < len(row):
            cur.append(ch)
            cur.append(row[i + 1])
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth = max(0, depth - 1)
        elif ch == "&" and depth == 0:
            cells.append("".join(cur).strip())
            cur = []
            i += 1
            continue
        cur.append(ch)
        i += 1
    cells.append("".join(cur).strip())
    return cells


def convert_table(block: str, labels: Dict[str, str], bib: Dict[str, int]) -> str:
    lm = re.search(r"\\label\{([^}]+)\}", block)
    lbl = lm.group(1) if lm else ""
    tab_num = labels.get(lbl, "")
    cap_raw, _ = extract_macro_arg(block, "caption")
    caption = convert_inline(re.sub(r"\s+", " ", cap_raw), labels, bib) if cap_raw else ""

    # Extract tabularx body
    tb_m = re.search(r"\\begin\{tabularx\}\{[^}]*\}\{[^\n]*\}(.*?)\\end\{tabularx\}", block, flags=re.S)
    if not tb_m:
        return ""
    body = tb_m.group(1)

    # Extract optional \multicolumn footnote cleanly using balanced braces
    footnotes: List[str] = []
    while True:
        mc_m = re.search(r"\\multicolumn\{\d+\}\{", body)
        if not mc_m:
            break
        _, after_col = extract_braced(body, mc_m.end() - 1)
        if after_col < len(body) and body[after_col] == "{":
            fn_raw, after_fn = extract_braced(body, after_col)
            # consume trailing \\ if present
            tail = re.match(r"\s*\\\\\s*", body[after_fn:])
            end_pos = after_fn + (tail.end() if tail else 0)
            fn_clean = re.sub(r"\\scriptsize\s*|\\footnotesize\s*", "", fn_raw)
            footnotes.append(convert_inline(re.sub(r"\s+", " ", fn_clean), labels, bib))
            body = body[: mc_m.start()] + body[end_pos:]
        else:
            break

    # Extract optional \parbox footnote below tabularx using balanced braces
    pb_m = re.search(r"\\parbox\{", block)
    if pb_m:
        _, after_w = extract_braced(block, pb_m.end() - 1)
        if after_w < len(block) and block[after_w] == "{":
            fn_raw, _ = extract_braced(block, after_w)
            fn_clean = re.sub(r"\\footnotesize\s*|\\scriptsize\s*", "", fn_raw)
            footnotes.append(convert_inline(re.sub(r"\s+", " ", fn_clean), labels, bib))

    # Strip rules
    body = re.sub(r"\\(?:toprule|midrule|bottomrule)", "", body)
    raw_rows = [r.strip() for r in re.split(r"\\\\\s*", body) if r.strip()]

    md_rows: List[List[str]] = []
    for r in raw_rows:
        cells = split_latex_cells(r)
        conv = [convert_inline(re.sub(r"\s+", " ", c), labels, bib).replace("|", r"\|") for c in cells]
        if any(conv):
            md_rows.append(conv)

    if not md_rows:
        return ""

    ncols = max(len(r) for r in md_rows)
    lines: List[str] = []
    if caption:
        prefix = f"**Table {tab_num}.** " if tab_num else "**Table.** "
        lines.append(prefix + caption)
        lines.append("")
    header = md_rows[0] + [""] * (ncols - len(md_rows[0]))
    lines.append("| " + " | ".join(header) + " |")
    lines.append("| " + " | ".join(["---"] * ncols) + " |")
    for row in md_rows[1:]:
        padded = row + [""] * (ncols - len(row))
        lines.append("| " + " | ".join(padded) + " |")
    for fn in footnotes:
        lines.append("")
        fn_safe = r"\*" + fn[1:] if fn.startswith("*") else fn
        lines.append(f"*{fn_safe}*")
    return "\n".join(lines)


def convert_figure(block: str, labels: Dict[str, str], bib: Dict[str, int], img_prefix: str) -> str:
    lm = re.search(r"\\label\{([^}]+)\}", block)
    lbl = lm.group(1) if lm else ""
    cap_raw, _ = extract_macro_arg(block, "caption")
    caption = convert_inline(re.sub(r"\s+", " ", cap_raw), labels, bib) if cap_raw else ""
    fname, ftitle = FIG_FILES.get(lbl, ("", "Figure"))
    fnum = labels.get(lbl, "")
    title = f"Figure {fnum}" if fnum else ftitle
    lines = []
    if fname:
        lines.append(f"![{title}]({img_prefix}{fname})")
        lines.append("")
    if caption:
        lines.append(f"**{title}.** {caption}")
    return "\n".join(lines)


def convert_section_tex(tex: str, labels: Dict[str, str], bib: Dict[str, int], img_prefix: str) -> str:
    # Strip comment-only lines
    tex = re.sub(r"(?m)^\s*%.*\n", "", tex)

    # Stash block environments (figure, table, equation, definition, itemize/enumerate/description)
    blocks: List[str] = []
    def _stash(md_text: str) -> str:
        idx = len(blocks)
        blocks.append(md_text)
        return f"\n\n@@BLOCK{idx}@@\n\n"

    # Figures
    tex = re.sub(
        r"\\begin\{figure\}.*?\\end\{figure\}",
        lambda m: _stash(convert_figure(m.group(0), labels, bib, img_prefix)),
        tex,
        flags=re.S,
    )
    # Tables
    tex = re.sub(
        r"\\begin\{table\}.*?\\end\{table\}",
        lambda m: _stash(convert_table(m.group(0), labels, bib)),
        tex,
        flags=re.S,
    )
    # Display equations
    def _conv_eq(m: re.Match) -> str:
        body = m.group(1)
        lm = re.search(r"\\label\{([^}]+)\}", body)
        eq_num = labels.get(lm.group(1), "") if lm else ""
        body = re.sub(r"\\label\{[^}]+\}", "", body)
        body = sanitize_math_expr(re.sub(r"\s+", " ", body))
        if eq_num:
            body = f"{body} \\tag{{{eq_num}}}"
        return _stash(f"$$\n{body}\n$$")

    tex = re.sub(r"\\begin\{equation\*?\}(.*?)\\end\{equation\*?\}", _conv_eq, tex, flags=re.S)

    def _conv_align(m: re.Match) -> str:
        body = m.group(1)
        lm = re.search(r"\\label\{([^}]+)\}", body)
        eq_num = labels.get(lm.group(1), "") if lm else ""
        body = re.sub(r"\\label\{[^}]+\}", "", body)
        body = body.replace(r"\nonumber", "")
        body = sanitize_math_expr(body)
        tag = f" \\tag{{{eq_num}}}" if eq_num else ""
        return _stash(f"$$\n\\begin{{aligned}}\n{body}\n\\end{{aligned}}{tag}\n$$")

    tex = re.sub(r"\\begin\{align\}(.*?)\\end\{align\}", _conv_align, tex, flags=re.S)

    # Definition environment
    def _conv_def(m: re.Match) -> str:
        title = m.group(1) or ""
        body = convert_inline(re.sub(r"\s+", " ", m.group(2)), labels, bib)
        hdr = f"**Definition 1 ({title}).** " if title else "**Definition 1.** "
        return _stash(f"> {hdr}{body}")

    tex = re.sub(r"\\begin\{definition\}(?:\[([^\]]*)\])?(.*?)\\end\{definition\}", _conv_def, tex, flags=re.S)

    # Lists: description, itemize, enumerate
    def _conv_list(kind: str, body: str) -> str:
        items = re.split(r"\\item\b", body)[1:]
        out_lines = []
        for i, it in enumerate(items, 1):
            it = it.strip()
            if kind == "description":
                dm = re.match(r"\[(.*?)\]\s*(.*)", it, flags=re.S)
                if dm:
                    lbl_t = convert_inline(dm.group(1), labels, bib)
                    rest = convert_inline(re.sub(r"\s+", " ", dm.group(2)), labels, bib)
                    out_lines.append(f"- **{lbl_t}** {rest}")
                    continue
            rest = convert_inline(re.sub(r"\s+", " ", it), labels, bib)
            bullet = f"{i}." if kind == "enumerate" else "-"
            out_lines.append(f"{bullet} {rest}")
        return _stash("\n".join(out_lines))

    for kind in ("description", "itemize", "enumerate"):
        tex = re.sub(
            rf"\\begin\{{{kind}\}}(?:\[[^\]]*\])?(.*?)\\end\{{{kind}\}}",
            lambda m, k=kind: _conv_list(k, m.group(1)),
            tex,
            flags=re.S,
        )

    # Section / subsection / paragraph headers
    tex = re.sub(r"\\label\{[^}]+\}\s*", "", tex)
    tex = re.sub(
        r"\\section\*?\{([^}]+)\}",
        lambda m: f"\n## {convert_inline(m.group(1), labels, bib)}\n",
        tex,
    )
    tex = re.sub(
        r"\\subsection\*?\{([^}]+)\}",
        lambda m: f"\n### {convert_inline(m.group(1), labels, bib)}\n",
        tex,
    )
    tex = re.sub(
        r"\\paragraph\{([^}]+)\}\s*",
        lambda m: f"\n**{convert_inline(m.group(1), labels, bib)}** ",
        tex,
    )

    # Convert remaining paragraphs
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", tex) if p.strip()]
    out_parts: List[str] = []
    for p in paragraphs:
        if re.fullmatch(r"@@BLOCK\d+@@", p):
            idx = int(p[7:-2])
            out_parts.append(blocks[idx])
        elif p.startswith("## ") or p.startswith("### "):
            out_parts.append(p)
        else:
            # Handle inline block placeholders if any remained attached
            conv = convert_inline(re.sub(r"\s+", " ", p), labels, bib)
            for idx, b in enumerate(blocks):
                conv = conv.replace(f"@@BLOCK{idx}@@", f"\n\n{b}\n\n")
            out_parts.append(conv)

    md = "\n\n".join(out_parts)
    md = re.sub(r"\n{3,}", "\n\n", md).strip() + "\n"
    return md


def export_references_from_bbl(bbl_path: pathlib.Path, out_path: pathlib.Path) -> str:
    txt = bbl_path.read_text(encoding="utf-8", errors="replace")
    txt = re.sub(r"^.*?\\bibitem", r"\\bibitem", txt, count=1, flags=re.S)
    txt = re.sub(r"\\end\{thebibliography\}.*$", "", txt, flags=re.S)
    entries = re.split(r"\\bibitem(?:\[[^\]]*\])?\{[^}]+\}", txt)[1:]
    lines = ["## References", ""]
    for idx, raw in enumerate(entries, 1):
        s = re.sub(r"\s+", " ", raw).strip()
        s = s.replace(r"\newblock", " ")
        s = s.replace(r"\penalty0", "")
        s = re.sub(r"\\doi\{([^}]+)\}", r"https://doi.org/\1", s)
        s = re.sub(r"\\url\{([^}]+)\}", r"\1", s)
        s = re.sub(r"\\emph\{([^{}]*)\}", r"*\1*", s)
        s = re.sub(r"\\tbd\{([^}]*)\}", r"[TBD: \1]", s)
        s = re.sub(r"\\natexlab\{([^}]+)\}", r"\1", s)
        s = decode_tex_accents(s)
        s = s.replace("~", " ").replace(r"\ ", " ").replace("--", "–").replace(r"\&", "&").replace(r"\_", "_")
        s = s.replace("{", "").replace("}", "")
        s = re.sub(r"  +", " ", s).strip()
        lines.append(f"{idx}. {s}")
    out = "\n".join(lines) + "\n"
    out_path.write_text(out, encoding="utf-8")
    return out


def get_pdf_pages(pdf_path: pathlib.Path) -> int:
    try:
        out = subprocess.check_output(["pdfinfo", str(pdf_path)], text=True)
        m = re.search(r"Pages:\s+(\d+)", out)
        return int(m.group(1)) if m else 0
    except Exception:
        return 0


def main() -> None:
    labels = load_aux_labels(LATEX_DIR / "manuscript.aux")
    bib = load_bib_numbers(LATEX_DIR / "manuscript.bbl")
    DRAFT_SECTIONS.mkdir(parents=True, exist_ok=True)

    n_pages = get_pdf_pages(LATEX_DIR / "manuscript.pdf")
    n_figs = sum(1 for k in labels if k.startswith("fig:"))
    n_tabs = sum(1 for k in labels if k.startswith("tab:"))
    n_refs = len(bib)
    page_str = f"{n_pages}-page manuscript" if n_pages else "manuscript"

    full_parts = [
        "# Independence-Aware Fidelity Assessment of Digital Twin Prototypes: A Model-Driven Approach for Publish–Subscribe Systems",
        "**Authors:** Ibrahim Onuralp Yigit and Feza Buzluca  \n"
        "**Venue:** *Software and Systems Modeling (SoSyM)* — Rolling Theme Section on *Engineering of Digital Twins*  \n"
        f"*KaTeX-safe Markdown mirror generated directly from `latex/sections/*.tex` ({page_str}, {n_figs} figures, {n_tabs} tables, {n_refs} references).*",
    ]

    for sec_id, _ in SECTION_ORDER:
        tex = (SECTIONS_TEX / f"{sec_id}.tex").read_text(encoding="utf-8")
        # Section file (images live at ../../figures/)
        md_sec = convert_section_tex(tex, labels, bib, img_prefix="../../figures/")
        # Single-file draft.md (images live at figures/)
        md_full = convert_section_tex(tex, labels, bib, img_prefix="figures/")
        if sec_id == "abstract":
            kw = "**Keywords:** Digital twin engineering; Model-driven engineering; Multi-view modelling; Publish–subscribe middleware; Fidelity assessment; Calibration"
            md_sec = "## Abstract\n\n" + md_sec.strip() + "\n\n" + kw + "\n"
            md_full = "## Abstract\n\n" + md_full.strip() + "\n\n" + kw + "\n"

        (DRAFT_SECTIONS / f"{sec_id}.md").write_text(md_sec, encoding="utf-8")
        full_parts.append(md_full.strip())

    refs_md = export_references_from_bbl(LATEX_DIR / "manuscript.bbl", DRAFT_DIR / "references.md")
    full_parts.append(refs_md.strip())

    # Write complete single-file draft.md
    (ROOT_DIR / "draft.md").write_text("\n\n---\n\n".join(full_parts[:2]) + "\n\n" + "\n\n".join(full_parts[2:]) + "\n", encoding="utf-8")

    print(f"Exported KaTeX-safe draft.md ({page_str}, {n_figs} figures, {n_tabs} tables, {n_refs} references).")


if __name__ == "__main__":
    main()
