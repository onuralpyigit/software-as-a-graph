"""
reproduce/_latex.py — shared LaTeX table formatting and publication figure helpers
==================================================================================

Consolidates LaTeX cell formatting, escaping, booktabs table construction, and
matplotlib publication-figure saving shared across ``render_*_tables.py`` and
``render_*_figure.py``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

OKABE_ITO = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "red": "#D55E00",
    "purple": "#AA3377",
    "sky": "#56B4E9",
    "yellow": "#F0E442",
    "grey": "#8C8C8C",
}


def latex_escape(s: str) -> str:
    """Escape ampersands for LaTeX table cells."""
    return s.replace("&", r"\&")


def fmt_num(x: Optional[float], nd: int = 3, sign: bool = False) -> str:
    """Format an optional float for LaTeX table cells, rendering minus as ``$-$``."""
    if x is None:
        return "---"
    s = f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"
    return s.replace("-", "$-$") if s.startswith("-") else s


def booktabs_table(
    caption: str,
    label: str,
    cols: str,
    head: Sequence[str],
    rows: Sequence[str],
    resize: bool = True,
) -> str:
    """Render a standard ``booktabs`` LaTeX table block."""
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
    ]
    if resize:
        lines.append(r"\resizebox{\linewidth}{!}{%")
    lines.extend([
        rf"\begin{{tabular}}{{{cols}}}",
        r"\toprule",
        " & ".join(rf"\textbf{{{h}}}" for h in head) + r" \\",
        r"\midrule",
        *rows,
        r"\bottomrule",
        r"\end{tabular}%" if resize else r"\end{tabular}",
    ])
    if resize:
        lines.append("}")
    lines.append(r"\end{table}")
    return "\n".join(lines)


def style_publication_axes(ax) -> None:
    """Despine top/right borders and send gridlines behind data artists."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_axisbelow(True)


def save_figure_pair(
    plt_or_fig,
    output_base: Path,
    dpi: int = 300,
    exts: Sequence[str] = ("png", "pdf"),
) -> None:
    """Save *output_base* in each requested extension (typically ``.png`` and ``.pdf``)."""
    output_base.parent.mkdir(parents=True, exist_ok=True)
    for ext in exts:
        p = output_base.with_suffix(f".{ext}")
        plt_or_fig.savefig(p, dpi=dpi, bbox_inches="tight")
        print(f"  Saved: {p}")
