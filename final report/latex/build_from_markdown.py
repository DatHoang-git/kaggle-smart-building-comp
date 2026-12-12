#!/usr/bin/env python3
"""Build neurips2026_smart_buildings.tex from ../markdown_source/{00..12}_*.md using pandoc.

Markdown is the single source of truth. HiNote highlight markers (==) and YAML front matter are stripped.
Figures and tables written as "image + bold caption paragraph" / "bold caption paragraph + pipe table"
are turned into LaTeX floats; everything else is converted by pandoc.
Run: python3 build_from_markdown.py && pdflatex neurips2026_smart_buildings.tex (twice).
"""
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "markdown_source"
OUT = HERE / "neurips2026_smart_buildings.tex"

FILES = [
    "01_introduction", "02_related_work", "03_problem_formulation", "04_method",
    "05_experimental_setup", "06_results", "07_error_analysis_limitations", "08_conclusion",
]
APPENDICES = ["10_appendix_a", "11_appendix_b", "12_appendix_c"]


def read(name):
    t = (SRC / f"{name}.md").read_text(encoding="utf-8").replace("\r\n", "\n")
    t = re.sub(r"\A---\n.*?\n---\n", "", t, flags=re.S)  # YAML front matter
    t = re.sub(r"\A\s*---\n(?:\s*---\n)?", "", t)         # stray empty front matter
    t = t.replace("==", "")                               # HiNote highlights
    return t.strip() + "\n"


def pandoc(md, inline=False, shift=-1):
    cmd = ["pandoc", "-f", "markdown+tex_math_dollars-smart", "-t", "latex", "--wrap=preserve",
           f"--shift-heading-level-by={shift}"]
    out = subprocess.run(cmd, input=md, capture_output=True, text=True, check=True).stdout
    return out.strip()


def cell(md):
    md = md.strip()
    if re.match(r"^[+\-*] ", md):  # avoid being parsed as a list item
        md = "\\" + md
    return pandoc(md)


def build_table(caption, rows):
    header = [c.strip() for c in rows[0].strip().strip("|").split("|")]
    seps = [c.strip() for c in rows[1].strip().strip("|").split("|")]
    align = []
    for s in seps:
        if s.startswith(":") and s.endswith(":"):
            align.append("c")
        elif s.endswith(":"):
            align.append("r")
        else:
            align.append("l")
    body = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows[2:]]
    lines = [r"\begin{table}[!htbp]", r"\centering", r"\small", rf"\caption*{{{pandoc(caption)}}}",
             rf"\begin{{tabular}}{{{''.join(align)}}}", r"\toprule",
             " & ".join(cell(h) for h in header) + r" \\", r"\midrule"]
    for r in body:
        lines.append(" & ".join(cell(c) for c in r) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def build_figure(path, caption):
    return "\n".join([r"\begin{figure}[!htbp]", r"\centering",
                      rf"\includegraphics[width=0.9\linewidth]{{{path}}}",
                      rf"\caption*{{{pandoc(caption)}}}", r"\end{figure}"])


def convert(md):
    """Replace figures/tables by placeholders, run pandoc, then substitute raw LaTeX back."""
    raw = []
    lines = md.split("\n")
    out = []
    i = 0

    def ph(latex):
        raw.append(latex)
        return f"@@RAW{len(raw) - 1}@@"

    while i < len(lines):
        ln = lines[i]
        m = re.match(r"!\[[^\]]*\]\(([^)]+)\)\s*$", ln)
        if m:
            j = i + 1
            while j < len(lines) and not lines[j].strip():
                j += 1
            if j < len(lines) and lines[j].startswith("**Figure"):
                out += [ph(build_figure(m.group(1), lines[j])), ""]
                i = j + 1
                continue
        if ln.startswith("**Table"):
            j = i + 1
            while j < len(lines) and not lines[j].strip():
                j += 1
            if j < len(lines) and lines[j].lstrip().startswith("|"):
                k = j
                while k < len(lines) and lines[k].lstrip().startswith("|"):
                    k += 1
                out += [ph(build_table(ln, lines[j:k])), ""]
                i = k
                continue
        out.append(ln)
        i += 1
    tex = pandoc("\n".join(out))
    for n, latex in enumerate(raw):
        tex = tex.replace(f"@@RAW{n}@@", latex)
    return tex


def front():
    t = read("00_title_abstract")
    title = re.search(r"^# (.+)$", t, flags=re.M).group(1).strip()
    authors = re.search(r"\*\*Authors:\*\*\s*(.+)", t).group(1).strip()
    abstract = t.split("## Abstract", 1)[1].strip()
    return title, authors, pandoc(abstract)


PREAMBLE = r"""\documentclass[10pt]{article}
\usepackage[letterpaper,textwidth=5.5in,textheight=9.0in,top=1in,centering]{geometry}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\IfFileExists{newtxtext.sty}{\usepackage{newtxtext,newtxmath}}{\usepackage{mathptmx}}
\usepackage{microtype}
\usepackage{amsmath}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{array}
\usepackage{xcolor}
\usepackage{hyperref}
\usepackage{url}
\usepackage{caption}
\usepackage{placeins}
\usepackage{xurl}
\DeclareUnicodeCharacter{2212}{\ensuremath{-}}
\graphicspath{{../markdown_source/}}
\hypersetup{colorlinks=true,linkcolor=blue!55!black,citecolor=blue!55!black,urlcolor=blue!55!black}
\captionsetup{font=small,skip=4pt}
\setcounter{secnumdepth}{0}
\providecommand{\tightlist}{\setlength{\itemsep}{1pt}\setlength{\parskip}{0pt}}
\newcommand*\pandocbounded[1]{#1}
\usepackage{titlesec}
\titlespacing*{\section}{0pt}{1.35ex plus 0.35ex minus 0.2ex}{0.55ex plus 0.15ex}
\titlespacing*{\subsection}{0pt}{1.0ex plus 0.25ex minus 0.15ex}{0.35ex plus 0.1ex}
\setlength{\parskip}{3.5pt}
\setlength{\parindent}{0pt}
\setlength{\textfloatsep}{9pt plus 2pt minus 2pt}
\setlength{\intextsep}{8pt plus 2pt minus 2pt}
\setlength{\abovedisplayskip}{5pt}
\setlength{\belowdisplayskip}{5pt}
\renewcommand{\arraystretch}{1.10}
\sloppy
\emergencystretch=2em
"""


def main():
    title, authors, abstract = front()
    parts = [PREAMBLE, r"\begin{document}", "",
             r"\begin{center}", r"\rule{\linewidth}{2.2pt}\\[7pt]",
             rf"{{\LARGE\bfseries {title}}}\\[5pt]", r"\rule{\linewidth}{0.9pt}\\[9pt]",
             rf"{{\normalsize\bfseries {authors}}}\\[2pt]",
             r"{\small NeurIPS 2026 Smart Buildings Challenge Technical Report}", r"\end{center}",
             r"\vspace{2pt}", r"\begin{center}{\large\bfseries Abstract}\end{center}", r"\vspace{-5pt}",
             r"\begin{quote}", r"\small", abstract, r"\end{quote}", ""]
    for name in FILES:
        parts += [convert(read(name)), ""]
    refs = read("09_references")
    head, body = refs.split("\n", 1)
    parts += [pandoc(head), r"\begingroup\small\setlength{\parskip}{2pt}", pandoc(body), r"\endgroup", ""]
    parts += [r"\clearpage"]
    for name in APPENDICES:
        parts += [convert(read(name)), ""]
    parts += [r"\end{document}", ""]
    OUT.write_text("\n".join(parts), encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
