"""Small helpers for writing TikZ and pgfplots drawings from Python."""

import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUTPUT = HERE.parent

CONTEXT, ANSWER, PHYSIOLOGY, WORSE = "ctx", "rat", "phy", "mis"  # colours in figstyle.tex


def number(value, digits=2):
    """A number with a true minus sign."""
    return f"{value:.{digits}f}".replace("-", r"\m ")


def points(xs, ys):
    return " ".join(f"({x},{y})" for x, y in zip(xs, ys))


def picture(*parts):
    return "\n".join([r"\begin{tikzpicture}", *parts, r"\end{tikzpicture}"])


def compile_figure(name, drawing=None):
    """Write figures/source/<name>.tex if a drawing is given, then make <name>.pdf and .png."""
    source = HERE / f"{name}.tex"
    if drawing is not None:
        source.write_text(
            "\\documentclass[border=1pt]{standalone}\n\\input{figstyle}\n\\begin{document}\n"
            + drawing
            + "\n\\end{document}\n"
        )
    command = ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", source.name]
    result = subprocess.run(command, cwd=HERE, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f"{name} did not compile:\n{result.stdout[-1500:]}")
    for suffix in (".aux", ".log"):
        source.with_suffix(suffix).unlink(missing_ok=True)
    pdf = OUTPUT / f"{name}.pdf"
    source.with_suffix(".pdf").replace(pdf)
    subprocess.run(
        ["pdftocairo", "-png", "-r", "200", "-singlefile", pdf, OUTPUT / name], check=True
    )
    print(f"{name}.pdf, {name}.png")
