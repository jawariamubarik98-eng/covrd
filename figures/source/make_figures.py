"""Draw the figures of the paper from the files in results/.

    python -m figures.source.make_figures            all figures
    python -m figures.source.make_figures 3 5        Figs. 3 and 5 only

Needs pdfLaTeX with TikZ and pgfplots, and pdftocairo (Poppler) for the PNG copies.
"""

import importlib
import sys

from .tikz import compile_figure

FIGURES = {
    1: "fig1_system",  # a drawing without data, kept as fig1_system.tex
    2: "fig2_estimators",
    3: "fig3_stability",
    4: "fig4_people",
    5: "fig5_timing",
    6: "fig6_physiology",
    7: "fig7_information",
    8: "fig8_sample",
}


def main():
    for number in map(int, sys.argv[1:] or FIGURES):
        name = FIGURES[number]
        if number == 1:
            compile_figure(name)
        else:
            compile_figure(name, importlib.import_module(f".{name}", __package__).draw())


if __name__ == "__main__":
    main()
